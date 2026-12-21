#!/usr/bin/env python3
"""EXP-033 (H-53 / H-54 / H-55): Error diversity, static OOF stacking, input-dependent MoE gating,
and cleanlab-style / consensus label-noise audit on A2179 (430) and de_jobs (462).

Same grouped 5-fold x 3-repeat CV protocol as EXP-031 / EXP-032 with zero leakage across folds.
All diversity, stacking, gating, and label-noise math is pure NumPy (unit-testable without torch);
neural base members (SupCon+MLP, HeteroConv, MLP baseline) use PyTorch / PyG on Air CI.

Usage:
  python3 eval/exp033_stacking_gating.py --out <dir> [--device cpu] [--folds 5] [--repeats 3]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from a2179.rules import classify  # noqa: E402
from a2179.target import load_target  # noqa: E402
from a2179.similarity import TfidfSim  # noqa: E402
import cv_distance as CVD  # noqa: E402
import gnn_experiment as GNN  # noqa: E402
import hypothesis_queue as HQ  # noqa: E402

CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
PRICE_DIGIT_RE = re.compile(r"(\d[\d., ]*(eur|rsd|usd|€|\$|din|к|k\b)|\b\d{3,6}\b)", re.I)

META_FEATURE_NAMES = [
    "title_len",
    "has_snippet",
    "tok_count",
    "has_cyrillic",
    "has_digit_price",
    "rule_gate",
    "rule_match",
    "has_company_or_source",
    "embed_tfidf_margin",
    "member_std",
]


# ---------------------------------------------------------------------------
# Pure-NumPy mathematical helpers (unit-testable without torch/sklearn)
# ---------------------------------------------------------------------------
def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p_c = np.clip(p, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def _softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def fit_l2_logreg(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 1.0,
    max_iter: int = 30,
    tol: float = 1e-6,
) -> tuple[np.ndarray, float]:
    """L2-regularized logistic regression via Newton-IRLS (pure NumPy, deterministic)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    Xb = np.concatenate([X, np.ones((n, 1), dtype=np.float64)], axis=1)
    w = np.zeros(d + 1, dtype=np.float64)
    reg = np.diag([l2] * d + [1e-6])

    for _ in range(max_iter):
        p = _sigmoid(Xb @ w)
        g = Xb.T @ (p - y) + reg @ w
        s = np.maximum(p * (1.0 - p), 1e-6)
        H = (Xb.T * s) @ Xb + reg
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        w -= step
        if float(np.linalg.norm(step)) < tol:
            break
    return w[:-1], float(w[-1])


def predict_l2_logreg(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return _sigmoid(np.asarray(X, dtype=np.float64) @ w + b)


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {w >= 0, sum w = 1}."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def fit_convex_blend(
    P: np.ndarray,
    y: np.ndarray,
    steps: int = 250,
    lr: float = 0.3,
) -> np.ndarray:
    """Non-negative simplex weights minimizing binary cross-entropy on member probabilities."""
    P = np.clip(np.asarray(P, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    y = np.asarray(y, dtype=np.float64)
    n, m = P.shape
    w = np.full(m, 1.0 / m, dtype=np.float64)
    for t in range(steps):
        pred = np.clip(P @ w, 1e-5, 1.0 - 1e-5)
        grad = (P.T @ ((pred - y) / np.maximum(pred * (1.0 - pred), 1e-5))) / n
        step_lr = lr / math.sqrt(1.0 + 0.05 * t)
        w = _project_simplex(w - step_lr * grad)
    return w


def fit_moe_gater(
    Z_tr: np.ndarray,
    P_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_val: np.ndarray | None = None,
    P_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    l2: float = 1.0,
    epochs: int = 200,
    lr: float = 0.05,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Input-dependent softmax Mixture-of-Experts gater: w(x) = softmax((Z @ W + b) / tau),
    p_moe(x) = sum_m w_m(x) * p_m(x). Trained with L2-regularized BCE + Adam (pure NumPy)."""
    Z_tr = np.asarray(Z_tr, dtype=np.float64)
    P_tr = np.clip(np.asarray(P_tr, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    n, d = Z_tr.shape
    m = P_tr.shape[1]

    W = np.zeros((d, m), dtype=np.float64)
    b = np.zeros(m, dtype=np.float64)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_loss = float("inf")
    best_W, best_b = W.copy(), b.copy()

    def _bce(P_sub: np.ndarray, y_sub: np.ndarray, w_sub: np.ndarray) -> float:
        pred = np.clip((w_sub * P_sub).sum(axis=1), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y_sub * np.log(pred) + (1.0 - y_sub) * np.log(1.0 - pred)))

    for ep in range(1, epochs + 1):
        logits = (Z_tr @ W + b) / temperature
        w_tr = _softmax(logits)
        pred = np.clip((w_tr * P_tr).sum(axis=1), 1e-6, 1.0 - 1e-6)
        dL_dp = (pred - y_tr) / np.maximum(pred * (1.0 - pred), 1e-6) / n
        dL_dlogits = (dL_dp[:, None] * w_tr * (P_tr - pred[:, None])) / temperature
        gW = Z_tr.T @ dL_dlogits + (l2 / n) * W
        gb = dL_dlogits.sum(axis=0)

        mW = beta1 * mW + (1.0 - beta1) * gW
        vW = beta2 * vW + (1.0 - beta2) * (gW * gW)
        mb = beta1 * mb + (1.0 - beta1) * gb
        vb = beta2 * vb + (1.0 - beta2) * (gb * gb)

        W -= lr * (mW / (1.0 - beta1**ep)) / (np.sqrt(vW / (1.0 - beta2**ep)) + eps)
        b -= lr * (mb / (1.0 - beta1**ep)) / (np.sqrt(vb / (1.0 - beta2**ep)) + eps)

        if Z_val is not None and P_val is not None and y_val is not None and len(y_val) > 0:
            w_va = _softmax((np.asarray(Z_val, dtype=np.float64) @ W + b) / temperature)
            vl = _bce(np.clip(np.asarray(P_val, dtype=np.float64), 1e-5, 1.0 - 1e-5),
                      np.asarray(y_val, dtype=np.float64), w_va)
            if vl < best_loss:
                best_loss = vl
                best_W, best_b = W.copy(), b.copy()
        else:
            best_W, best_b = W.copy(), b.copy()

    return best_W, best_b


def predict_moe_gater(
    Z: np.ndarray,
    P: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    w = _softmax((np.asarray(Z, dtype=np.float64) @ W + b) / temperature)
    p = np.clip((w * np.asarray(P, dtype=np.float64)).sum(axis=1), 0.0, 1.0)
    return p, w


# ---------------------------------------------------------------------------
# Part 1: Error Diversity Metrics
# ---------------------------------------------------------------------------
def compute_error_diversity(
    y_true: np.ndarray,
    member_preds: dict[str, np.ndarray],
) -> dict:
    """Pairwise error correlation, disagreement rate, Yule's Q, double-fault, and oracle F1."""
    y = np.asarray(y_true, dtype=np.int64)
    names = list(member_preds.keys())
    preds = {k: np.asarray(v, dtype=np.int64) for k, v in member_preds.items()}
    correct = {k: (preds[k] == y).astype(np.int64) for k in names}
    errors = {k: (preds[k] != y).astype(np.float64) for k in names}

    pairs = []
    q_vals, dis_vals, corr_vals, df_vals = [], [], [], []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ca, cb = correct[a], correct[b]
            n11 = int(np.sum((ca == 1) & (cb == 1)))
            n00 = int(np.sum((ca == 0) & (cb == 0)))
            n10 = int(np.sum((ca == 1) & (cb == 0)))
            n01 = int(np.sum((ca == 0) & (cb == 1)))
            denom_q = n11 * n00 + n10 * n01
            yule_q = float((n11 * n00 - n10 * n01) / denom_q) if denom_q > 0 else 0.0
            disagreement = float(np.mean(preds[a] != preds[b]))
            double_fault = float(n00 / max(1, len(y)))

            ea, eb = errors[a], errors[b]
            sa, sb = float(np.std(ea)), float(np.std(eb))
            if sa > 1e-12 and sb > 1e-12:
                err_corr = float(np.mean((ea - ea.mean()) * (eb - eb.mean())) / (sa * sb))
            else:
                err_corr = 0.0

            pairs.append({
                "pair": f"{a} vs {b}",
                "member_a": a,
                "member_b": b,
                "error_corr": round(err_corr, 4),
                "disagreement": round(disagreement, 4),
                "yule_q": round(yule_q, 4),
                "double_fault": round(double_fault, 4),
            })
            q_vals.append(yule_q)
            dis_vals.append(disagreement)
            corr_vals.append(err_corr)
            df_vals.append(double_fault)

    any_correct = np.zeros(len(y), dtype=bool)
    for k in names:
        any_correct |= (preds[k] == y)
    oracle_pred = np.where(any_correct, y, 1 - y)
    oracle_m = GNN.binary_metrics(y, oracle_pred)

    err_rates = {k: round(float(np.mean(preds[k] != y)), 4) for k in names}
    mean_q = float(np.mean(q_vals)) if q_vals else 0.0
    mean_dis = float(np.mean(dis_vals)) if dis_vals else 0.0
    mean_corr = float(np.mean(corr_vals)) if corr_vals else 0.0
    mean_df = float(np.mean(df_vals)) if df_vals else 0.0

    return {
        "n_eval": int(len(y)),
        "members": names,
        "member_error_rate": err_rates,
        "mean_error_corr": round(mean_corr, 4),
        "mean_disagreement": round(mean_dis, 4),
        "mean_yule_q": round(mean_q, 4),
        "mean_double_fault": round(mean_df, 4),
        "oracle_f1": round(float(oracle_m["f1"]), 4),
        "oracle_errors_left": int(np.sum(~any_correct)),
        "pairs": pairs,
    }


# ---------------------------------------------------------------------------
# Part 4: Label-Noise / "Duck Test" Audit
# ---------------------------------------------------------------------------
def audit_label_noise(
    rows: list[dict],
    y: np.ndarray,
    member_probs: dict[str, np.ndarray],
    member_thresholds: dict[str, float],
    ens_probs: np.ndarray,
    majority_conf_gap: float = 0.60,
) -> dict:
    """Cleanlab-style confident learning + majority/strong-consensus disagreement audit.
    Never relabels any row; returns counts and sorted suspect records for human inspection."""
    y = np.asarray(y, dtype=np.int64)
    ens_p = np.asarray(ens_probs, dtype=np.float64)
    names = list(member_probs.keys())
    m = len(names)
    n = len(y)

    pos_mask = y == 1
    neg_mask = y == 0
    t_pos = float(np.mean(ens_p[pos_mask])) if np.any(pos_mask) else 0.5
    t_neg = float(np.mean(1.0 - ens_p[neg_mask])) if np.any(neg_mask) else 0.5

    maj_needed = int(math.ceil(m * 0.6))
    strong_needed = int(math.ceil(m * 0.75))

    suspects = []
    cl_fn, cl_fp = 0, 0
    maj_fn, maj_fp = 0, 0
    strong_fn, strong_fp = 0, 0

    for i in range(n):
        yi = int(y[i])
        ep = float(ens_p[i])
        cl_flag = (yi == 0 and ep >= t_pos) or (yi == 1 and (1.0 - ep) >= t_neg)

        probs_i = {}
        disagree_votes = 0
        for name in names:
            pm = float(member_probs[name][i])
            vm = 1 if pm >= float(member_thresholds[name]) else 0
            probs_i[name] = round(pm, 4)
            if vm != yi:
                disagree_votes += 1

        gap = abs(ep - yi)
        maj_flag = (disagree_votes >= maj_needed) and (gap >= majority_conf_gap)
        strong_flag = disagree_votes >= strong_needed

        if cl_flag:
            if yi == 0:
                cl_fn += 1
            else:
                cl_fp += 1
        if maj_flag:
            if yi == 0:
                maj_fn += 1
            else:
                maj_fp += 1
        if strong_flag:
            if yi == 0:
                strong_fn += 1
            else:
                strong_fp += 1

        if cl_flag or maj_flag or strong_flag:
            r = rows[i]
            suspects.append({
                "row_index": i,
                "id": str(r.get("id") or r.get("url") or f"row_{i}"),
                "label": yi,
                "suggested_by_models": 1 - yi,
                "kind": "y0_models_say_pos" if yi == 0 else "y1_models_say_neg",
                "ens_prob": round(ep, 4),
                "confidence_gap": round(gap, 4),
                "disagree_votes": disagree_votes,
                "total_members": m,
                "cleanlab_flag": bool(cl_flag),
                "majority_flag": bool(maj_flag),
                "strong_consensus_flag": bool(strong_flag),
                "member_probs": probs_i,
                "title": str(r.get("title", ""))[:160],
                "source": str(r.get("source", r.get("company", ""))),
            })

    suspects.sort(key=lambda s: (s["disagree_votes"], s["confidence_gap"]), reverse=True)
    return {
        "n_rows": int(n),
        "n_pos": int(np.sum(pos_mask)),
        "n_neg": int(np.sum(neg_mask)),
        "cleanlab_thresholds": {"t_pos": round(t_pos, 4), "t_neg": round(t_neg, 4)},
        "majority_needed": maj_needed,
        "strong_consensus_needed": strong_needed,
        "counts": {
            "cleanlab_total": cl_fn + cl_fp,
            "cleanlab_y0_models_pos": cl_fn,
            "cleanlab_y1_models_neg": cl_fp,
            "majority_total": maj_fn + maj_fp,
            "majority_y0_models_pos": maj_fn,
            "majority_y1_models_neg": maj_fp,
            "strong_consensus_total": strong_fn + strong_fp,
            "strong_consensus_y0_models_pos": strong_fn,
            "strong_consensus_y1_models_neg": strong_fp,
            "any_flag_total": len(suspects),
        },
        "suspects": suspects,
    }


# ---------------------------------------------------------------------------
# Leak-free OOF meta-evaluation (stacking + MoE gating)
# ---------------------------------------------------------------------------
def evaluate_oof_meta(
    y: np.ndarray,
    folds_per_repeat: list[list[list[int]]],
    oof_probs_by_repeat: list[dict[str, np.ndarray]],
    oof_preds_by_repeat: list[dict[str, np.ndarray]],
    meta_X_base: np.ndarray,
    seed: int = 42,
) -> dict:
    """Strictly leak-free evaluation of static stacking (logreg & convex) and input-dependent
    MoE gating on outer CV folds, using out-of-fold base member probabilities."""
    n = len(y)
    names = list(oof_probs_by_repeat[0].keys())

    def _init_store():
        return {"ay": [], "as": [], "ap1": [], "rf1": [], "rauc": [], "rprauc": []}

    stores = {
        "stack_logreg": _init_store(),
        "stack_convex": _init_store(),
        "moe_gating": _init_store(),
    }
    logreg_weights = []
    convex_weights = []
    moe_W_list = []
    moe_weight_means = []
    stack_oof_per_row = np.zeros((len(folds_per_repeat), n), dtype=np.float64)

    for r_idx, folds in enumerate(folds_per_repeat):
        P_r = np.column_stack([oof_probs_by_repeat[r_idx][k] for k in names])
        m_std = np.std(P_r, axis=1, keepdims=True)
        Z_full = np.concatenate([meta_X_base, m_std], axis=1)

        r_buf = {k: {"y": [], "s": [], "p": []} for k in stores}
        for f_idx, te in enumerate(folds):
            rnd = random.Random(seed + 5300 + r_idx * 100 + f_idx)
            te_set = set(te)
            tr_full = [i for i in range(n) if i not in te_set]
            tr_m, va_m = HQ._split_train_val(y, tr_full, rnd)

            # 1. Static OOF LogReg stacking (on logits)
            L_tr = _logit(P_r[tr_full])
            L_te = _logit(P_r[te])
            w_lr, b_lr = fit_l2_logreg(L_tr, y[tr_full], l2=1.0)
            p_lr_tr = predict_l2_logreg(L_tr, w_lr, b_lr)
            p_lr_te = predict_l2_logreg(L_te, w_lr, b_lr)
            t_lr = GNN.tune_threshold(y[tr_full], p_lr_tr, min_recall=None)
            pred_lr_te = (p_lr_te >= t_lr).astype(np.int64)
            logreg_weights.append(w_lr)
            stack_oof_per_row[r_idx, te] = p_lr_te

            # 2. Static convex blend
            w_cvx = fit_convex_blend(P_r[tr_full], y[tr_full])
            p_cvx_tr = P_r[tr_full] @ w_cvx
            p_cvx_te = P_r[te] @ w_cvx
            t_cvx = GNN.tune_threshold(y[tr_full], p_cvx_tr, min_recall=None)
            pred_cvx_te = (p_cvx_te >= t_cvx).astype(np.int64)
            convex_weights.append(w_cvx)

            # 3. Input-dependent MoE gating (standardize Z strictly on tr_full, early stop on va_m)
            mu = Z_full[tr_full].mean(axis=0, keepdims=True)
            sd = Z_full[tr_full].std(axis=0, keepdims=True)
            sd = np.where(sd < 1e-6, 1.0, sd)
            Z_std = (Z_full - mu) / sd

            W_moe, b_moe = fit_moe_gater(
                Z_std[tr_m], P_r[tr_m], y[tr_m],
                Z_val=Z_std[va_m], P_val=P_r[va_m], y_val=y[va_m],
                l2=2.0, epochs=200, lr=0.05, temperature=1.0,
            )
            p_moe_va, _ = predict_moe_gater(Z_std[va_m], P_r[va_m], W_moe, b_moe)
            p_moe_te, w_moe_te = predict_moe_gater(Z_std[te], P_r[te], W_moe, b_moe)
            t_moe = GNN.tune_threshold(y[va_m], p_moe_va, min_recall=None)
            pred_moe_te = (p_moe_te >= t_moe).astype(np.int64)
            moe_W_list.append(W_moe)
            moe_weight_means.append(w_moe_te.mean(axis=0))

            for mname, sc_te, pr_te in (
                ("stack_logreg", p_lr_te, pred_lr_te),
                ("stack_convex", p_cvx_te, pred_cvx_te),
                ("moe_gating", p_moe_te, pred_moe_te),
            ):
                r_buf[mname]["y"].extend(y[te].tolist())
                r_buf[mname]["s"].extend(sc_te.tolist())
                r_buf[mname]["p"].extend(pr_te.tolist())
                stores[mname]["ay"].extend(y[te].tolist())
                stores[mname]["as"].extend(sc_te.tolist())
                stores[mname]["ap1"].extend(pr_te.tolist())

        for mname in stores:
            ry = np.array(r_buf[mname]["y"])
            rs = np.array(r_buf[mname]["s"])
            rp = np.array(r_buf[mname]["p"])
            stores[mname]["rf1"].append(GNN.binary_metrics(ry, rp)["f1"])
            stores[mname]["rauc"].append(GNN.roc_auc_score(ry, rs))
            stores[mname]["rprauc"].append(GNN.pr_auc_score(ry, rs))

    def _summarize(st: dict) -> dict:
        ay = np.array(st["ay"], dtype=np.int64)
        as_ = np.array(st["as"], dtype=np.float64)
        ap1 = np.array(st["ap1"], dtype=np.int64)
        m1 = GNN.binary_metrics(ay, ap1)
        return {
            "roc_auc": round(GNN.roc_auc_score(ay, as_), 4),
            "pr_auc": round(GNN.pr_auc_score(ay, as_), 4),
            "best_f1": round(m1["f1"], 4),
            "precision": round(m1["precision"], 4),
            "recall": round(m1["recall"], 4),
            "tp": int(m1["tp"]),
            "fp": int(m1["fp"]),
            "fn": int(m1["fn"]),
            "tn": int(m1["tn"]),
            "repeat_f1_mean": round(float(np.mean(st["rf1"])), 4),
            "repeat_f1_sd": round(float(np.std(st["rf1"])), 4),
            "repeat_prauc_mean": round(float(np.mean(st["rprauc"])), 4),
        }

    mean_W = np.mean(np.stack(moe_W_list, axis=0), axis=0)
    top_drivers = {}
    for j, mname in enumerate(names):
        col = mean_W[:, j]
        order = np.argsort(np.abs(col))[::-1][:4]
        top_drivers[mname] = [
            {"feature": META_FEATURE_NAMES[idx], "weight": round(float(col[idx]), 4)}
            for idx in order
        ]

    return {
        "stack_logreg": {
            **_summarize(stores["stack_logreg"]),
            "mean_member_weights": {
                k: round(float(v), 4) for k, v in zip(names, np.mean(logreg_weights, axis=0))
            },
        },
        "stack_convex": {
            **_summarize(stores["stack_convex"]),
            "mean_member_weights": {
                k: round(float(v), 4) for k, v in zip(names, np.mean(convex_weights, axis=0))
            },
        },
        "moe_gating": {
            **_summarize(stores["moe_gating"]),
            "mean_gate_weights": {
                k: round(float(v), 4) for k, v in zip(names, np.mean(moe_weight_means, axis=0))
            },
            "top_feature_drivers": top_drivers,
        },
        "stack_oof_mean_per_row": stack_oof_per_row.mean(axis=0),
    }


# ---------------------------------------------------------------------------
# Base member feature & OOF builders (Air CI: PyTorch + PyG + NumPy)
# ---------------------------------------------------------------------------
def build_meta_features_base(rows: list[dict], target_name: str, dense_map: dict) -> np.ndarray:
    """Build the 9 input meta-features (before member_std) per row."""
    tg = load_target(target_name)
    sim = TfidfSim(tg.positive, tg.negative)
    dense_keys = sorted(dense_map.keys())
    feats = []
    for i, r in enumerate(rows):
        title = str(r.get("title", ""))
        snippet = str(r.get("snippet", ""))
        text = f"{title} {snippet}".strip()
        rr = classify(title, snippet, target=tg)
        tpos, tneg = sim.score(text)
        t_diff = float(tpos - tneg)
        if dense_keys:
            d_diffs = [float(dense_map[k][i][0] - dense_map[k][i][1]) for k in dense_keys]
            d_mean = float(np.mean(d_diffs))
        else:
            d_mean = 0.0
        src = str(r.get("source", "")).strip()
        has_comp = 1.0 if (str(r.get("company", "")).strip() or (src and not src.startswith("synth"))) else 0.0
        feats.append([
            min(len(title) / 100.0, 2.0),
            1.0 if snippet.strip() else 0.0,
            min(len(text.split()) / 40.0, 2.0),
            1.0 if CYRILLIC_RE.search(text) else 0.0,
            1.0 if PRICE_DIGIT_RE.search(text) else 0.0,
            1.0 if rr.gate else 0.0,
            1.0 if rr.match else 0.0,
            has_comp,
            abs(d_mean - t_diff),
        ])
    return np.array(feats, dtype=np.float64)


def _train_supcon_proj_fold(
    x_std: np.ndarray,
    y: np.ndarray,
    tr_full: list[int],
    tr_idx: list[int],
    val_idx: list[int],
    epochs: int,
    hidden: int,
    fseed: int,
    device_str: str,
) -> np.ndarray:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device(device_str)
    torch.manual_seed(fseed)
    np.random.seed(fseed)
    proj_dim = 32
    enc = nn.Sequential(
        nn.Linear(x_std.shape[1], 64),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(64, proj_dim),
    ).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=5e-3, weight_decay=5e-4)
    x_tr = torch.from_numpy(x_std[tr_full]).to(device)
    y_tr = torch.from_numpy(y[tr_full]).long().to(device)
    m_tr = len(tr_full)
    temp = 0.2
    same = (y_tr.unsqueeze(0) == y_tr.unsqueeze(1)).float()
    eye = torch.eye(m_tr, device=device)
    pos_mask = same * (1.0 - eye)
    valid = pos_mask.sum(dim=1) > 0

    for _ in range(min(epochs, 120)):
        enc.train()
        opt.zero_grad()
        z = F.normalize(enc(x_tr), dim=1)
        logits = (z @ z.T) / temp
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        exp_l = torch.exp(logits) * (1.0 - eye)
        log_prob = logits - torch.log(exp_l.sum(dim=1, keepdim=True) + 1e-8)
        mean_log_pos = (pos_mask * log_prob).sum(dim=1) / (pos_mask.sum(dim=1) + 1e-8)
        loss = -mean_log_pos[valid].mean()
        loss.backward()
        opt.step()

    enc.eval()
    with torch.no_grad():
        z_all = F.normalize(enc(torch.from_numpy(x_std).to(device)), dim=1).cpu().numpy()

    return HQ._train_mlp_fold(z_all, y, tr_idx, val_idx, epochs, hidden, 0.01, 5e-4, fseed + 17, device_str)


def _train_heteroconv_fold(
    x_std: np.ndarray,
    y: np.ndarray,
    bi_edges: np.ndarray,
    n_attrs: int,
    tr_idx: list[int],
    val_idx: list[int],
    epochs: int,
    hidden: int,
    fseed: int,
    device_str: str,
) -> np.ndarray:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import HeteroConv, SAGEConv

    device = torch.device(device_str)
    torch.manual_seed(fseed)
    np.random.seed(fseed)

    class HeteroAttrGNN(nn.Module):
        def __init__(self, in_ch: int, hid: int):
            super().__init__()
            self.conv1 = HeteroConv({
                ("item", "has_attr", "attr"): SAGEConv((in_ch, in_ch), hid),
                ("attr", "rev_has_attr", "item"): SAGEConv((in_ch, in_ch), hid),
            }, aggr="sum")
            self.conv2 = HeteroConv({
                ("item", "has_attr", "attr"): SAGEConv((hid, hid), hid),
                ("attr", "rev_has_attr", "item"): SAGEConv((hid, hid), hid),
            }, aggr="sum")
            self.head = nn.Linear(hid, 2)

        def forward(self, x_dict, edge_index_dict):
            h = self.conv1(x_dict, edge_index_dict)
            h = {k: F.dropout(F.relu(v), p=0.4, training=self.training) for k, v in h.items()}
            h = self.conv2(h, edge_index_dict)
            h_item = F.dropout(F.relu(h["item"]), p=0.3, training=self.training)
            return self.head(h_item)

    e_i2a = torch.from_numpy(bi_edges).long().to(device)
    e_a2i = torch.stack([e_i2a[1], e_i2a[0]], dim=0)
    edge_dict = {("item", "has_attr", "attr"): e_i2a, ("attr", "rev_has_attr", "item"): e_a2i}
    y_t = torch.from_numpy(y).long().to(device)

    attr_x = np.zeros((max(1, n_attrs), x_std.shape[1]), dtype=np.float32)
    attr_cnt = np.zeros((max(1, n_attrs), 1), dtype=np.float32)
    for ii, aj in zip(bi_edges[0], bi_edges[1]):
        attr_x[aj] += x_std[ii]
        attr_cnt[aj, 0] += 1.0
    attr_x = attr_x / np.maximum(attr_cnt, 1.0)

    x_dict = {"item": torch.from_numpy(x_std).to(device), "attr": torch.from_numpy(attr_x).to(device)}
    tr_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
    va_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    n_pos_tr = max(1, int(y[tr_idx].sum()))
    n_neg_tr = max(1, len(tr_idx) - n_pos_tr)
    pos_w = min(5.0, math.sqrt(n_neg_tr / n_pos_tr))
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], dtype=torch.float32, device=device))

    model = HeteroAttrGNN(x_std.shape[1], hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    best_v = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = crit(model(x_dict, edge_dict)[tr_t], y_t[tr_t])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(crit(model(x_dict, edge_dict)[va_t], y_t[va_t]).item())
            if vl < best_v:
                best_v = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        return F.softmax(model(x_dict, edge_dict), dim=1)[:, 1].detach().cpu().numpy()


def resolve_bundle_target(bundle: dict, target_name: str):
    """Resolve the Target object from a load_case_bundle dict (b['target'] is a string name)."""
    tg = bundle.get("tg")
    if tg is not None and not isinstance(tg, str):
        return tg
    cand = bundle.get("target")
    if cand is not None and not isinstance(cand, str):
        return cand
    return load_target(target_name)


def build_rule_member(target_name: str, rows: list[dict], tg) -> tuple[np.ndarray, str, list[str], str]:
    """Build raw rule/domain features for the 5th base member (pure Python/NumPy)."""
    if target_name == "de_jobs":
        stack = CVD.stack_terms(json.loads((ROOT / "targets" / f"{target_name}.json").read_text(encoding="utf-8")).get("skills", {}))
        rule_raw = np.array([
            float(CVD.parts(str(r.get("title", "")), str(r.get("snippet", "")), tg, stack)["cv_score"])
            for r in rows
        ], dtype=np.float64)[:, None]
        rule_member_name = "cv_score"
        members = ["supcon_mlp", "hetero_conv", "mlp_baseline", "tfidf_feat", "cv_score"]
        note_tinybert = "TinyBERT not cached for de_jobs 462 rows in datasets/de_jobs/dense_scores/; used cv_score + hetero_conv instead."
    else:
        sim = TfidfSim(tg.positive, tg.negative)
        r_feats = []
        for r in rows:
            title = str(r.get("title", ""))
            snippet = str(r.get("snippet", ""))
            rr = classify(title, snippet, target=tg)
            tp, tn = sim.score(f"{title} {snippet}".strip())
            r_feats.append([1.0 if rr.match else 0.0, 1.0 if rr.gate else 0.0, float(tp - tn)])
        rule_raw = np.array(r_feats, dtype=np.float64)
        rule_member_name = "regex_rule"
        members = ["supcon_mlp", "hetero_conv", "mlp_baseline", "tfidf_feat", "regex_rule"]
        note_tinybert = ""
    return rule_raw, rule_member_name, members, note_tinybert


def run_case(
    target_name: str,
    folds: int = 5,
    repeats: int = 3,
    epochs: int = 120,
    hidden: int = 64,
    seed: int = 42,
    device: str = "cpu",
) -> dict:
    t0 = time.time()
    b = HQ.load_case_bundle(target_name, folds=folds, repeats=repeats, seed=seed)
    rows, y, x_raw, feat_names = b["rows"], b["y"], b["x_raw"], b["feat_names"]
    dense_map, folds_per_repeat = b["dense_map"], b["folds_per_repeat"]
    tg = resolve_bundle_target(b, target_name)
    n = len(y)

    non_dense_cols = [i for i, fn in enumerate(feat_names) if not fn.startswith("dense_")]
    if not non_dense_cols:
        non_dense_cols = list(range(x_raw.shape[1]))

    rule_raw, rule_member_name, members, note_tinybert = build_rule_member(target_name, rows, tg)

    bi_edges, n_attrs = HQ._build_bipartite_attr_edges(rows)
    meta_X_base = build_meta_features_base(rows, target_name, dense_map)

    oof_probs_by_repeat = []
    oof_preds_by_repeat = []
    thresh_history = {m: [] for m in members}
    member_stores = {
        m: {"ay": [], "as": [], "ap1": [], "rf1": [], "rauc": [], "rprauc": []}
        for m in members
    }

    for r_idx, fold_list in enumerate(folds_per_repeat):
        r_probs = {m: np.zeros(n, dtype=np.float64) for m in members}
        r_preds = {m: np.zeros(n, dtype=np.int64) for m in members}
        r_buf = {m: {"y": [], "s": [], "p": []} for m in members}

        for f_idx, te in enumerate(fold_list):
            fseed = seed + 5300 + r_idx * 100 + f_idx
            rnd = random.Random(fseed)
            te_set = set(te)
            tr_full = [i for i in range(n) if i not in te_set]
            tr_idx, val_idx = HQ._split_train_val(y, tr_full, rnd)
            x_std = HQ._standardize_fold(x_raw, tr_full)

            p_sc = _train_supcon_proj_fold(x_std, y, tr_full, tr_idx, val_idx, epochs, hidden, fseed, device)
            p_hc = _train_heteroconv_fold(x_std, y, bi_edges, n_attrs, tr_idx, val_idx, epochs, hidden, fseed + 31, device)
            p_mlp = HQ._train_mlp_fold(x_std, y, tr_idx, val_idx, epochs, hidden, 0.01, 5e-4, fseed + 61, device)
            x_lex = x_std[:, non_dense_cols]
            w_lex, b_lex = fit_l2_logreg(x_lex[tr_full], y[tr_full], l2=5.0)
            p_lex = predict_l2_logreg(x_lex, w_lex, b_lex)
            mu_r = rule_raw[tr_full].mean(axis=0, keepdims=True)
            sd_r = rule_raw[tr_full].std(axis=0, keepdims=True)
            sd_r = np.where(sd_r < 1e-6, 1.0, sd_r)
            r_std = (rule_raw - mu_r) / sd_r
            w_ru, b_ru = fit_l2_logreg(r_std[tr_full], y[tr_full], l2=1.0)
            p_ru = predict_l2_logreg(r_std, w_ru, b_ru)

            fold_probs = {
                "supcon_mlp": p_sc,
                "hetero_conv": p_hc,
                "mlp_baseline": p_mlp,
                "tfidf_feat": p_lex,
                rule_member_name: p_ru,
            }
            for mname, probs in fold_probs.items():
                t_f1 = GNN.tune_threshold(y[val_idx], probs[val_idx], min_recall=None)
                thresh_history[mname].append(float(t_f1))
                pr_te = (probs[te] >= t_f1).astype(np.int64)
                r_probs[mname][te] = probs[te]
                r_preds[mname][te] = pr_te
                r_buf[mname]["y"].extend(y[te].tolist())
                r_buf[mname]["s"].extend(probs[te].tolist())
                r_buf[mname]["p"].extend(pr_te.tolist())
                member_stores[mname]["ay"].extend(y[te].tolist())
                member_stores[mname]["as"].extend(probs[te].tolist())
                member_stores[mname]["ap1"].extend(pr_te.tolist())

        oof_probs_by_repeat.append(r_probs)
        oof_preds_by_repeat.append(r_preds)
        for mname in members:
            ry = np.array(r_buf[mname]["y"])
            rs = np.array(r_buf[mname]["s"])
            rp = np.array(r_buf[mname]["p"])
            member_stores[mname]["rf1"].append(GNN.binary_metrics(ry, rp)["f1"])
            member_stores[mname]["rauc"].append(GNN.roc_auc_score(ry, rs))
            member_stores[mname]["rprauc"].append(GNN.pr_auc_score(ry, rs))

    member_metrics = {}
    for mname, st in member_stores.items():
        ay = np.array(st["ay"], dtype=np.int64)
        as_ = np.array(st["as"], dtype=np.float64)
        ap1 = np.array(st["ap1"], dtype=np.int64)
        m1 = GNN.binary_metrics(ay, ap1)
        member_metrics[mname] = {
            "roc_auc": round(GNN.roc_auc_score(ay, as_), 4),
            "pr_auc": round(GNN.pr_auc_score(ay, as_), 4),
            "best_f1": round(m1["f1"], 4),
            "precision": round(m1["precision"], 4),
            "recall": round(m1["recall"], 4),
            "tp": int(m1["tp"]),
            "fp": int(m1["fp"]),
            "fn": int(m1["fn"]),
            "tn": int(m1["tn"]),
            "repeat_f1_mean": round(float(np.mean(st["rf1"])), 4),
            "repeat_f1_sd": round(float(np.std(st["rf1"])), 4),
            "repeat_prauc_mean": round(float(np.mean(st["rprauc"])), 4),
        }

    best_single_name = max(member_metrics.keys(), key=lambda k: (member_metrics[k]["best_f1"], member_metrics[k]["pr_auc"]))
    best_single_f1 = member_metrics[best_single_name]["best_f1"]
    best_single_prauc = member_metrics[best_single_name]["pr_auc"]

    pooled_y = np.concatenate([y for _ in range(repeats)])
    pooled_preds = {m: np.concatenate([oof_preds_by_repeat[r][m] for r in range(repeats)]) for m in members}
    diversity = compute_error_diversity(pooled_y, pooled_preds)

    meta = evaluate_oof_meta(y, folds_per_repeat, oof_probs_by_repeat, oof_preds_by_repeat, meta_X_base, seed=seed)
    stack_oof_mean = meta.pop("stack_oof_mean_per_row")
    for mk in ("stack_logreg", "stack_convex", "moe_gating"):
        meta[mk]["delta_f1_vs_best_single"] = round(meta[mk]["best_f1"] - best_single_f1, 4)
        meta[mk]["delta_prauc_vs_best_single"] = round(meta[mk]["pr_auc"] - best_single_prauc, 4)

    mean_member_probs = {
        m: np.mean(np.stack([oof_probs_by_repeat[r][m] for r in range(repeats)], axis=0), axis=0)
        for m in members
    }
    mean_member_thresh = {m: float(np.mean(thresh_history[m])) for m in members}
    label_audit = audit_label_noise(rows, y, mean_member_probs, mean_member_thresh, stack_oof_mean)

    return {
        "target": target_name,
        "n_rows": int(n),
        "n_pos": int(y.sum()),
        "n_neg": int(n - y.sum()),
        "members_list": members,
        "note": note_tinybert,
        "best_single_member": best_single_name,
        "best_single_f1": best_single_f1,
        "best_single_pr_auc": best_single_prauc,
        "members": member_metrics,
        "diversity": diversity,
        "meta": meta,
        "label_audit": label_audit,
        "elapsed_s": round(time.time() - t0, 2),
    }


def format_report_md(report: dict) -> str:
    lines = [
        "# EXP-033: Error Diversity, OOF Stacking (H-53), MoE Gating (H-54), Label-Noise Audit (H-55)",
        "",
        f"Protocol: {report['protocol']} | device={report['device']} | elapsed={report['elapsed_s']}s",
        "",
    ]
    for tgt, c in report["cases"].items():
        lines.append(f"## Case: {tgt} ({c['n_rows']} rows, pos={c['n_pos']}, neg={c['n_neg']})")
        if c.get("note"):
            lines.append(f"Note: {c['note']}")
        lines.append("")
        lines.append("### 1. Error Diversity (pooled OOF)")
        div = c["diversity"]
        lines.append(
            f"- mean Yule Q = **{div['mean_yule_q']}**, mean disagreement = **{div['mean_disagreement']}**, "
            f"mean error corr = **{div['mean_error_corr']}**, double-fault = **{div['mean_double_fault']}**, "
            f"oracle F1 = **{div['oracle_f1']}** (unsolved errors: {div['oracle_errors_left']}/{div['n_eval']})"
        )
        lines.append("")
        lines.append("| Pair | Err Corr | Disagreement | Yule Q | Double Fault |")
        lines.append("|---|---:|---:|---:|---:|")
        for p in div["pairs"]:
            lines.append(f"| {p['pair']} | {p['error_corr']:.4f} | {p['disagreement']:.4f} | {p['yule_q']:.4f} | {p['double_fault']:.4f} |")
        lines.append("")
        lines.append("### 2 & 3. Members vs Static Stacking vs Input-Dependent MoE Gating")
        lines.append("| Model | best-F1 | delta vs best single | PR-AUC | ROC-AUC | repeat F1 (mean±sd) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for mname, mm in c["members"].items():
            tag = " *(best single)*" if mname == c["best_single_member"] else ""
            lines.append(
                f"| {mname}{tag} | {mm['best_f1']:.4f} | {mm['best_f1'] - c['best_single_f1']:+.4f} | "
                f"{mm['pr_auc']:.4f} | {mm['roc_auc']:.4f} | {mm['repeat_f1_mean']:.4f}±{mm['repeat_f1_sd']:.4f} |"
            )
        for mk in ("stack_logreg", "stack_convex", "moe_gating"):
            mm = c["meta"][mk]
            lines.append(
                f"| **{mk}** | **{mm['best_f1']:.4f}** | **{mm['delta_f1_vs_best_single']:+.4f}** | "
                f"**{mm['pr_auc']:.4f}** | {mm['roc_auc']:.4f} | {mm['repeat_f1_mean']:.4f}±{mm['repeat_f1_sd']:.4f} |"
            )
        lines.append("")
        lines.append(f"- stack_logreg weights: {c['meta']['stack_logreg']['mean_member_weights']}")
        lines.append(f"- stack_convex weights: {c['meta']['stack_convex']['mean_member_weights']}")
        lines.append(f"- moe_gating mean weights: {c['meta']['moe_gating']['mean_gate_weights']}")
        lines.append("")
        lines.append("### 4. Label-Noise Audit (Duck Test)")
        la = c["label_audit"]["counts"]
        lines.append(
            f"- Cleanlab confident suspects: **{la['cleanlab_total']}** "
            f"(y=0 models say pos: {la['cleanlab_y0_models_pos']}, y=1 models say neg: {la['cleanlab_y1_models_neg']})"
        )
        lines.append(
            f"- Majority disagreement (>= {c['label_audit']['majority_needed']}/{len(c['members_list'])} + gap>=0.60): "
            f"**{la['majority_total']}** (y=0->1: {la['majority_y0_models_pos']}, y=1->0: {la['majority_y1_models_neg']})"
        )
        lines.append(
            f"- Strong consensus (>= {c['label_audit']['strong_consensus_needed']}/{len(c['members_list'])}): "
            f"**{la['strong_consensus_total']}** (y=0->1: {la['strong_consensus_y0_models_pos']}, y=1->0: {la['strong_consensus_y1_models_neg']})"
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def format_suspects_md(report: dict) -> str:
    lines = ["# EXP-033 Suspected Label Errors (Human Review Only — No Relabeling Done)", ""]
    for tgt, c in report["cases"].items():
        la = c["label_audit"]
        cnt = la["counts"]
        lines.append(f"## {tgt} ({la['n_rows']} rows)")
        lines.append(
            f"Cleanlab: {cnt['cleanlab_total']} | Majority: {cnt['majority_total']} | "
            f"Strong consensus: {cnt['strong_consensus_total']} | Any flag: {cnt['any_flag_total']}"
        )
        lines.append("")
        lines.append("| row | label | models | ens_p | votes | CL | Maj | Strong | title |")
        lines.append("|---:|---:|---:|---:|---:|:---:|:---:|:---:|---|")
        for s in la["suspects"]:
            title = s["title"].replace("|", "/").replace("\n", " ")
            lines.append(
                f"| {s['row_index']} | {s['label']} | {s['suggested_by_models']} | {s['ens_prob']:.3f} | "
                f"{s['disagree_votes']}/{s['total_members']} | {'Y' if s['cleanlab_flag'] else ''} | "
                f"{'Y' if s['majority_flag'] else ''} | {'Y' if s['strong_consensus_flag'] else ''} | {title} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cases = {}
    for tgt in ("a2179_screen", "de_jobs"):
        cases[tgt] = run_case(
            tgt,
            folds=args.folds,
            repeats=args.repeats,
            epochs=args.epochs,
            hidden=args.hidden,
            seed=args.seed,
            device=args.device,
        )

    report = {
        "id": "EXP-033",
        "protocol": f"{args.folds}-fold grouped CV x {args.repeats} repeats (seed={args.seed}, leak-free OOF)",
        "device": args.device,
        "elapsed_s": round(time.time() - t0, 2),
        "cases": cases,
    }

    (out_dir / "exp033_stacking.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "exp033_stacking.md").write_text(format_report_md(report), encoding="utf-8")
    suspects_doc = {
        tgt: {
            "counts": c["label_audit"]["counts"],
            "thresholds": c["label_audit"]["cleanlab_thresholds"],
            "suspects": c["label_audit"]["suspects"],
        }
        for tgt, c in cases.items()
    }
    (out_dir / "label_suspects.json").write_text(json.dumps(suspects_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "label_suspects.md").write_text(format_suspects_md(report), encoding="utf-8")
    print(format_report_md(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
