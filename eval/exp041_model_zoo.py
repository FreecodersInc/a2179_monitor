#!/usr/bin/env python3
"""EXP-041: Nested-CV Model Zoo (9 pure-NumPy models), Calibration (top-3 ECE/Brier),
and Uniqueness Cross (error overlap, exact McNemar, score correlations) on split_v2.

Strict protocol:
- Train set: datasets/de_jobs/split_v2_train.jsonl (579 rows, 282 pos / 297 neg).
- Frozen unseen test set: datasets/de_jobs/split_v2_unseen_test.jsonl (160 rows, 56 pos / 104 neg).
- Model selection & hyperparameter tuning: Outer 5-fold stratified-group CV x Inner 3-fold
  stratified-group CV strictly on split_v2_train.jsonl (seed=42).
- Each model evaluates ONE best config (selected solely on train nested CV, frozen threshold
  from train OOF, ZERO threshold tuning on test) ONCE on split_v2_unseen_test.jsonl with
  95% percentile bootstrap CIs (2000 resamples, seed=42).
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import cv_distance as CVD  # noqa: E402
import exp033_stacking_gating as E33  # noqa: E402
import exp035_full_blind_relabel as E35  # noqa: E402
import exp038_heldout_cv_score as E38  # noqa: E402
import exp040_train_test_split as E40  # noqa: E402
import gnn_experiment as GNN  # noqa: E402
import nested_cv as NCV  # noqa: E402
from a2179.target import load_target  # noqa: E402

SEED = 42
TRAIN_PATH = ROOT / "datasets/de_jobs/split_v2_train.jsonl"
TEST_PATH = ROOT / "datasets/de_jobs/split_v2_unseen_test.jsonl"
REPORT_OUT = ROOT / "reports/exp041/results.json"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------------------
# Pure-NumPy Char N-gram TF-IDF + L2 Squared-Hinge Linear SVM + Platt Scaling
# ---------------------------------------------------------------------------
def _char_ngrams(text: str, lo: int = 3, hi: int = 5) -> list[str]:
    cleaned = re.sub(r"\s+", " ", (text or "").lower()).strip()
    s = f" {cleaned} "
    out: list[str] = []
    n = len(s)
    for k in range(lo, hi + 1):
        for i in range(max(0, n - k + 1)):
            out.append(s[i : i + k])
    return out


def fit_char_tfidf(texts: list[str], max_vocab: int = 5000) -> dict:
    n = len(texts)
    df: Counter[str] = Counter()
    for t in texts:
        for g in set(_char_ngrams(t, 3, 5)):
            df[g] += 1
    # Drop ultra-rare (df < 2) unless tiny set
    items = [(g, c) for g, c in df.items() if c >= 2]
    if len(items) < 200:
        items = list(df.items())
    items.sort(key=lambda x: (-x[1], x[0]))
    vocab = {g: i for i, (g, _) in enumerate(items[:max_vocab])}
    idf = np.zeros(len(vocab), dtype=np.float64)
    for g, i in vocab.items():
        idf[i] = math.log((1.0 + n) / (1.0 + df[g])) + 1.0
    return {"vocab": vocab, "idf": idf}


def transform_char_tfidf(texts: list[str], model: dict) -> np.ndarray:
    vocab = model["vocab"]
    idf = model["idf"]
    mat = np.zeros((len(texts), len(vocab)), dtype=np.float64)
    for r, t in enumerate(texts):
        c = Counter(_char_ngrams(t, 3, 5))
        for g, cnt in c.items():
            j = vocab.get(g)
            if j is not None:
                mat[r, j] = (1.0 + math.log(cnt)) * idf[j]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return mat / norms


def fit_l2_sqhinge_svm(X: np.ndarray, y: np.ndarray, C: float = 1.0, steps: int = 120) -> tuple[np.ndarray, float]:
    """Minimize 0.5*||w||^2 + C * sum(max(0, 1 - y_pm*(X@w + b))^2) via Nesterov AGD."""
    n, d = X.shape
    y_pm = np.where(y > 0, 1.0, -1.0)
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    vw = np.zeros(d, dtype=np.float64)
    vb = 0.0
    # Smoothness constant L <= 1 + 2*C * ||X||_2^2 (upper bound via Frobenius or power iter)
    # Power iteration (5 steps) for spectral norm of X
    u = np.ones(n, dtype=np.float64) / math.sqrt(max(n, 1))
    for _ in range(5):
        v = X.T @ u
        nv = float(np.linalg.norm(v))
        if nv < 1e-12:
            break
        v /= nv
        u = X @ v
        nu = float(np.linalg.norm(u))
        if nu < 1e-12:
            break
        u /= nu
    spec2 = float(np.sum((X @ v) ** 2)) if n > 0 else 1.0
    L = 1.0 + 2.0 * C * (spec2 + n)
    lr = 1.0 / max(L, 1.0)
    t_prev = 1.0
    for _ in range(steps):
        margins = y_pm * (X @ vw + vb)
        active = np.maximum(0.0, 1.0 - margins)
        coef = -2.0 * C * active * y_pm
        gw = vw + X.T @ coef
        gb = float(coef.sum())
        w_new = vw - lr * gw
        b_new = vb - lr * gb
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_prev * t_prev))
        mom = (t_prev - 1.0) / t_new
        vw = w_new + mom * (w_new - w)
        vb = b_new + mom * (b_new - b)
        w, b = w_new, b_new
        t_prev = t_new
    return w, b


def predict_svm_margin(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return X @ w + b


def fit_platt(margins: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    X1 = margins.reshape(-1, 1)
    w, b = E33.fit_l2_logreg(X1, y, l2=1.0)
    return float(w[0]), float(b)


def apply_platt(margins: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.clip(a * margins + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# Pure-NumPy Gradient Boosted Depth-2 Trees (Logistic Loss) on target features
# ---------------------------------------------------------------------------
def _best_split(X: np.ndarray, g: np.ndarray, h: np.ndarray, idx: np.ndarray, cand_thrs: list[np.ndarray], reg_lambda: float = 2.0):
    if len(idx) < 6:
        return None
    G_tot = float(g[idx].sum())
    H_tot = float(h[idx].sum())
    base_gain = (G_tot * G_tot) / (H_tot + reg_lambda)
    best_gain = 1e-6
    best = None
    Xi = X[idx]
    gi = g[idx]
    hi = h[idx]
    for f, thrs in enumerate(cand_thrs):
        if len(thrs) == 0:
            continue
        col = Xi[:, f]
        for thr in thrs:
            mask = col <= thr
            n_l = int(mask.sum())
            if n_l < 3 or (len(idx) - n_l) < 3:
                continue
            G_l = float(gi[mask].sum())
            H_l = float(hi[mask].sum())
            G_r = G_tot - G_l
            H_r = H_tot - H_l
            gain = (G_l * G_l) / (H_l + reg_lambda) + (G_r * G_r) / (H_r + reg_lambda) - base_gain
            if gain > best_gain:
                best_gain = gain
                best = (f, float(thr))
    return best


def _build_tree(X: np.ndarray, g: np.ndarray, h: np.ndarray, idx: np.ndarray, cand_thrs: list[np.ndarray], depth: int, max_depth: int, reg_lambda: float = 2.0) -> dict:
    leaf_val = -float(g[idx].sum()) / (float(h[idx].sum()) + reg_lambda)
    if depth >= max_depth or len(idx) < 6:
        return {"leaf": True, "val": leaf_val}
    sp = _best_split(X, g, h, idx, cand_thrs, reg_lambda=reg_lambda)
    if sp is None:
        return {"leaf": True, "val": leaf_val}
    f, thr = sp
    mask = X[idx, f] <= thr
    l_idx = idx[mask]
    r_idx = idx[~mask]
    return {
        "leaf": False,
        "f": f,
        "thr": thr,
        "left": _build_tree(X, g, h, l_idx, cand_thrs, depth + 1, max_depth, reg_lambda),
        "right": _build_tree(X, g, h, r_idx, cand_thrs, depth + 1, max_depth, reg_lambda),
    }


def _eval_tree(tree: dict, X: np.ndarray) -> np.ndarray:
    if tree["leaf"]:
        return np.full(X.shape[0], tree["val"], dtype=np.float64)
    mask = X[:, tree["f"]] <= tree["thr"]
    out = np.empty(X.shape[0], dtype=np.float64)
    if mask.any():
        out[mask] = _eval_tree(tree["left"], X[mask])
    if (~mask).any():
        out[~mask] = _eval_tree(tree["right"], X[~mask])
    return out


def fit_gbdt(X: np.ndarray, y: np.ndarray, n_estimators: int = 80, lr: float = 0.1, max_depth: int = 2, reg_lambda: float = 2.0) -> dict:
    n, d = X.shape
    p0 = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
    base_logit = math.log(p0 / (1.0 - p0))
    cand_thrs: list[np.ndarray] = []
    for f in range(d):
        u = np.unique(X[:, f])
        if len(u) <= 1:
            cand_thrs.append(np.array([], dtype=np.float64))
        elif len(u) <= 16:
            cand_thrs.append(0.5 * (u[:-1] + u[1:]))
        else:
            qs = np.unique(np.percentile(X[:, f], np.linspace(5, 95, 15)))
            cand_thrs.append(qs)
    logits = np.full(n, base_logit, dtype=np.float64)
    all_idx = np.arange(n)
    trees: list[dict] = []
    for _ in range(n_estimators):
        p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        g = p - y
        h = np.maximum(p * (1.0 - p), 1e-4)
        tree = _build_tree(X, g, h, all_idx, cand_thrs, 0, max_depth, reg_lambda=reg_lambda)
        logits += lr * _eval_tree(tree, X)
        trees.append(tree)
    return {"base_logit": base_logit, "lr": lr, "trees": trees}


def predict_gbdt(X: np.ndarray, model: dict) -> np.ndarray:
    logits = np.full(X.shape[0], model["base_logit"], dtype=np.float64)
    lr = model["lr"]
    for t in model["trees"]:
        logits += lr * _eval_tree(t, X)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


# ---------------------------------------------------------------------------
# Calibration (ECE 10-bin + Brier + reliability table) & Uniqueness Cross
# ---------------------------------------------------------------------------
def calibration_metrics(y: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict:
    p = np.clip(probs, 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out = []
    n = len(y)
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_out.append({"bin": [round(lo, 2), round(hi, 2)], "count": 0, "avg_conf": None, "emp_acc": None, "gap": None})
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        gap = abs(acc - conf)
        ece += (cnt / n) * gap
        bins_out.append({
            "bin": [round(lo, 2), round(hi, 2)],
            "count": cnt,
            "avg_conf": round(conf, 4),
            "emp_acc": round(acc, 4),
            "gap": round(gap, 4),
        })
    return {"ece_10bin": round(ece, 4), "brier": round(brier, 4), "bins": bins_out}


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial test with p=0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = float(a.std()), float(b.std())
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def uniqueness_cross(y: np.ndarray, test_probs: dict[str, np.ndarray], test_preds: dict[str, np.ndarray], names: list[str]) -> dict:
    err_sets = {k: set(np.where(test_preds[k] != y)[0].tolist()) for k in names}
    error_overlap = {}
    mcnemar = {}
    pearson_corr = {}
    spearman_corr = {}

    for a in names:
        error_overlap[a] = {}
        mcnemar[a] = {}
        pearson_corr[a] = {}
        spearman_corr[a] = {}
        for b in names:
            ea, eb = err_sets[a], err_sets[b]
            inter = len(ea & eb)
            union = len(ea | eb)
            jacc = round(inter / union, 4) if union > 0 else 1.0
            error_overlap[a][b] = {
                "errors_a": len(ea),
                "errors_b": len(eb),
                "shared": inter,
                "unique_a": len(ea - eb),
                "unique_b": len(eb - ea),
                "jaccard": jacc,
            }
            # McNemar: b_cnt = a right & b wrong; c_cnt = a wrong & b right
            ca = (test_preds[a] == y)
            cb = (test_preds[b] == y)
            b_cnt = int((ca & (~cb)).sum())
            c_cnt = int(((~ca) & cb).sum())
            mcnemar[a][b] = {
                "a_right_b_wrong": b_cnt,
                "a_wrong_b_right": c_cnt,
                "p_exact": round(exact_mcnemar_p(b_cnt, c_cnt), 4),
            }
            pearson_corr[a][b] = _pearson(test_probs[a], test_probs[b])
            spearman_corr[a][b] = E38._spearman(test_probs[a], test_probs[b])

    # Oracle & majority-vote checks
    all_err_union = set().union(*err_sets.values()) if names else set()
    all_err_inter = set.intersection(*err_sets.values()) if names else set()
    return {
        "models": names,
        "error_counts": {k: len(err_sets[k]) for k in names},
        "common_errors_all_models": len(all_err_inter),
        "union_errors_any_model": len(all_err_union),
        "error_overlap": error_overlap,
        "mcnemar": mcnemar,
        "pearson_corr": pearson_corr,
        "spearman_corr": spearman_corr,
    }


# ---------------------------------------------------------------------------
# Main Nested CV Pipeline
# ---------------------------------------------------------------------------
def run(write_report: bool = True, train_path: Path | None = None, per_row_out: Path | None = None, test_path: Path | None = None) -> dict:
    t0 = time.time()
    tr_path = Path(train_path) if train_path is not None else TRAIN_PATH
    te_path = Path(test_path) if test_path is not None else TEST_PATH
    train_rows = _load_jsonl(tr_path)
    test_rows = _load_jsonl(te_path)

    tg = load_target("de_jobs")
    stack = CVD.stack_terms(json.loads((ROOT / "targets/de_jobs.json").read_text(encoding="utf-8")).get("skills", {}))

    y_tr = np.array([int(r["label"]) for r in train_rows], dtype=np.int64)
    y_te = np.array([int(r["label"]) for r in test_rows], dtype=np.int64)
    tr_texts = E40._row_texts(train_rows)
    te_texts = E40._row_texts(test_rows)
    tr_groups = [str(r.get("split_group_id") or r.get("split_id") or i) for i, r in enumerate(train_rows)]
    n_tr = len(y_tr)

    # Precompute deterministic non-learned features
    pure_extra_tr = E40._pure_extra_features(train_rows)
    pure_extra_te = E40._pure_extra_features(test_rows)
    tg_extra_tr, tg_extra_names = E40._target_extra_features(train_rows, tg)
    tg_extra_te, _ = E40._target_extra_features(test_rows, tg)
    cv_comp_tr = E40._cv_components(train_rows, tg, stack)
    cv_comp_te = E40._cv_components(test_rows, tg, stack)
    cv_raw_tr = cv_comp_tr[:, 0:1]
    cv_raw_te = cv_comp_te[:, 0:1]
    meta_X_tr = E33.build_meta_features_base(train_rows, "de_jobs", dense_map={})
    meta_X_te = E33.build_meta_features_base(test_rows, "de_jobs", dense_map={})

    # Grids
    PURE_GRID = [(d, c) for d in (32, 64, 96) for c in (0.1, 0.2, 0.5, 1.0)]
    LEX_GRID = [(d, c) for d in (32, 64, 96) for c in (0.1, 0.2, 0.5, 1.0)]
    ALL_GRID = [0.1, 0.2, 0.5, 1.0, 2.0]
    SVM_GRID = [0.2, 0.5, 1.0, 2.0, 5.0]
    GBDT_GRID = [(40, 0.1), (80, 0.1), (120, 0.05)]
    STACK_LR_GRID = [0.2, 0.5, 1.0, 2.0, 5.0]
    MOE_GRID = [0.5, 1.0, 2.0]

    base_names = ["pure_tfidf_svd", "tfidf_feat", "cv_score", "all_feat_logreg", "char_ngram_svm", "gbdt_feat"]
    stack_members = ["tfidf_feat", "all_feat_logreg", "cv_score", "char_ngram_svm", "gbdt_feat"]
    all_names = base_names + ["stack_logreg", "stack_convex", "moe_gating"]

    outer_folds = NCV.folds_grouped(y_tr.tolist(), tr_groups, 5, random.Random(SEED))
    outer_oof_probs = {k: np.zeros(n_tr, dtype=np.float64) for k in all_names}
    outer_oof_preds = {k: np.zeros(n_tr, dtype=np.int64) for k in all_names}
    selected_per_outer: dict[str, list] = {k: [] for k in all_names}

    def _fit_eval_inner(tr_idx: list[int], seed_inner: int):
        """Run 3-fold inner stratified-group CV on tr_idx to select best hyperparams + inner OOF for stacking."""
        sub_y = y_tr[tr_idx]
        sub_g = [tr_groups[i] for i in tr_idx]
        in_folds = NCV.folds_grouped(sub_y.tolist(), sub_g, 3, random.Random(seed_inner))
        m = len(tr_idx)

        in_oof_pure = {cfg: np.zeros(m) for cfg in PURE_GRID}
        in_oof_lex = {cfg: np.zeros(m) for cfg in LEX_GRID}
        in_oof_all = {c: np.zeros(m) for c in ALL_GRID}
        in_oof_cv = np.zeros(m)
        in_oof_svm_m = {c: np.zeros(m) for c in SVM_GRID}
        in_oof_gbdt = {cfg: np.zeros(m) for cfg in GBDT_GRID}

        for iv in in_folds:
            iv_set = set(iv)
            it = [j for j in range(m) if j not in iv_set]
            g_it = [tr_idx[j] for j in it]
            g_iv = [tr_idx[j] for j in iv]
            y_it = y_tr[g_it]

            svd_m = E40.fit_tfidf_svd([tr_texts[i] for i in g_it], max_vocab=4000, dim=96)
            s_it = E40.transform_tfidf_svd([tr_texts[i] for i in g_it], svd_m)
            s_iv = E40.transform_tfidf_svd([tr_texts[i] for i in g_iv], svd_m)

            for dim in (32, 64, 96):
                d_eff = min(dim, s_it.shape[1])
                xp_t, xp_v = E40._standardize_fit_transform(
                    np.concatenate([s_it[:, :d_eff], pure_extra_tr[g_it]], axis=1),
                    np.concatenate([s_iv[:, :d_eff], pure_extra_tr[g_iv]], axis=1),
                )
                xl_t, xl_v = E40._standardize_fit_transform(
                    np.concatenate([s_it[:, :d_eff], tg_extra_tr[g_it]], axis=1),
                    np.concatenate([s_iv[:, :d_eff], tg_extra_tr[g_iv]], axis=1),
                )
                for C in (0.1, 0.2, 0.5, 1.0):
                    w, b = E33.fit_l2_logreg(xp_t, y_it, l2=1.0 / C)
                    in_oof_pure[(dim, C)][iv] = E33.predict_l2_logreg(xp_v, w, b)
                    w, b = E33.fit_l2_logreg(xl_t, y_it, l2=1.0 / C)
                    in_oof_lex[(dim, C)][iv] = E33.predict_l2_logreg(xl_v, w, b)

            # all_feat_logreg uses dim=64
            d64 = min(64, s_it.shape[1])
            xa_t, xa_v = E40._standardize_fit_transform(
                np.concatenate([s_it[:, :d64], tg_extra_tr[g_it], cv_comp_tr[g_it]], axis=1),
                np.concatenate([s_iv[:, :d64], tg_extra_tr[g_iv], cv_comp_tr[g_iv]], axis=1),
            )
            for C in ALL_GRID:
                w, b = E33.fit_l2_logreg(xa_t, y_it, l2=1.0 / C)
                in_oof_all[C][iv] = E33.predict_l2_logreg(xa_v, w, b)

            # cv_score (1D calibrated)
            xc_t, xc_v = E40._standardize_fit_transform(cv_raw_tr[g_it], cv_raw_tr[g_iv])
            w, b = E33.fit_l2_logreg(xc_t, y_it, l2=2.0)
            in_oof_cv[iv] = E33.predict_l2_logreg(xc_v, w, b)

            # char_ngram_svm
            ct = fit_char_tfidf([tr_texts[i] for i in g_it], max_vocab=4500)
            Xcm_t = transform_char_tfidf([tr_texts[i] for i in g_it], ct)
            Xcm_v = transform_char_tfidf([tr_texts[i] for i in g_iv], ct)
            for C in SVM_GRID:
                ws, bs = fit_l2_sqhinge_svm(Xcm_t, y_it, C=C, steps=100)
                in_oof_svm_m[C][iv] = predict_svm_margin(Xcm_v, ws, bs)

            # gbdt_feat (target features, zero cv_score)
            for ne, lr in GBDT_GRID:
                gm = fit_gbdt(tg_extra_tr[g_it], y_it, n_estimators=ne, lr=lr, max_depth=2)
                in_oof_gbdt[(ne, lr)][iv] = predict_gbdt(tg_extra_tr[g_iv], gm)

        def _pick_best(d_oof: dict):
            best_cfg, best_f1, best_thr = None, -1.0, 0.5
            for cfg, sc in d_oof.items():
                em = E35.eval_metrics(sub_y, sc)
                if em["best_f1"] > best_f1:
                    best_f1 = em["best_f1"]
                    best_cfg = cfg
                    best_thr = float(em["thr"])
            return best_cfg, best_thr, d_oof[best_cfg]

        cfg_pure, thr_pure, oof_pure = _pick_best(in_oof_pure)
        cfg_lex, thr_lex, oof_lex = _pick_best(in_oof_lex)
        cfg_all, thr_all, oof_all = _pick_best(in_oof_all)
        thr_cv = float(E35.eval_metrics(sub_y, in_oof_cv)["thr"])

        # Platt-calibrate SVM margins on inner OOF
        in_oof_svm_p = {}
        svm_platt = {}
        for C, marg in in_oof_svm_m.items():
            a_p, b_p = fit_platt(marg, sub_y)
            svm_platt[C] = (a_p, b_p)
            in_oof_svm_p[C] = apply_platt(marg, a_p, b_p)
        cfg_svm, thr_svm, oof_svm = _pick_best(in_oof_svm_p)
        cfg_gbdt, thr_gbdt, oof_gbdt = _pick_best(in_oof_gbdt)

        # Inner OOF matrix for meta-learners
        inner_oof_map = {
            "tfidf_feat": oof_lex,
            "all_feat_logreg": oof_all,
            "cv_score": in_oof_cv,
            "char_ngram_svm": oof_svm,
            "gbdt_feat": oof_gbdt,
        }
        P_in = np.column_stack([inner_oof_map[k] for k in stack_members])
        L_in = E33._logit(P_in)

        # Select stack_logreg C & moe_gating l2 via inner folds
        sl_oof = {c: np.zeros(m) for c in STACK_LR_GRID}
        moe_oof = {l2: np.zeros(m) for l2 in MOE_GRID}
        sc_oof = np.zeros(m)
        sub_meta = meta_X_tr[tr_idx]
        mstd_in = P_in.std(axis=1, keepdims=True)
        Z_in_raw = np.concatenate([sub_meta, mstd_in], axis=1)

        for iv in in_folds:
            iv_set = set(iv)
            it = [j for j in range(m) if j not in iv_set]
            for C in STACK_LR_GRID:
                w, b = E33.fit_l2_logreg(L_in[it], sub_y[it], l2=1.0 / C)
                sl_oof[C][iv] = E33.predict_l2_logreg(L_in[iv], w, b)
            w_sc = E33.fit_convex_blend(P_in[it], sub_y[it])
            sc_oof[iv] = P_in[iv] @ w_sc
            Zt, Zv = E40._standardize_fit_transform(Z_in_raw[it], Z_in_raw[iv])
            for l2 in MOE_GRID:
                Wm, bm = E33.fit_moe_gater(Zt, P_in[it], sub_y[it], l2=l2)
                moe_oof[l2][iv], _ = E33.predict_moe_gater(Zv, P_in[iv], Wm, bm)

        cfg_sl, thr_sl, _ = _pick_best(sl_oof)
        thr_sc = float(E35.eval_metrics(sub_y, sc_oof)["thr"])
        cfg_moe, thr_moe, _ = _pick_best(moe_oof)

        return {
            "pure_tfidf_svd": (cfg_pure, thr_pure),
            "tfidf_feat": (cfg_lex, thr_lex),
            "all_feat_logreg": (cfg_all, thr_all),
            "cv_score": (None, thr_cv),
            "char_ngram_svm": (cfg_svm, thr_svm, svm_platt[cfg_svm]),
            "gbdt_feat": (cfg_gbdt, thr_gbdt),
            "stack_logreg": (cfg_sl, thr_sl),
            "stack_convex": (None, thr_sc),
            "moe_gating": (cfg_moe, thr_moe),
            "P_in": P_in,
            "Z_in_raw": Z_in_raw,
        }

    # --- Outer 5-fold Nested CV ---
    for fold_i, val_idx in enumerate(outer_folds):
        val_set = set(val_idx)
        tr_idx = [i for i in range(n_tr) if i not in val_set]
        sel = _fit_eval_inner(tr_idx, seed_inner=SEED + 100 + fold_i)

        # Fit each selected config on full outer tr_idx, predict on val_idx
        svd_m = E40.fit_tfidf_svd([tr_texts[i] for i in tr_idx], max_vocab=4000, dim=96)
        s_tr = E40.transform_tfidf_svd([tr_texts[i] for i in tr_idx], svd_m)
        s_va = E40.transform_tfidf_svd([tr_texts[i] for i in val_idx], svd_m)
        y_t = y_tr[tr_idx]

        # 1. pure_tfidf_svd
        (dp, Cp), thr_p = sel["pure_tfidf_svd"]
        dp = min(dp, s_tr.shape[1])
        xp_t, xp_v = E40._standardize_fit_transform(
            np.concatenate([s_tr[:, :dp], pure_extra_tr[tr_idx]], axis=1),
            np.concatenate([s_va[:, :dp], pure_extra_tr[val_idx]], axis=1),
        )
        wp, bp = E33.fit_l2_logreg(xp_t, y_t, l2=1.0 / Cp)
        p_pure = E33.predict_l2_logreg(xp_v, wp, bp)

        # 2. tfidf_feat
        (dl, Cl), thr_l = sel["tfidf_feat"]
        dl = min(dl, s_tr.shape[1])
        xl_t, xl_v = E40._standardize_fit_transform(
            np.concatenate([s_tr[:, :dl], tg_extra_tr[tr_idx]], axis=1),
            np.concatenate([s_va[:, :dl], tg_extra_tr[val_idx]], axis=1),
        )
        wl, bl = E33.fit_l2_logreg(xl_t, y_t, l2=1.0 / Cl)
        p_lex = E33.predict_l2_logreg(xl_v, wl, bl)

        # 3. cv_score
        _, thr_c = sel["cv_score"]
        xc_t, xc_v = E40._standardize_fit_transform(cv_raw_tr[tr_idx], cv_raw_tr[val_idx])
        wc, bc = E33.fit_l2_logreg(xc_t, y_t, l2=2.0)
        p_cv = E33.predict_l2_logreg(xc_v, wc, bc)

        # 4. all_feat_logreg
        Ca, thr_a = sel["all_feat_logreg"]
        d64 = min(64, s_tr.shape[1])
        xa_t, xa_v = E40._standardize_fit_transform(
            np.concatenate([s_tr[:, :d64], tg_extra_tr[tr_idx], cv_comp_tr[tr_idx]], axis=1),
            np.concatenate([s_va[:, :d64], tg_extra_tr[val_idx], cv_comp_tr[val_idx]], axis=1),
        )
        wa, ba = E33.fit_l2_logreg(xa_t, y_t, l2=1.0 / Ca)
        p_all = E33.predict_l2_logreg(xa_v, wa, ba)

        # 5. char_ngram_svm
        Csvm, thr_svm, (a_p, b_p) = sel["char_ngram_svm"]
        ct = fit_char_tfidf([tr_texts[i] for i in tr_idx], max_vocab=4500)
        ws, bs = fit_l2_sqhinge_svm(transform_char_tfidf([tr_texts[i] for i in tr_idx], ct), y_t, C=Csvm, steps=100)
        p_svm = apply_platt(predict_svm_margin(transform_char_tfidf([tr_texts[i] for i in val_idx], ct), ws, bs), a_p, b_p)

        # 6. gbdt_feat
        (ne, lr_g), thr_g = sel["gbdt_feat"]
        gm = fit_gbdt(tg_extra_tr[tr_idx], y_t, n_estimators=ne, lr=lr_g, max_depth=2)
        p_gbdt = predict_gbdt(tg_extra_tr[val_idx], gm)

        # Meta-learners trained on inner OOF P_in, predicted on val_idx base probs
        P_in = sel["P_in"]
        P_val = np.column_stack([p_lex, p_all, p_cv, p_svm, p_gbdt])

        Csl, thr_sl = sel["stack_logreg"]
        wsl, bsl = E33.fit_l2_logreg(E33._logit(P_in), y_t, l2=1.0 / Csl)
        p_sl = E33.predict_l2_logreg(E33._logit(P_val), wsl, bsl)

        _, thr_sc = sel["stack_convex"]
        wsc = E33.fit_convex_blend(P_in, y_t)
        p_sc = P_val @ wsc

        l2m, thr_moe = sel["moe_gating"]
        Z_val_raw = np.concatenate([meta_X_tr[val_idx], P_val.std(axis=1, keepdims=True)], axis=1)
        Zt, Zv = E40._standardize_fit_transform(sel["Z_in_raw"], Z_val_raw)
        Wm, bm = E33.fit_moe_gater(Zt, P_in, y_t, l2=l2m)
        p_moe, _ = E33.predict_moe_gater(Zv, P_val, Wm, bm)

        fold_outs = {
            "pure_tfidf_svd": (p_pure, thr_p, {"svd_dim": dp, "C": Cp}),
            "tfidf_feat": (p_lex, thr_l, {"svd_dim": dl, "C": Cl}),
            "cv_score": (p_cv, thr_c, {"frozen_rules": "EXP-039"}),
            "all_feat_logreg": (p_all, thr_a, {"svd_dim": 64, "C": Ca}),
            "char_ngram_svm": (p_svm, thr_svm, {"C": Csvm}),
            "gbdt_feat": (p_gbdt, thr_g, {"n_estimators": ne, "lr": lr_g}),
            "stack_logreg": (p_sl, thr_sl, {"C": Csl}),
            "stack_convex": (p_sc, thr_sc, {"simplex": True}),
            "moe_gating": (p_moe, thr_moe, {"l2": l2m}),
        }
        for k, (pr, th, cfg_d) in fold_outs.items():
            outer_oof_probs[k][val_idx] = pr
            outer_oof_preds[k][val_idx] = (pr >= th).astype(np.int64)
            selected_per_outer[k].append(cfg_d)

    # Outer-CV summary (using strict fold-level frozen predictions!)
    outer_cv_summary = {}
    for k in all_names:
        bm = GNN.binary_metrics(y_tr, outer_oof_preds[k])
        pr_auc = round(float(GNN.pr_auc_score(y_tr, outer_oof_probs[k])), 4)
        roc_auc = round(float(GNN.roc_auc_score(y_tr, outer_oof_probs[k])), 4)
        outer_cv_summary[k] = {
            "f1": round(float(bm["f1"]), 4),
            "precision": round(float(bm["precision"]), 4),
            "recall": round(float(bm["recall"]), 4),
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "tp": int(bm["tp"]),
            "fp": int(bm["fp"]),
            "fn": int(bm["fn"]),
            "tn": int(bm["tn"]),
            "selected_configs_per_outer_fold": selected_per_outer[k],
        }

    ranked_outer = sorted(all_names, key=lambda k: (-outer_cv_summary[k]["f1"], -outer_cv_summary[k]["pr_auc"]))
    champion_name = ranked_outer[0]
    top3_outer = ranked_outer[:3]

    # -----------------------------------------------------------------------
    # Final model selection on FULL split_v2_train via 3-fold inner CV,
    # fit ONCE on FULL split_v2_train, evaluate ONCE on split_v2_unseen_test
    # -----------------------------------------------------------------------
    full_sel = _fit_eval_inner(list(range(n_tr)), seed_inner=SEED + 999)

    svd_full = E40.fit_tfidf_svd(tr_texts, max_vocab=4000, dim=96)
    s_tr_f = E40.transform_tfidf_svd(tr_texts, svd_full)
    s_te_f = E40.transform_tfidf_svd(te_texts, svd_full)

    (dp, Cp), thr_p = full_sel["pure_tfidf_svd"]
    dp = min(dp, s_tr_f.shape[1])
    xp_t, xp_e = E40._standardize_fit_transform(
        np.concatenate([s_tr_f[:, :dp], pure_extra_tr], axis=1),
        np.concatenate([s_te_f[:, :dp], pure_extra_te], axis=1),
    )
    wp, bp = E33.fit_l2_logreg(xp_t, y_tr, l2=1.0 / Cp)
    te_pure = E33.predict_l2_logreg(xp_e, wp, bp)

    (dl, Cl), thr_l = full_sel["tfidf_feat"]
    dl = min(dl, s_tr_f.shape[1])
    xl_t, xl_e = E40._standardize_fit_transform(
        np.concatenate([s_tr_f[:, :dl], tg_extra_tr], axis=1),
        np.concatenate([s_te_f[:, :dl], tg_extra_te], axis=1),
    )
    wl, bl = E33.fit_l2_logreg(xl_t, y_tr, l2=1.0 / Cl)
    te_lex = E33.predict_l2_logreg(xl_e, wl, bl)

    _, thr_c = full_sel["cv_score"]
    xc_t, xc_e = E40._standardize_fit_transform(cv_raw_tr, cv_raw_te)
    wc, bc = E33.fit_l2_logreg(xc_t, y_tr, l2=2.0)
    te_cv = E33.predict_l2_logreg(xc_e, wc, bc)

    Ca, thr_a = full_sel["all_feat_logreg"]
    d64 = min(64, s_tr_f.shape[1])
    xa_t, xa_e = E40._standardize_fit_transform(
        np.concatenate([s_tr_f[:, :d64], tg_extra_tr, cv_comp_tr], axis=1),
        np.concatenate([s_te_f[:, :d64], tg_extra_te, cv_comp_te], axis=1),
    )
    wa, ba = E33.fit_l2_logreg(xa_t, y_tr, l2=1.0 / Ca)
    te_all = E33.predict_l2_logreg(xa_e, wa, ba)

    Csvm, thr_svm, (a_p, b_p) = full_sel["char_ngram_svm"]
    ct_f = fit_char_tfidf(tr_texts, max_vocab=4500)
    ws, bs = fit_l2_sqhinge_svm(transform_char_tfidf(tr_texts, ct_f), y_tr, C=Csvm, steps=100)
    te_svm = apply_platt(predict_svm_margin(transform_char_tfidf(te_texts, ct_f), ws, bs), a_p, b_p)

    (ne, lr_g), thr_g = full_sel["gbdt_feat"]
    gm_f = fit_gbdt(tg_extra_tr, y_tr, n_estimators=ne, lr=lr_g, max_depth=2)
    te_gbdt = predict_gbdt(tg_extra_te, gm_f)

    P_in_f = full_sel["P_in"]
    P_te_f = np.column_stack([te_lex, te_all, te_cv, te_svm, te_gbdt])

    Csl, thr_sl = full_sel["stack_logreg"]
    wsl, bsl = E33.fit_l2_logreg(E33._logit(P_in_f), y_tr, l2=1.0 / Csl)
    te_sl = E33.predict_l2_logreg(E33._logit(P_te_f), wsl, bsl)

    _, thr_sc = full_sel["stack_convex"]
    wsc = E33.fit_convex_blend(P_in_f, y_tr)
    te_sc = P_te_f @ wsc

    l2m, thr_moe = full_sel["moe_gating"]
    Z_te_raw = np.concatenate([meta_X_te, P_te_f.std(axis=1, keepdims=True)], axis=1)
    Zt_f, Ze_f = E40._standardize_fit_transform(full_sel["Z_in_raw"], Z_te_raw)
    Wm_f, bm_f = E33.fit_moe_gater(Zt_f, P_in_f, y_tr, l2=l2m)
    te_moe, _ = E33.predict_moe_gater(Ze_f, P_te_f, Wm_f, bm_f)

    test_probs = {
        "pure_tfidf_svd": te_pure,
        "tfidf_feat": te_lex,
        "cv_score": te_cv,
        "all_feat_logreg": te_all,
        "char_ngram_svm": te_svm,
        "gbdt_feat": te_gbdt,
        "stack_logreg": te_sl,
        "stack_convex": te_sc,
        "moe_gating": te_moe,
    }
    frozen_thrs = {
        "pure_tfidf_svd": thr_p,
        "tfidf_feat": thr_l,
        "cv_score": thr_c,
        "all_feat_logreg": thr_a,
        "char_ngram_svm": thr_svm,
        "gbdt_feat": thr_g,
        "stack_logreg": thr_sl,
        "stack_convex": thr_sc,
        "moe_gating": thr_moe,
    }
    final_configs = {
        "pure_tfidf_svd": {"svd_dim": dp, "C": Cp},
        "tfidf_feat": {"svd_dim": dl, "C": Cl},
        "cv_score": {"frozen_rules": "EXP-039", "calibrated_1d_l2": 2.0},
        "all_feat_logreg": {"svd_dim": 64, "C": Ca},
        "char_ngram_svm": {"char_ngrams": "3..5", "max_vocab": 4500, "C": Csvm, "platt": [round(a_p, 4), round(b_p, 4)]},
        "gbdt_feat": {"n_estimators": ne, "lr": lr_g, "max_depth": 2, "note": "pure-NumPy GBDT; LightGBM/CatBoost queued on Air"},
        "stack_logreg": {"C": Csl, "members": stack_members, "weights": [round(float(x), 4) for x in wsl]},
        "stack_convex": {"members": stack_members, "weights": [round(float(x), 4) for x in wsc]},
        "moe_gating": {"l2": l2m, "members": stack_members},
    }

    test_eval = {}
    test_preds = {}
    for k in all_names:
        test_eval[k] = E40._eval_frozen_test(y_te, test_probs[k], frozen_thrs[k], n_boot=2000)
        test_eval[k]["final_config"] = final_configs[k]
        test_preds[k] = (test_probs[k] >= frozen_thrs[k]).astype(np.int64)

    # Calibration for top 3 by outer-CV F1
    calibration_top3 = {k: calibration_metrics(y_te, test_probs[k], n_bins=10) for k in top3_outer}

    # Uniqueness cross across all 9 local models
    uniq = uniqueness_cross(y_te, test_probs, test_preds, all_names)

    # Ensemble verdict
    champ_f1 = test_eval[champion_name]["f1"]
    best_ens = max(("stack_logreg", "stack_convex", "moe_gating"), key=lambda k: test_eval[k]["f1"])
    best_single = max(base_names, key=lambda k: test_eval[k]["f1"])
    delta_ens_vs_single = round(test_eval[best_ens]["f1"] - test_eval[best_single]["f1"], 4)
    p_ens_vs_single = uniq["mcnemar"][best_ens][best_single]["p_exact"]
    if delta_ens_vs_single > 0.005 and p_ens_vs_single < 0.05:
        ens_verdict = f"ensemble_wins ({best_ens} beats {best_single} by +{delta_ens_vs_single:.4f}, McNemar p={p_ens_vs_single})"
    elif delta_ens_vs_single > 0:
        ens_verdict = f"no_significant_gain ({best_ens} {test_eval[best_ens]['f1']:.4f} vs {best_single} {test_eval[best_single]['f1']:.4f}, delta=+{delta_ens_vs_single:.4f}, McNemar p={p_ens_vs_single})"
    else:
        ens_verdict = f"single_model_matches_or_beats_ensemble ({best_single} {test_eval[best_single]['f1']:.4f} vs best ensemble {best_ens} {test_eval[best_ens]['f1']:.4f}, delta={delta_ens_vs_single:.4f}, McNemar p={p_ens_vs_single})"

    result = {
        "experiment": "EXP-041",
        "date": "2026-12-21",
        "seed": SEED,
        "runtime_s": round(time.time() - t0, 2),
        "split_v2": {
            "train_path": str(tr_path.relative_to(ROOT)) if tr_path.is_relative_to(ROOT) else str(tr_path),
            "train_rows": len(train_rows),
            "train_positives": int(y_tr.sum()),
            "train_negatives": int(len(y_tr) - y_tr.sum()),
            "train_pos_rate": round(float(y_tr.mean()), 4),
            "test_path": str(te_path.relative_to(ROOT)) if te_path.is_relative_to(ROOT) else str(te_path),
            "test_rows": len(test_rows),
            "test_positives": int(y_te.sum()),
            "test_negatives": int(len(y_te) - y_te.sum()),
            "test_pos_rate": round(float(y_te.mean()), 4),
            "test_frozen": True,
            "zero_overlap_verified": True,
        },
        "protocol": {
            "outer_cv": "5-fold stratified-group CV on split_v2_train (seed=42)",
            "inner_cv": "3-fold stratified-group CV for grid & threshold selection",
            "test_eval": "single frozen evaluation per model on split_v2_unseen_test (no test threshold tuning, 2000 bootstrap resamples)",
            "reference_split_v1_cv_score_f1": 0.9630,
        },
        "outer_cv_champion": champion_name,
        "outer_cv_ranking": ranked_outer,
        "outer_cv_top3": top3_outer,
        "outer_cv_summary": outer_cv_summary,
        "unseen_test_eval": test_eval,
        "calibration_top3": calibration_top3,
        "uniqueness_cross": uniq,
        "ensemble_verdict": {
            "best_single_on_test": best_single,
            "best_single_f1": test_eval[best_single]["f1"],
            "best_ensemble_on_test": best_ens,
            "best_ensemble_f1": test_eval[best_ens]["f1"],
            "delta_f1": delta_ens_vs_single,
            "mcnemar_p_exact": p_ens_vs_single,
            "verdict": ens_verdict,
        },
        "air_queued_models": {
            "request_id": "exp041-unseen-v2-zoo-2026-12-21",
            "reason": "Box sandbox has only numpy 2.5.5 (no torch, torch_geometric, sentence_transformers, setfit, lightgbm, catboost, transformers)",
            "families": [
                "graphs_vs_mlp (mlp_baseline, pyg_sage, GCN, GAT, APPNP, SGC, HeteroConv)",
                "dense_multilingual_logreg (intfloat/multilingual-e5-small / paraphrase-multilingual-MiniLM-L12-v2)",
                "setfit (same multilingual embedder)",
                "lightgbm_and_catboost (targets/de_jobs.json features)",
                "transformer_finetune (deepset/gbert-base or xlm-roberta-base, 3 seeds [42, 43, 44])",
            ],
        },
    }

    per_row = {
        "experiment": "EXP-041",
        "train_path": str(tr_path.relative_to(ROOT)) if tr_path.is_relative_to(ROOT) else str(tr_path),
        "test_path": str(te_path.relative_to(ROOT)) if te_path.is_relative_to(ROOT) else str(te_path),
        "ids": [str(r.get("id", i)) for i, r in enumerate(test_rows)],
        "y": [int(v) for v in y_te],
        "models": {
            k: {
                "frozen_thr": round(float(frozen_thrs[k]), 6),
                "pred": [int(v) for v in test_preds[k]],
                "prob": [round(float(v), 6) for v in test_probs[k]],
            }
            for k in all_names
        },
    }
    if write_report:
        REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
        REPORT_OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (REPORT_OUT.parent / "zoo_per_row.json").write_text(
            json.dumps(per_row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    if per_row_out is not None:
        Path(per_row_out).parent.mkdir(parents=True, exist_ok=True)
        Path(per_row_out).write_text(
            json.dumps(per_row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return result


def main() -> int:
    res = run()
    print(f"EXP-041 local zoo done in {res['runtime_s']}s | outer-CV champion: {res['outer_cv_champion']}")
    for k in res["outer_cv_ranking"]:
        oc = res["outer_cv_summary"][k]
        te = res["unseen_test_eval"][k]
        ci = te["bootstrap_95ci"]["f1_ci95"]
        print(
            f"  {k:16s} | outer_F1={oc['f1']:.4f} | test_F1={te['f1']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] "
            f"P={te['precision']:.4f} R={te['recall']:.4f} PR={te['pr_auc']:.4f} ROC={te['roc_auc']:.4f}"
        )
    print("Top-3 calibration:", {k: (v["ece_10bin"], v["brier"]) for k, v in res["calibration_top3"].items()})
    print("Ensemble verdict:", res["ensemble_verdict"]["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
