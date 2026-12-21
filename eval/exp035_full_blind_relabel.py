#!/usr/bin/env python3
"""EXP-035: Full blind relabel analysis (all 462 de_jobs rows) and side-by-side CV rerun.

Pure NumPy using the exact grouped 5-fold x 3-repeat CV splits (seed=42) and
feature matrices from eval/hypothesis_queue.py and eval/exp033_stacking_gating.py.
Does NOT recompute dense_scores (they do not depend on labels).
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import exp033_stacking_gating as E33  # noqa: E402
import hypothesis_queue as HQ  # noqa: E402


def _pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    n_pos = int(ys.sum())
    if n_pos == 0 or n_pos == len(ys):
        return 0.0
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float((prec * ys).sum() / n_pos)


def _roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    i = 0
    ps = p[order]
    while i < len(ps):
        j = i + 1
        while j < len(ps) and ps[j] == ps[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    sum_pos = float(ranks[y == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def eval_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    best_s, best_t, best_p, best_r = -1.0, 0.5, 0.0, 0.0
    for t in np.linspace(0.05, 0.95, 181):
        pred = (probs >= t).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_s:
            best_s = f1
            best_t = float(t)
            best_p = tp / (tp + fp) if (tp + fp) else 0.0
            best_r = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "best_f1": round(best_s, 4),
        "precision": round(best_p, 4),
        "recall": round(best_r, 4),
        "thr": round(best_t, 3),
        "pr_auc": round(_pr_auc(y_true, probs), 4),
        "roc_auc": round(_roc_auc(y_true, probs), 4),
    }


def _oof_base_members(
    x_raw: np.ndarray,
    non_dense_cols: list[int],
    all_cols: list[int],
    rule_raw: np.ndarray,
    y: np.ndarray,
    folds_per_repeat: list[list[list[int]]],
    rule_name: str,
) -> tuple[dict[str, np.ndarray], list[dict[str, np.ndarray]], list[dict[str, np.ndarray]]]:
    """Compute leak-free OOF probabilities for tfidf_feat, all_feat_logreg, and rule_name."""
    n = len(y)
    names = ["tfidf_feat", "all_feat_logreg", rule_name]
    mean_oof = {k: np.zeros(n, dtype=np.float64) for k in names}
    probs_by_repeat: list[dict[str, np.ndarray]] = []
    preds_by_repeat: list[dict[str, np.ndarray]] = []

    for fold_list in folds_per_repeat:
        rep_p = {k: np.zeros(n, dtype=np.float64) for k in names}
        rep_d = {k: np.zeros(n, dtype=np.int64) for k in names}
        for te in fold_list:
            te_set = set(te)
            tr_full = [i for i in range(n) if i not in te_set]
            x_std = HQ._standardize_fold(x_raw, tr_full)

            # tfidf_feat
            x_lex = x_std[:, non_dense_cols]
            w_l, b_l = E33.fit_l2_logreg(x_lex[tr_full], y[tr_full], l2=5.0)
            p_l_tr = E33.predict_l2_logreg(x_lex[tr_full], w_l, b_l)
            p_l_te = E33.predict_l2_logreg(x_lex[te], w_l, b_l)

            # all_feat_logreg
            x_all = x_std[:, all_cols]
            w_a, b_a = E33.fit_l2_logreg(x_all[tr_full], y[tr_full], l2=5.0)
            p_a_tr = E33.predict_l2_logreg(x_all[tr_full], w_a, b_a)
            p_a_te = E33.predict_l2_logreg(x_all[te], w_a, b_a)

            # profile rule (cv_score)
            mu_r = rule_raw[tr_full].mean(axis=0, keepdims=True)
            sd_r = rule_raw[tr_full].std(axis=0, keepdims=True)
            sd_r = np.where(sd_r < 1e-6, 1.0, sd_r)
            r_std = (rule_raw - mu_r) / sd_r
            w_r, b_r = E33.fit_l2_logreg(r_std[tr_full], y[tr_full], l2=2.0)
            p_r_tr = E33.predict_l2_logreg(r_std[tr_full], w_r, b_r)
            p_r_te = E33.predict_l2_logreg(r_std[te], w_r, b_r)

            for k, p_tr, p_te in (
                ("tfidf_feat", p_l_tr, p_l_te),
                ("all_feat_logreg", p_a_tr, p_a_te),
                (rule_name, p_r_tr, p_r_te),
            ):
                thr = eval_metrics(y[tr_full], p_tr)["thr"]
                rep_p[k][te] = p_te
                rep_d[k][te] = (p_te >= thr).astype(np.int64)

        for k in names:
            mean_oof[k] += rep_p[k] / len(folds_per_repeat)
        probs_by_repeat.append(rep_p)
        preds_by_repeat.append(rep_d)

    return mean_oof, probs_by_repeat, preds_by_repeat


def _eval_with_meta(
    x_raw: np.ndarray,
    non_dense_cols: list[int],
    all_cols: list[int],
    rule_raw: np.ndarray,
    meta_X_base: np.ndarray,
    y: np.ndarray,
    folds_per_repeat: list[list[list[int]]],
    rule_name: str,
    seed: int = 42,
) -> dict:
    mean_oof, probs_by_repeat, preds_by_repeat = _oof_base_members(
        x_raw, non_dense_cols, all_cols, rule_raw, y, folds_per_repeat, rule_name
    )
    out = {
        "tfidf_feat": eval_metrics(y, mean_oof["tfidf_feat"]),
        "all_feat_logreg": eval_metrics(y, mean_oof["all_feat_logreg"]),
        rule_name: eval_metrics(y, mean_oof[rule_name]),
    }
    meta = E33.evaluate_oof_meta(
        y=y,
        folds_per_repeat=folds_per_repeat,
        oof_probs_by_repeat=probs_by_repeat,
        oof_preds_by_repeat=preds_by_repeat,
        meta_X_base=meta_X_base,
        seed=seed,
    )
    for mname in ("stack_logreg", "stack_convex", "moe_gating"):
        ms = meta[mname]
        out[mname] = {
            "best_f1": round(float(ms.get("f1", ms.get("best_f1", 0.0))), 4),
            "precision": round(float(ms.get("precision", ms.get("p", 0.0))), 4),
            "recall": round(float(ms.get("recall", ms.get("r", 0.0))), 4),
            "pr_auc": round(float(ms["pr_auc"]), 4),
            "roc_auc": round(float(ms["roc_auc"]), 4),
        }
    return out


def run() -> dict:
    audit_path = ROOT / "datasets/de_jobs/exp035_blind_relabel.jsonl"
    audit = [json.loads(l) for l in audit_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    audit.sort(key=lambda r: r["row_index"])

    n = len(audit)
    y_old = np.array([int(r["old_label"]) for r in audit], dtype=int)
    y_new = np.array([int(r["blind_label"]) for r in audit], dtype=int)

    # Disagreement breakdown
    flips = [r for r in audit if r["disagreed"]]
    f01 = sum(1 for r in flips if r["old_label"] == 0 and r["blind_label"] == 1)
    f10 = sum(1 for r in flips if r["old_label"] == 1 and r["blind_label"] == 0)

    by_batch = {}
    for bname in ("exp034_blind", "exp035_blind_b1", "exp035_blind_b2", "exp035_blind_b3"):
        sub = [r for r in audit if r["source_batch"] == bname]
        d = [r for r in sub if r["disagreed"]]
        by_batch[bname] = {
            "rows": len(sub),
            "disagreements": len(d),
            "rate": round(len(d) / len(sub), 4),
            "flip_0_to_1": sum(1 for r in d if r["old_label"] == 0),
            "flip_1_to_0": sum(1 for r in d if r["old_label"] == 1),
        }
    sub_new = [r for r in audit if r["source_batch"] != "exp034_blind"]
    d_new = [r for r in sub_new if r["disagreed"]]
    by_batch["exp035_new_362"] = {
        "rows": len(sub_new),
        "disagreements": len(d_new),
        "rate": round(len(d_new) / len(sub_new), 4),
        "flip_0_to_1": sum(1 for r in d_new if r["old_label"] == 0),
        "flip_1_to_0": sum(1 for r in d_new if r["old_label"] == 1),
    }

    by_cat_acc: dict[str, dict] = defaultdict(lambda: {"rows": 0, "disagreements": 0, "flip_0_to_1": 0, "flip_1_to_0": 0, "new_positives": 0})
    for r in audit:
        st = by_cat_acc[r["role_category"]]
        st["rows"] += 1
        if r["blind_label"] == 1:
            st["new_positives"] += 1
        if r["disagreed"]:
            st["disagreements"] += 1
            if r["old_label"] == 0:
                st["flip_0_to_1"] += 1
            else:
                st["flip_1_to_0"] += 1
    by_category = {}
    for cat, st in sorted(by_cat_acc.items(), key=lambda kv: (-kv[1]["disagreements"], -kv[1]["rows"])):
        by_category[cat] = {**st, "rate": round(st["disagreements"] / st["rows"], 4)}

    # Load bundle (reads current labeled.jsonl = y_new) and build identical grouped CV splits
    b = HQ.load_case_bundle("de_jobs", folds=5, repeats=3, seed=42)
    rows, x_raw, feat_names = b["rows"], b["x_raw"], b["feat_names"]
    dense_map, folds_new = b["folds_per_repeat"] and b["dense_map"], b["folds_per_repeat"]
    tg = E33.resolve_bundle_target(b, "de_jobs")
    rule_raw, rule_name, _, _ = E33.build_rule_member("de_jobs", rows, tg)
    meta_X_base = E33.build_meta_features_base(rows, "de_jobs", dense_map)

    non_dense_cols = [i for i, fn in enumerate(feat_names) if not fn.startswith("dense_")]
    all_cols = list(range(x_raw.shape[1]))

    # Reconstruct exact pre-EXP-035 folds for y_old as well as shared folds
    groups = b["groups"]
    folds_old = [HQ.NCV.folds_grouped(y_old.tolist(), groups, 5, random.Random(42 + rep)) for rep in range(3)]

    cv_old = _eval_with_meta(x_raw, non_dense_cols, all_cols, rule_raw, meta_X_base, y_old, folds_old, rule_name, seed=42)
    cv_new = _eval_with_meta(x_raw, non_dense_cols, all_cols, rule_raw, meta_X_base, y_new, folds_new, rule_name, seed=42)

    return {
        "dataset": "de_jobs",
        "total_rows": n,
        "old_positives": int(y_old.sum()),
        "new_positives": int(y_new.sum()),
        "total_disagreements": len(flips),
        "disagreement_rate": round(len(flips) / n, 4),
        "flip_0_to_1": f01,
        "flip_1_to_0": f10,
        "exp034_ht_estimate_errors": 80.6,
        "exp034_ht_estimate_rate": 0.1745,
        "by_batch": by_batch,
        "by_role_category": by_category,
        "cv_old_labels_84bb4ca": cv_old,
        "cv_new_labels_exp035": cv_new,
    }


def main() -> None:
    print(json.dumps(run(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
