#!/usr/bin/env python3
"""EXP-034: Blind label-audit statistics and side-by-side old vs blind-new metrics.

Pure NumPy using the exact grouped 5-fold x 3-repeat CV splits and feature matrices
from `eval/hypothesis_queue.py` and `eval/exp033_stacking_gating.py`.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import exp033_stacking_gating as E33  # noqa: E402
import hypothesis_queue as HQ  # noqa: E402


def fisher_exact(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """Return (one_sided_greater_p, two_sided_p) for 2x2 table [[a, b], [c, d]]."""
    n1, n2 = a + b, c + d
    k = a + c
    n = n1 + n2

    def hyper(x: int) -> float:
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)

    lo = max(0, k - n2)
    hi = min(n1, k)
    p_obs = hyper(a)
    p_one = sum(hyper(x) for x in range(a, hi + 1))
    p_two = sum(hyper(x) for x in range(lo, hi + 1) if hyper(x) <= p_obs + 1e-12)
    return min(1.0, p_one), min(1.0, p_two)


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
    best_s, best_t = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 181):
        pred = (probs >= t).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_s:
            best_s, best_t = f1, float(t)
    return {
        "best_f1": round(best_s, 4),
        "thr": round(best_t, 3),
        "pr_auc": round(_pr_auc(y_true, probs), 4),
        "roc_auc": round(_roc_auc(y_true, probs), 4),
    }


def _oof_logreg(x_raw: np.ndarray, cols: list[int], y: np.ndarray, folds_per_repeat: list, l2: float = 5.0) -> np.ndarray:
    n = len(y)
    oof = np.zeros(n, dtype=float)
    for fold_list in folds_per_repeat:
        rep_p = np.zeros(n, dtype=float)
        for te in fold_list:
            te_set = set(te)
            tr_full = [i for i in range(n) if i not in te_set]
            x_std = HQ._standardize_fold(x_raw, tr_full)
            x_sub = x_std[:, cols]
            w, b_val = E33.fit_l2_logreg(x_sub[tr_full], y[tr_full], l2=l2)
            rep_p[te] = E33.predict_l2_logreg(x_sub[te], w, b_val)
        oof += rep_p / len(folds_per_repeat)
    return oof


def _oof_rule(rule_raw: np.ndarray, y: np.ndarray, folds_per_repeat: list) -> np.ndarray:
    n = len(y)
    oof = np.zeros(n, dtype=float)
    for fold_list in folds_per_repeat:
        rep_p = np.zeros(n, dtype=float)
        for te in fold_list:
            te_set = set(te)
            tr_full = [i for i in range(n) if i not in te_set]
            mu = rule_raw[tr_full].mean(axis=0, keepdims=True)
            sd = rule_raw[tr_full].std(axis=0, keepdims=True)
            sd = np.where(sd < 1e-6, 1.0, sd)
            r_std = (rule_raw - mu) / sd
            w, b_val = E33.fit_l2_logreg(r_std[tr_full], y[tr_full], l2=2.0)
            rep_p[te] = E33.predict_l2_logreg(r_std[te], w, b_val)
        oof += rep_p / len(folds_per_repeat)
    return oof


def run_case(case_name: str) -> dict:
    data_path = ROOT / "datasets/de_jobs/labeled_pre_exp035.jsonl" if case_name == "de_jobs" else None
    b = HQ.load_case_bundle(case_name, folds=5, repeats=3, seed=42, data_path=data_path)
    rows, y_old, x_raw, feat_names = b["rows"], b["y"].astype(int), b["x_raw"], b["feat_names"]
    folds_per_repeat = b["folds_per_repeat"]
    tg = E33.resolve_bundle_target(b, case_name)
    rule_raw, rule_name, _, _ = E33.build_rule_member(case_name, rows, tg)

    non_dense_cols = [i for i, fn in enumerate(feat_names) if not fn.startswith("dense_")]
    all_cols = list(range(x_raw.shape[1]))

    audit = [json.loads(l) for l in (ROOT / f"datasets/{case_name}/exp034_blind_audit.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    unb_path = ROOT / f"datasets/{case_name}/exp033_unblinded_review.jsonl"
    unb = {}
    if unb_path.exists():
        unb = {r["row_index"]: r["exp033_unblinded_label"] for r in (json.loads(l) for l in unb_path.read_text(encoding="utf-8").splitlines() if l.strip())}

    in_err = sum(1 for r in audit if r["is_suspect"] and r["disagreed"])
    in_ok = sum(1 for r in audit if r["is_suspect"] and not r["disagreed"])
    out_err = sum(1 for r in audit if not r["is_suspect"] and r["disagreed"])
    out_ok = sum(1 for r in audit if not r["is_suspect"] and not r["disagreed"])
    in_n, out_n = in_err + in_ok, out_err + out_ok
    in_rate = in_err / in_n if in_n else 0.0
    out_rate = out_err / out_n if out_n else 0.0
    p_one, p_two = fisher_exact(in_err, in_ok, out_err, out_ok)

    n_total = len(rows)
    n_nonsusp_total = n_total - in_n
    est_total_errors = in_err + out_rate * n_nonsusp_total
    est_total_rate = est_total_errors / n_total

    y_blind_full = y_old.copy()
    for r in audit:
        y_blind_full[r["row_index"]] = int(r["blind_label"])
    y_unb_full = y_old.copy()
    for idx, lbl in unb.items():
        y_unb_full[idx] = int(lbl)

    sample_idxs = np.array([r["row_index"] for r in audit], dtype=int)
    y_old_s = y_old[sample_idxs]
    y_blind_s = y_blind_full[sample_idxs]
    y_unb_s = y_unb_full[sample_idxs]

    # Fixed OOF models trained on old labels (zero leakage)
    p_lex_old = _oof_logreg(x_raw, non_dense_cols, y_old, folds_per_repeat, l2=5.0)
    p_all_old = _oof_logreg(x_raw, all_cols, y_old, folds_per_repeat, l2=5.0)
    p_rule_old = _oof_rule(rule_raw, y_old, folds_per_repeat)

    # Retrained OOF models on blind-patched and suspect-only-patched labels
    p_lex_blind = _oof_logreg(x_raw, non_dense_cols, y_blind_full, folds_per_repeat, l2=5.0)
    p_all_blind = _oof_logreg(x_raw, all_cols, y_blind_full, folds_per_repeat, l2=5.0)
    p_lex_unb = _oof_logreg(x_raw, non_dense_cols, y_unb_full, folds_per_repeat, l2=5.0) if unb else p_lex_old
    p_all_unb = _oof_logreg(x_raw, all_cols, y_unb_full, folds_per_repeat, l2=5.0) if unb else p_all_old

    return {
        "case": case_name,
        "dataset_rows": n_total,
        "sample_rows": len(audit),
        "inside_suspects": {"errors": in_err, "total": in_n, "rate": round(in_rate, 4)},
        "outside_suspects": {"errors": out_err, "total": out_n, "rate": round(out_rate, 4)},
        "enrichment_ratio": round(in_rate / out_rate, 2) if out_rate > 0 else None,
        "fisher_p_one_sided": round(p_one, 6),
        "fisher_p_two_sided": round(p_two, 6),
        "estimated_full_dataset_errors": round(est_total_errors, 1),
        "estimated_full_dataset_error_rate": round(est_total_rate, 4),
        "sample_eval_fixed_old_oof_model": {
            "tfidf_feat_on_old": eval_metrics(y_old_s, p_lex_old[sample_idxs]),
            "tfidf_feat_on_blind": eval_metrics(y_blind_s, p_lex_old[sample_idxs]),
            "tfidf_feat_on_unblinded_suspect_only": eval_metrics(y_unb_s, p_lex_old[sample_idxs]),
            "all_feat_logreg_on_old": eval_metrics(y_old_s, p_all_old[sample_idxs]),
            "all_feat_logreg_on_blind": eval_metrics(y_blind_s, p_all_old[sample_idxs]),
            "all_feat_logreg_on_unblinded_suspect_only": eval_metrics(y_unb_s, p_all_old[sample_idxs]),
            f"{rule_name}_on_old": eval_metrics(y_old_s, p_rule_old[sample_idxs]),
            f"{rule_name}_on_blind": eval_metrics(y_blind_s, p_rule_old[sample_idxs]),
        },
        "full_dataset_retrained_oof": {
            "tfidf_feat_old": eval_metrics(y_old, p_lex_old),
            "tfidf_feat_blind_patched": eval_metrics(y_blind_full, p_lex_blind),
            "tfidf_feat_unblinded_suspect_only": eval_metrics(y_unb_full, p_lex_unb),
            "all_feat_logreg_old": eval_metrics(y_old, p_all_old),
            "all_feat_logreg_blind_patched": eval_metrics(y_blind_full, p_all_blind),
            "all_feat_logreg_unblinded_suspect_only": eval_metrics(y_unb_full, p_all_unb),
        },
    }


def main() -> None:
    out = {c: run_case(c) for c in ("a2179_screen", "de_jobs")}
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
