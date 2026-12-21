#!/usr/bin/env python3
"""EXP-039: Blind holdout relabel (EXP-039) + frozen EXP-036 evaluation + post-hoc cv_score rule fixes.

Part A (Step 1, clean / uncontaminated):
  Evaluates the FROZEN EXP-036 cv_score rules (commit 3db0065, frozen train threshold 0.260, zero tuning)
  and zero-shot tfidf_feat (trained on EXP-035 labeled.jsonl, frozen thr 0.460) on the blind-relabeled
  datasets/de_jobs/holdout.jsonl (150 rows, 87 positives, label_version="EXP-039", shuffled seed=20261221
  strictly per docs/labeling_rules_2026-12-21.md).

Part B (Step 2, post-hoc rule fixes — CONTAMINATED on holdout):
  Evaluates the updated targets/de_jobs.json + eval/cv_distance.py rules (fixing EXP-038 rule holes:
  IT/Client/Endpoint/Windows/ChromeOS Platform FP, jr/jr. LOW seniority, and 7 rare IC phrasings)
  on:
    1) EXP-035 datasets/de_jobs/labeled.jsonl via 5-fold x 3-repeat grouped CV (seed=42),
       verifying no regression vs EXP-036 (0.9765).
    2) Blind-relabeled datasets/de_jobs/holdout.jsonl (at frozen train threshold).
       NOTE: holdout.jsonl is CONTAMINATED for Part B post-hoc fixes; a fresh unseen set is
       required for a clean generalization estimate.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import cv_distance as CVD  # noqa: E402
import exp033_stacking_gating as E33  # noqa: E402
import exp035_full_blind_relabel as E35  # noqa: E402
import exp038_heldout_cv_score as E38  # noqa: E402
import hypothesis_queue as HQ  # noqa: E402
from a2179.target import load_target  # noqa: E402


FROZEN_EXP036_COMMIT = "3db0065"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _eval_binary(y: np.ndarray, s: np.ndarray, frozen_thr: float) -> dict:
    best = E35.eval_metrics(y, s)
    return {
        "at_frozen_train_thr": E38._metrics_at_thr(y, s, frozen_thr),
        "at_holdout_best_thr": best,
        "pr_auc": best["pr_auc"],
        "roc_auc": best["roc_auc"],
        "spearman": E38._spearman(s, y.astype(np.float64)),
    }


def _disagreements(rows: list[dict], scores: np.ndarray, y: np.ndarray, thr: float) -> list[dict]:
    out = []
    for r, sc, yt in zip(rows, scores, y):
        pred = 1 if sc >= thr else 0
        if pred != int(yt):
            out.append({
                "id": r["id"],
                "kind": "FP" if pred == 1 else "FN",
                "cv_score": round(float(sc), 4),
                "blind_label": int(yt),
                "esci": r.get("esci", ""),
                "esci_text": r.get("esci_text", ""),
                "role_category": r.get("role_category", ""),
                "title": r.get("title", ""),
                "company": r.get("company", ""),
            })
    return out


def run(step1_only: bool = False) -> dict:
    lab_rows = _load_jsonl(ROOT / "datasets/de_jobs/labeled.jsonl")
    hold_rows = _load_jsonl(ROOT / "datasets/de_jobs/holdout.jsonl")
    audit_rows = _load_jsonl(ROOT / "datasets/de_jobs/exp039_blind_holdout.jsonl")

    assert len(lab_rows) == 462
    assert len(hold_rows) == 150
    assert len(audit_rows) == 150

    y_train = np.array([int(r["label"]) for r in lab_rows], dtype=int)
    y_blind = np.array([int(r["label"]) for r in hold_rows], dtype=int)
    y_esci = np.array([1 if r["esci"] in ("E", "S") else 0 for r in hold_rows], dtype=int)
    y_esci_text = np.array([1 if r["esci_text"] in ("E", "S") else 0 for r in hold_rows], dtype=int)

    # Disagreement breakdown: old esci vs new blind labels
    flips_vs_esci = []
    for r, yb, ye in zip(hold_rows, y_blind, y_esci):
        if int(yb) != int(ye):
            flips_vs_esci.append({
                "id": r["id"],
                "direction": f"{int(ye)}->{int(yb)}",
                "old_esci": r["esci"],
                "old_esci_text": r["esci_text"],
                "blind_label": int(yb),
                "role_category": r.get("role_category", ""),
                "title": r["title"],
                "company": r["company"],
                "blind_reason": r.get("blind_reason", ""),
            })

    relabel_summary = {
        "path": "datasets/de_jobs/holdout.jsonl",
        "pre_archive_path": "datasets/de_jobs/holdout_pre_exp039.jsonl",
        "audit_path": "datasets/de_jobs/exp039_blind_holdout.jsonl",
        "label_version": "EXP-039",
        "shuffle_seed": 20261221,
        "rows": len(hold_rows),
        "blind_positives": int(y_blind.sum()),
        "blind_negatives": int((1 - y_blind).sum()),
        "old_esci_positives": int(y_esci.sum()),
        "old_esci_text_positives": int(y_esci_text.sum()),
        "disagreement_vs_old_esci": {
            "total": int((y_blind != y_esci).sum()),
            "rate": round(float((y_blind != y_esci).mean()), 4),
            "0_to_1": int(((y_esci == 0) & (y_blind == 1)).sum()),
            "1_to_0": int(((y_esci == 1) & (y_blind == 0)).sum()),
            "flips": flips_vs_esci,
        },
        "disagreement_vs_old_esci_text": {
            "total": int((y_blind != y_esci_text).sum()),
            "rate": round(float((y_blind != y_esci_text).mean()), 4),
            "0_to_1": int(((y_esci_text == 0) & (y_blind == 1)).sum()),
            "1_to_0": int(((y_esci_text == 1) & (y_blind == 0)).sum()),
        },
        "role_category_counts": dict(Counter(r.get("role_category", "") for r in hold_rows).most_common()),
    }

    # --- STEP 1: FROZEN EXP-036 evaluation (from commit 3db0065, zero tuning) ---
    cv_tr_frozen = E38._score_old_rules(lab_rows, FROZEN_EXP036_COMMIT)
    cv_ho_frozen = E38._score_old_rules(hold_rows, FROZEN_EXP036_COMMIT)
    assert cv_tr_frozen is not None and cv_ho_frozen is not None, f"git show {FROZEN_EXP036_COMMIT} failed"

    frozen_cv_thr = E35.eval_metrics(y_train, cv_tr_frozen)["thr"]
    mu_r, sd_r = float(cv_tr_frozen.mean()), float(cv_tr_frozen.std()) or 1.0
    w_r, b_r = E33.fit_l2_logreg(((cv_tr_frozen - mu_r) / sd_r)[:, None], y_train, l2=2.0)
    p_cv_tr = E33.predict_l2_logreg(((cv_tr_frozen - mu_r) / sd_r)[:, None], w_r, b_r)
    p_cv_ho = E33.predict_l2_logreg(((cv_ho_frozen - mu_r) / sd_r)[:, None], w_r, b_r)
    frozen_pcv_thr = E35.eval_metrics(y_train, p_cv_tr)["thr"]

    # Zero-shot tfidf_feat trained on EXP-035 labeled.jsonl
    tg_live = load_target(ROOT / "targets/de_jobs.json")
    # Use frozen target for Step 1 tfidf_feat features so Step 1 has zero leakage from Step 2 edits
    import subprocess, tempfile
    old_tg_txt = subprocess.check_output(
        ["git", "show", f"{FROZEN_EXP036_COMMIT}:targets/de_jobs.json"], cwd=ROOT, text=True
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "de_jobs_frozen.json"
        p.write_text(old_tg_txt, encoding="utf-8")
        tg_frozen = load_target(p)
        x_tr, x_ho = E38._build_train_test_tfidf_feat(lab_rows, hold_rows, tg_frozen)
    mu_x = x_tr.mean(axis=0, keepdims=True)
    sd_x = x_tr.std(axis=0, keepdims=True)
    sd_x = np.where(sd_x < 1e-6, 1.0, sd_x)
    w_l, b_l = E33.fit_l2_logreg((x_tr - mu_x) / sd_x, y_train, l2=5.0)
    p_lex_tr = E33.predict_l2_logreg((x_tr - mu_x) / sd_x, w_l, b_l)
    p_lex_ho = E33.predict_l2_logreg((x_ho - mu_x) / sd_x, w_l, b_l)
    frozen_lex_thr = E35.eval_metrics(y_train, p_lex_tr)["thr"]

    frozen_dis = _disagreements(hold_rows, cv_ho_frozen, y_blind, frozen_cv_thr)
    step1 = {
        "status": "clean_uncontaminated",
        "frozen_rules_commit": FROZEN_EXP036_COMMIT,
        "references": {
            "exp036_cv_f1": 0.9765,
            "exp038_old_esci_f1": 0.8729,
            "exp038_old_esci_pr_auc": 0.9115,
            "exp038_old_esci_roc_auc": 0.8754,
        },
        "cv_score_exp036_raw": {
            "frozen_train_thr": frozen_cv_thr,
            "vs_blind_exp039": _eval_binary(y_blind, cv_ho_frozen, frozen_cv_thr),
            "vs_old_esci": _eval_binary(y_esci, cv_ho_frozen, frozen_cv_thr),
        },
        "cv_score_exp036_calibrated": {
            "frozen_train_thr": frozen_pcv_thr,
            "vs_blind_exp039": _eval_binary(y_blind, p_cv_ho, frozen_pcv_thr),
        },
        "tfidf_feat_zero_shot": {
            "frozen_train_thr": frozen_lex_thr,
            "vs_blind_exp039": _eval_binary(y_blind, p_lex_ho, frozen_lex_thr),
        },
        "disagreements_frozen_vs_blind": {
            "count": len(frozen_dis),
            "fp_count": sum(1 for d in frozen_dis if d["kind"] == "FP"),
            "fn_count": sum(1 for d in frozen_dis if d["kind"] == "FN"),
            "rows": frozen_dis,
        },
    }

    result = {
        "experiment": "EXP-039",
        "blind_relabel_summary": relabel_summary,
        "step1_frozen_exp036_on_blind_holdout": step1,
    }
    if step1_only:
        return result

    # --- STEP 2: Post-hoc rule fixes (CV on EXP-035 + CONTAMINATED holdout) ---
    b = HQ.load_case_bundle("de_jobs", folds=5, repeats=3, seed=42)
    rows_cv, x_raw, feat_names = b["rows"], b["x_raw"], b["feat_names"]
    dense_map, folds_new = b["dense_map"], b["folds_per_repeat"]
    y_cv = np.array([int(r["label"]) for r in rows_cv], dtype=int)
    tg_cv = E33.resolve_bundle_target(b, "de_jobs")
    rule_raw, rule_name, _, _ = E33.build_rule_member("de_jobs", rows_cv, tg_cv)
    meta_X_base = E33.build_meta_features_base(rows_cv, "de_jobs", dense_map)
    non_dense_cols = [i for i, fn in enumerate(feat_names) if not fn.startswith("dense_")]
    all_cols = list(range(x_raw.shape[1]))

    cv_posthoc = E35._eval_with_meta(
        x_raw, non_dense_cols, all_cols, rule_raw, meta_X_base, y_cv, folds_new, rule_name, seed=42
    )

    prof_live = json.loads((ROOT / "targets/de_jobs.json").read_text(encoding="utf-8"))
    stack_live = CVD.stack_terms(prof_live.get("skills", {}))
    cv_tr_new = np.array([CVD.parts(r.get("title", ""), r.get("snippet", ""), tg_live, stack_live)["cv_score"] for r in lab_rows], dtype=np.float64)
    cv_ho_new = np.array([CVD.parts(r.get("title", ""), r.get("snippet", ""), tg_live, stack_live)["cv_score"] for r in hold_rows], dtype=np.float64)
    new_cv_thr = E35.eval_metrics(y_train, cv_tr_new)["thr"]
    new_dis = _disagreements(hold_rows, cv_ho_new, y_blind, new_cv_thr)

    exp036_res = json.loads((ROOT / "reports/exp036/results.json").read_text(encoding="utf-8"))
    exp036_cv = exp036_res["cv_new_rules_on_clean_exp035_labels"]
    cv_deltas = {
        k: {
            "delta_f1": round(cv_posthoc[k]["best_f1"] - exp036_cv[k]["best_f1"], 4),
            "delta_pr_auc": round(cv_posthoc[k]["pr_auc"] - exp036_cv[k]["pr_auc"], 4),
            "delta_roc_auc": round(cv_posthoc[k]["roc_auc"] - exp036_cv[k]["roc_auc"], 4),
        }
        for k in cv_posthoc
        if k in exp036_cv
    }

    result["step2_posthoc_rule_fixes"] = {
        "holdout_contaminated": True,
        "contamination_warning": (
            "Post-hoc rule fixes were motivated by EXP-038 / Step 1 error analysis on datasets/de_jobs/holdout.jsonl. "
            "Therefore holdout.jsonl is CONTAMINATED for Step 2 metrics; a fresh unseen evaluation set is required "
            "for an unbiased generalization estimate."
        ),
        "cv_protocol": "5-fold x 3-repeat grouped CV, seed=42 on datasets/de_jobs/labeled.jsonl (EXP-035)",
        "cv_on_exp035_labeled": cv_posthoc,
        "cv_deltas_vs_exp036": cv_deltas,
        "raw_cv_score_on_exp035_labeled": E35.eval_metrics(y_train, cv_tr_new),
        "holdout_contaminated_eval": {
            "frozen_train_thr": new_cv_thr,
            "vs_blind_exp039": _eval_binary(y_blind, cv_ho_new, new_cv_thr),
            "disagreements": {
                "count": len(new_dis),
                "fp_count": sum(1 for d in new_dis if d["kind"] == "FP"),
                "fn_count": sum(1 for d in new_dis if d["kind"] == "FN"),
                "rows": new_dis,
            },
        },
    }
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/exp039/results.json"))
    ap.add_argument("--step1-only", action="store_true")
    args = ap.parse_args()
    res = run(step1_only=args.step1_only)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
