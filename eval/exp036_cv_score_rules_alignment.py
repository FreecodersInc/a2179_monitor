#!/usr/bin/env python3
"""EXP-036: Align de_jobs cv_score & profile rules to frozen docs/labeling_rules_2026-12-21.md.

Reproducible 5-fold x 3-repeat grouped CV (seed=42, identical protocol to EXP-035) on clean
EXP-035 labels (datasets/de_jobs/labeled.jsonl), comparing:
- Old rules on old noisy labels (pre-EXP-035, 84bb4ca) from reports/exp035/results.json
- Old rules on clean EXP-035 labels from reports/exp035/results.json
- New aligned rules (targets/de_jobs.json + eval/cv_distance.py) on clean EXP-035 labels
  with per-role_category breakdown and downstream model impact (tfidf_feat, all_feat_logreg,
  stack_logreg, stack_convex, moe_gating).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import cv_distance as CVD  # noqa: E402
import exp033_stacking_gating as E33  # noqa: E402
import exp035_full_blind_relabel as E35  # noqa: E402
import hypothesis_queue as HQ  # noqa: E402


def run() -> dict:
    audit_path = ROOT / "datasets/de_jobs/exp035_blind_relabel.jsonl"
    audit = [json.loads(l) for l in audit_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    audit.sort(key=lambda r: r["row_index"])

    exp035_baseline = json.loads((ROOT / "reports/exp035/results.json").read_text(encoding="utf-8"))

    b = HQ.load_case_bundle("de_jobs", folds=5, repeats=3, seed=42)
    rows, x_raw, feat_names = b["rows"], b["x_raw"], b["feat_names"]
    dense_map, folds_new = b["dense_map"], b["folds_per_repeat"]
    y_new = np.array([int(r["label"]) for r in rows], dtype=int)
    assert len(rows) == len(audit) == 462
    assert int(y_new.sum()) == 218

    tg = E33.resolve_bundle_target(b, "de_jobs")
    stack = CVD.stack_terms(json.loads((ROOT / "targets/de_jobs.json").read_text(encoding="utf-8")).get("skills", {}))
    rule_raw, rule_name, _, _ = E33.build_rule_member("de_jobs", rows, tg)
    meta_X_base = E33.build_meta_features_base(rows, "de_jobs", dense_map)

    non_dense_cols = [i for i, fn in enumerate(feat_names) if not fn.startswith("dense_")]
    all_cols = list(range(x_raw.shape[1]))

    cv_new_aligned = E35._eval_with_meta(
        x_raw, non_dense_cols, all_cols, rule_raw, meta_X_base, y_new, folds_new, rule_name, seed=42
    )

    # Raw cv_score metrics + per-role_category breakdown at optimal threshold
    raw_scores = rule_raw[:, 0]
    raw_metrics = E35.eval_metrics(y_new, raw_scores)
    thr = raw_metrics["thr"]

    by_cat_acc: dict[str, dict] = defaultdict(
        lambda: {"n": 0, "positives": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "scores": []}
    )
    fps, fns = [], []
    for i, (r, a) in enumerate(zip(rows, audit)):
        yi = int(r["label"])
        sc = float(raw_scores[i])
        pred = 1 if sc >= thr else 0
        cat = a["role_category"]
        st = by_cat_acc[cat]
        st["n"] += 1
        st["positives"] += yi
        st["scores"].append(sc)
        if yi == 1 and pred == 1:
            st["tp"] += 1
        elif yi == 0 and pred == 1:
            st["fp"] += 1
            fps.append({"row_index": i, "cv_score": round(sc, 4), "role_category": cat, "title": r.get("title", "")})
        elif yi == 1 and pred == 0:
            st["fn"] += 1
            fns.append({"row_index": i, "cv_score": round(sc, 4), "role_category": cat, "title": r.get("title", "")})
        else:
            st["tn"] += 1

    by_role_category = {}
    for cat, st in sorted(by_cat_acc.items(), key=lambda kv: (-(kv[1]["fp"] + kv[1]["fn"]), -kv[1]["n"])):
        by_role_category[cat] = {
            "n": st["n"],
            "positives": st["positives"],
            "tp": st["tp"],
            "fp": st["fp"],
            "fn": st["fn"],
            "tn": st["tn"],
            "mean_cv_score": round(float(np.mean(st["scores"])), 4),
        }

    old_on_noisy = exp035_baseline["cv_old_labels_84bb4ca"]
    old_on_clean = exp035_baseline["cv_new_labels_exp035"]

    deltas_vs_old_on_clean = {}
    for k in cv_new_aligned:
        if k in old_on_clean:
            deltas_vs_old_on_clean[k] = {
                "delta_f1": round(cv_new_aligned[k]["best_f1"] - old_on_clean[k]["best_f1"], 4),
                "delta_pr_auc": round(cv_new_aligned[k]["pr_auc"] - old_on_clean[k]["pr_auc"], 4),
                "delta_roc_auc": round(cv_new_aligned[k]["roc_auc"] - old_on_clean[k]["roc_auc"], 4),
            }

    return {
        "experiment": "EXP-036",
        "dataset": "datasets/de_jobs/labeled.jsonl",
        "label_version": "EXP-035",
        "protocol": "5-fold x 3-repeat grouped CV, seed=42 (identical to EXP-035)",
        "total_rows": len(rows),
        "positives": int(y_new.sum()),
        "raw_cv_score_new_rules": raw_metrics,
        "cv_old_rules_on_noisy_labels_84bb4ca": old_on_noisy,
        "cv_old_rules_on_clean_exp035_labels": old_on_clean,
        "cv_new_rules_on_clean_exp035_labels": cv_new_aligned,
        "deltas_new_vs_old_rules_on_clean_exp035": deltas_vs_old_on_clean,
        "by_role_category": by_role_category,
        "remaining_fp_count": len(fps),
        "remaining_fn_count": len(fns),
        "remaining_fp": fps,
        "remaining_fn": fns,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/exp036/results.json"))
    args = ap.parse_args()
    res = run()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out_path),
        "cv_score_new": res["cv_new_rules_on_clean_exp035_labels"]["cv_score"],
        "deltas": res["deltas_new_vs_old_rules_on_clean_exp035"],
        "fp": res["remaining_fp_count"],
        "fn": res["remaining_fn_count"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
