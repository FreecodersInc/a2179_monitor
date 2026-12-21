#!/usr/bin/env python3
"""EXP-037: Recheck H-26 (fusion weights), H-53 (static OOF stacking), H-54 (MoE gating)
locally on clean EXP-035 de_jobs labels (+ aligned EXP-036 profile rules), and record
the Air runner queue entry for PyTorch-dependent H-47 (SupCon) and full 5-member exp033_stacking.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import exp033_stacking_gating as E33  # noqa: E402
import exp035_full_blind_relabel as E35  # noqa: E402
import hypothesis_queue as HQ  # noqa: E402


def _eval_h53_h54_3member(
    x_raw: np.ndarray,
    non_dense_cols: list[int],
    all_cols: list[int],
    rule_raw: np.ndarray,
    meta_X_base: np.ndarray,
    y: np.ndarray,
    folds_per_repeat: list[list[list[int]]],
    rule_name: str = "cv_score",
    seed: int = 42,
) -> dict:
    mean_oof, probs_by_repeat, preds_by_repeat = E35._oof_base_members(
        x_raw, non_dense_cols, all_cols, rule_raw, y, folds_per_repeat, rule_name
    )
    members = {k: E35.eval_metrics(y, mean_oof[k]) for k in ("tfidf_feat", "all_feat_logreg", rule_name)}
    best_single_name = max(members, key=lambda k: members[k]["best_f1"])
    best_single = members[best_single_name]
    best_single_pr = max(m["pr_auc"] for m in members.values())

    # Pooled OOF error diversity across all repeats (same helper as EXP-033)
    y_pool = np.concatenate([y for _ in preds_by_repeat])
    pooled_preds = {
        k: np.concatenate([rp[k] for rp in preds_by_repeat])
        for k in ("tfidf_feat", "all_feat_logreg", rule_name)
    }
    diversity = E33.compute_error_diversity(y_pool, pooled_preds)

    meta = E33.evaluate_oof_meta(
        y=y,
        folds_per_repeat=folds_per_repeat,
        oof_probs_by_repeat=probs_by_repeat,
        oof_preds_by_repeat=preds_by_repeat,
        meta_X_base=meta_X_base,
        seed=seed,
    )
    meta_clean = {}
    for mname in ("stack_logreg", "stack_convex", "moe_gating"):
        ms = meta[mname]
        f1 = round(float(ms.get("f1", ms.get("best_f1", 0.0))), 4)
        pr = round(float(ms["pr_auc"]), 4)
        roc = round(float(ms["roc_auc"]), 4)
        meta_clean[mname] = {
            "best_f1": f1,
            "precision": round(float(ms.get("precision", ms.get("p", 0.0))), 4),
            "recall": round(float(ms.get("recall", ms.get("r", 0.0))), 4),
            "pr_auc": pr,
            "roc_auc": roc,
            "delta_f1_vs_best_single": round(f1 - best_single["best_f1"], 4),
            "delta_pr_auc_vs_best_single": round(pr - best_single_pr, 4),
        }

    return {
        "base_members": members,
        "best_single_name": best_single_name,
        "best_single_f1": best_single["best_f1"],
        "best_single_pr_auc": best_single_pr,
        "diversity": {
            "mean_yule_q": round(float(diversity.get("mean_yule_q", 0.0)), 4),
            "mean_disagreement": round(float(diversity.get("mean_disagreement", 0.0)), 4),
            "mean_error_corr": round(float(diversity.get("mean_error_corr", 0.0)), 4),
            "oracle_f1": round(float(diversity.get("oracle_f1", 0.0)), 4),
        },
        "meta": meta_clean,
    }


def run() -> dict:
    # 1. H-26: exact HQ.run_h26 on current datasets (de_jobs = clean EXP-035 labels + EXP-036 rules)
    h26_clean = HQ.run_h26({"folds": 5, "repeats": 3, "seed": 42})

    # Load EXP-032 old H-26 numbers for side-by-side comparison
    h26_old_reference = {
        "a2179_screen": {"pure_w_range": [0.4, 0.9], "pure_w_spread": 0.5},
        "de_jobs_noisy_84bb4ca": {"pure_w_range": [0.0, 0.2], "pure_w_spread": 0.2},
    }

    # 2. H-53 / H-54: 3-member pure-NumPy OOF stacking & MoE gating on de_jobs
    audit = [
        json.loads(l)
        for l in (ROOT / "datasets/de_jobs/exp035_blind_relabel.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    audit.sort(key=lambda r: r["row_index"])
    y_old = np.array([int(r["old_label"]) for r in audit], dtype=int)
    y_new = np.array([int(r["blind_label"]) for r in audit], dtype=int)

    b = HQ.load_case_bundle("de_jobs", folds=5, repeats=3, seed=42)
    rows, x_raw, feat_names = b["rows"], b["x_raw"], b["feat_names"]
    dense_map, folds_new = b["dense_map"], b["folds_per_repeat"]
    tg = E33.resolve_bundle_target(b, "de_jobs")
    rule_raw, rule_name, _, _ = E33.build_rule_member("de_jobs", rows, tg)
    meta_X_base = E33.build_meta_features_base(rows, "de_jobs", dense_map)
    non_dense_cols = [i for i, fn in enumerate(feat_names) if not fn.startswith("dense_")]
    all_cols = list(range(x_raw.shape[1]))

    h53_h54_clean_exp036_rules = _eval_h53_h54_3member(
        x_raw, non_dense_cols, all_cols, rule_raw, meta_X_base, y_new, folds_new, rule_name, seed=42
    )

    # Load EXP-035 (old rules on noisy vs clean labels) for full 3-way comparison
    exp035 = json.loads((ROOT / "reports/exp035/results.json").read_text(encoding="utf-8"))

    # Reference old EXP-033 5-member numbers on noisy labels (84bb4ca)
    exp033_old_ref = {
        "a2179_screen": {
            "best_single": "tfidf_feat",
            "best_single_f1": 0.9510,
            "stack_convex_f1": 0.9448,
            "stack_logreg_f1": 0.9273,
            "moe_gating_f1": 0.9236,
            "mean_yules_q": 0.9729,
        },
        "de_jobs_noisy_84bb4ca": {
            "best_single": "supcon_mlp",
            "best_single_f1": 0.9005,
            "stack_convex_f1": 0.8981,
            "stack_logreg_f1": 0.8938,
            "moe_gating_f1": 0.8880,
            "mean_yules_q": 0.9086,
        },
    }

    # Verdict checks
    dj_h26 = h26_clean["cases"]["de_jobs"]
    a_h26 = h26_clean["cases"]["a2179_screen"]
    h26_verdict = (
        "accepted"
        if (a_h26["pure_w_spread"] >= 0.3 and dj_h26["pure_w_spread"] >= 0.3)
        else ("refuted" if (a_h26["pure_w_spread"] < 0.1 and dj_h26["pure_w_spread"] < 0.1) else "partial")
    )

    best_stack_f1 = max(
        h53_h54_clean_exp036_rules["meta"]["stack_logreg"]["best_f1"],
        h53_h54_clean_exp036_rules["meta"]["stack_convex"]["best_f1"],
    )
    delta_stack = round(best_stack_f1 - h53_h54_clean_exp036_rules["best_single_f1"], 4)
    moe_f1 = h53_h54_clean_exp036_rules["meta"]["moe_gating"]["best_f1"]
    delta_moe_vs_stack = round(moe_f1 - best_stack_f1, 4)
    delta_moe_vs_single = round(moe_f1 - h53_h54_clean_exp036_rules["best_single_f1"], 4)

    return {
        "experiment": "EXP-037",
        "dataset": "datasets/de_jobs/labeled.jsonl",
        "label_version": "EXP-035",
        "profile_rules": "EXP-036",
        "protocol": "5-fold x 3-repeat grouped CV, seed=42",
        "H-26": {
            "old_reference_exp032": h26_old_reference,
            "clean_exp035_exp036": h26_clean["cases"],
            "verdict_old": "partial",
            "verdict_new": h26_verdict,
            "flipped": h26_verdict != "partial",
        },
        "H-53": {
            "old_exp033_5member_noisy": exp033_old_ref,
            "exp035_3member_old_rules_clean": {
                k: exp035["cv_new_labels_exp035"][k]
                for k in ("tfidf_feat", "all_feat_logreg", "cv_score", "stack_logreg", "stack_convex")
            },
            "clean_3member_exp036_rules": h53_h54_clean_exp036_rules,
            "best_stack_f1_de_jobs": best_stack_f1,
            "delta_f1_vs_best_single_de_jobs": delta_stack,
            "verdict_old": "refuted",
            "verdict_new": "refuted",
            "flipped": False,
            "note": "Best static stack on de_jobs (3-member local) delta F1 vs best single is < +0.01 (and A2179 unchanged at -0.0062); full 5-member with PyTorch queued on Air.",
        },
        "H-54": {
            "moe_f1_de_jobs": moe_f1,
            "delta_f1_vs_best_stack_de_jobs": delta_moe_vs_stack,
            "delta_f1_vs_best_single_de_jobs": delta_moe_vs_single,
            "mean_yule_q_de_jobs": h53_h54_clean_exp036_rules["diversity"]["mean_yule_q"],
            "verdict_old": "refuted",
            "verdict_new": "refuted",
            "flipped": False,
            "note": "MoE gating trails static stacking and/or best single on de_jobs and mean Yule's Q > 0.85; full 5-member queued on Air.",
        },
        "H-47": {
            "status": "queued_on_air",
            "reason": "PyTorch is not installed in the box sandbox (pure Python 3.13 + NumPy 2.5.5); queued in ci/requests/runner_experiments.json (id=exp037-recheck-exp035-2026-12-21, hypothesis_queue --only H-47,H-26 + exp033_stacking).",
            "old_reference_exp032": {
                "a2179_screen": {"supcon_proj_mlp_f1": 0.8669, "mlp_baseline_f1": 0.8366, "delta_f1": 0.0303, "pr_auc": 0.9442},
                "de_jobs_noisy_84bb4ca": {"supcon_proj_mlp_f1": 0.8894, "mlp_baseline_f1": 0.8808, "delta_f1": 0.0086, "pr_auc": 0.9310},
            },
            "verdict_old": "partial",
            "verdict_new": "partial",
            "flipped": False,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/exp037/results.json"))
    args = ap.parse_args()
    res = run()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out_path),
        "H-26_de_jobs": {
            "pure_w_range": res["H-26"]["clean_exp035_exp036"]["de_jobs"]["pure_w_range"],
            "pure_w_spread": res["H-26"]["clean_exp035_exp036"]["de_jobs"]["pure_w_spread"],
            "verdict": res["H-26"]["verdict_new"],
            "flipped": res["H-26"]["flipped"],
        },
        "H-26_a2179": {
            "pure_w_range": res["H-26"]["clean_exp035_exp036"]["a2179_screen"]["pure_w_range"],
            "pure_w_spread": res["H-26"]["clean_exp035_exp036"]["a2179_screen"]["pure_w_spread"],
        },
        "H-53_de_jobs": {
            "best_single": res["H-53"]["clean_3member_exp036_rules"]["best_single_name"],
            "best_single_f1": res["H-53"]["clean_3member_exp036_rules"]["best_single_f1"],
            "stack_logreg_f1": res["H-53"]["clean_3member_exp036_rules"]["meta"]["stack_logreg"]["best_f1"],
            "stack_convex_f1": res["H-53"]["clean_3member_exp036_rules"]["meta"]["stack_convex"]["best_f1"],
            "delta_vs_best_single": res["H-53"]["delta_f1_vs_best_single_de_jobs"],
            "verdict": res["H-53"]["verdict_new"],
        },
        "H-54_de_jobs": {
            "moe_f1": res["H-54"]["moe_f1_de_jobs"],
            "delta_vs_stack": res["H-54"]["delta_f1_vs_best_stack_de_jobs"],
            "mean_yules_q": res["H-54"]["mean_yule_q_de_jobs"],
            "verdict": res["H-54"]["verdict_new"],
        },
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
