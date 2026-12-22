#!/usr/bin/env python3
"""EXP-043: Consolidate Air CI run 51154616557 (8e27df9, results bdb7dbb) on split_v4_train (3819 rows)
against frozen 500-row split_v4_unseen_test.jsonl (156 pos / 344 neg), with exact two-sided McNemar + Holm.

Output: reports/exp043/results.json
"""
from __future__ import annotations

import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AIR_DIR = ROOT / "results/2026-12-22_8e27df9/reports/runner_exp/exp043-v4-500test-setfit-export-2026-12-22/exp043"
OUT = ROOT / "reports/exp043/results.json"


def eval_at(probs: list[float], y: list[int], thr: float) -> dict:
    tp = fp = fn = tn = 0
    for p, t in zip(probs, y):
        pred = 1 if p >= thr else 0
        if pred and t:
            tp += 1
        elif pred and not t:
            fp += 1
        elif not pred and t:
            fn += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / len(y)
    return {
        "thr": round(float(thr), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "errors": fp + fn,
    }


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=pvals.get)
    m, prev, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        prev = min(1.0, max(prev, (m - i) * pvals[k]))
        out[k] = round(prev, 6)
    return out


def main() -> int:
    zoo_pr = json.loads((AIR_DIR / "zoo_per_row.json").read_text(encoding="utf-8"))
    zd = json.loads((AIR_DIR / "v4_zoo_dense_results.json").read_text(encoding="utf-8"))
    sf = json.loads((AIR_DIR / "v4_setfit_results.json").read_text(encoding="utf-8"))

    y = [int(v) for v in zoo_pr["y"]]
    assert len(y) == 500 and sum(y) == 156

    models_pr: dict[str, dict] = {}
    for m, md in zoo_pr["models"].items():
        agg = zd["model_zoo_9"]["unseen_test_eval"][m]
        models_pr[m] = {
            "prob": [float(v) for v in md["prob"]],
            "frozen_thr": float(md["frozen_thr"]),
            "pr_auc": agg["pr_auc"],
            "roc_auc": agg["roc_auc"],
            "f1_ci95": agg["bootstrap_95ci"]["f1_ci95"],
        }

    dm = zd["dense_and_setfit"]["models"]["dense_multilingual_logreg"]
    models_pr["e5_small_logreg"] = {
        "prob": [float(v) for v in dm["unseen_test_per_row"]["prob"]],
        "frozen_thr": float(dm["unseen_test"]["frozen_thr"]),
        "pr_auc": dm["unseen_test"]["pr_auc"],
        "roc_auc": dm["unseen_test"]["roc_auc"],
        "f1_ci95": dm["unseen_test"]["bootstrap_95ci"]["f1_ci95"],
    }

    sfm = sf["dense_and_setfit"]["models"]["setfit_multilingual"]
    models_pr["setfit_multilingual"] = {
        "prob": [float(v) for v in sfm["unseen_test_per_row"]["prob"]],
        "frozen_thr": float(sfm["unseen_test"]["frozen_thr"]),
        "pr_auc": sfm["unseen_test"]["pr_auc"],
        "roc_auc": sfm["unseen_test"]["roc_auc"],
        "f1_ci95": sfm["unseen_test"]["bootstrap_95ci"]["f1_ci95"],
    }

    table = {}
    for k, v in models_pr.items():
        ev = eval_at(v["prob"], y, v["frozen_thr"])
        ev["pr_auc"] = v["pr_auc"]
        ev["roc_auc"] = v["roc_auc"]
        ev["f1_ci95"] = v["f1_ci95"]
        table[k] = ev

    order = sorted(table, key=lambda k: (-table[k]["f1"], table[k]["errors"]))
    leader = order[0]
    lead_ok = [int((p >= models_pr[leader]["frozen_thr"]) == bool(t)) for p, t in zip(models_pr[leader]["prob"], y)]
    mc_raw, mc = {}, {}
    for k in order[1:]:
        ok = [int((p >= models_pr[k]["frozen_thr"]) == bool(t)) for p, t in zip(models_pr[k]["prob"], y)]
        b = sum(1 for a, c in zip(lead_ok, ok) if a and not c)
        c = sum(1 for a, cc in zip(lead_ok, ok) if cc and not a)
        pv = mcnemar_exact(b, c)
        mc_raw[k] = pv
        mc[k] = {"b_leader_only_correct": b, "c_other_only_correct": c, "p_exact": round(pv, 6)}
    for k, hp in holm(mc_raw).items():
        mc[k]["p_holm"] = hp

    report = {
        "experiment": "EXP-043",
        "date": "2026-12-22",
        "air_run": "51154616557",
        "air_commit": "8e27df9",
        "results_commit": "bdb7dbb",
        "train_path": "datasets/de_jobs/split_v4_train.jsonl",
        "train_rows": 3819,
        "test_path": "datasets/de_jobs/split_v4_unseen_test.jsonl",
        "test_rows": 500,
        "test_positives": 156,
        "saved_setfit_dir": sfm.get("saved_model_dir"),
        "saved_setfit_thr": float(sfm["unseen_test"]["frozen_thr"]),
        "leader": leader,
        "ranking": order,
        "models": table,
        "mcnemar_vs_leader": mc,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} | leader={leader} F1={table[leader]['f1']} | saved_dir={report['saved_setfit_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
