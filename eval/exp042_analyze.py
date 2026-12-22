#!/usr/bin/env python3
"""EXP-042: Consolidate Air CI run 51073853854 (d79146c, results 691e25e) on split_v3_train (4172 rows)
against frozen split_v2_unseen_test (160 rows), comparing all leaders at threshold 0.05 and at native
frozen thresholds, with exact two-sided McNemar + Holm and delta vs EXP-041 (split_v2_train=579).

Output: reports/exp042/results.json
"""
from __future__ import annotations

import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AIR_DIR = ROOT / "results/2026-12-22_d79146c/reports/runner_exp/exp042-split-v3-leaders-thr005-2026-12-22/exp042"
EXP41_THR05 = ROOT / "reports/exp041/thr005_comparison.json"
EXP41_AIR = ROOT / "reports/exp041/air_results.json"
EXP41_MISS = ROOT / "reports/exp041/air_missing_arms_results.json"
OUT = ROOT / "reports/exp042/results.json"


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
    zd = json.loads((AIR_DIR / "v3_zoo_dense_results.json").read_text(encoding="utf-8"))
    sf = json.loads((AIR_DIR / "v3_setfit_results.json").read_text(encoding="utf-8"))
    tr = json.loads((AIR_DIR / "v3_transformer_results.json").read_text(encoding="utf-8"))

    e41_thr05 = json.loads(EXP41_THR05.read_text(encoding="utf-8"))
    e41_air = json.loads(EXP41_AIR.read_text(encoding="utf-8"))
    e41_miss = json.loads(EXP41_MISS.read_text(encoding="utf-8"))

    y = [int(v) for v in zoo_pr["y"]]
    assert len(y) == 160 and sum(y) == 56

    # Build EXP-041 reference F1 map (native and 0.05)
    e41_nat: dict[str, float] = {}
    e41_05: dict[str, float] = {}
    for m, md in e41_thr05["models"].items():
        e41_nat[m] = float(md["at_frozen_thr"]["f1"])
        e41_05[m] = float(md["at_0_05"]["f1"])
    e41_nat["e5_small_logreg"] = float(e41_air["dense_and_setfit"]["models"]["dense_multilingual_logreg"]["unseen_test"]["f1"])
    e41_nat["gbert_base_s42"] = float(e41_air["transformer_finetune"]["per_seed"][0]["f1"])
    e41_nat["lightgbm_feat"] = float(e41_miss["lightgbm"]["boosting"]["models"]["lightgbm_feat"]["unseen_test"]["f1"])
    e41_nat["catboost_feat"] = float(e41_miss["catboost"]["boosting"]["models"]["catboost_feat"]["unseen_test"]["f1"])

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

    ps = tr["transformer_finetune"]["per_seed"][0]
    models_pr["gbert_base_s42"] = {
        "prob": [float(v) for v in ps["unseen_test_per_row"]["prob"]],
        "frozen_thr": 0.5,
        "pr_auc": ps["pr_auc"],
        "roc_auc": ps["roc_auc"],
        "f1_ci95": ps["bootstrap_95ci"]["f1_ci95"],
    }

    # Aggregate-only models (no per-row probs dumped for boosting in exp041_air_suite.py)
    agg_only = {}
    for bm_name in ("lightgbm_feat", "catboost_feat"):
        u = zd["boosting"]["models"][bm_name]["unseen_test"]
        agg_only[bm_name] = {
            "frozen_thr": float(u["frozen_thr"]),
            "tp": int(u["tp"]),
            "fp": int(u["fp"]),
            "fn": int(u["fn"]),
            "tn": int(u["tn"]),
            "precision": float(u["precision"]),
            "recall": float(u["recall"]),
            "f1": float(u["f1"]),
            "accuracy": round((int(u["tp"]) + int(u["tn"])) / 160.0, 4),
            "errors": int(u["fp"]) + int(u["fn"]),
            "pr_auc": float(u["pr_auc"]),
            "roc_auc": float(u["roc_auc"]),
            "f1_ci95": u["bootstrap_95ci"]["f1_ci95"],
            "exp041_f1": e41_nat[bm_name],
            "delta_vs_exp041": round(float(u["f1"]) - e41_nat[bm_name], 4),
        }

    # Native threshold table + McNemar vs leader
    nat_table = {}
    for k, v in models_pr.items():
        ev = eval_at(v["prob"], y, v["frozen_thr"])
        ev["pr_auc"] = v["pr_auc"]
        ev["roc_auc"] = v["roc_auc"]
        ev["f1_ci95"] = v["f1_ci95"]
        ev["exp041_f1"] = e41_nat.get(k)
        ev["delta_vs_exp041"] = round(ev["f1"] - e41_nat[k], 4) if k in e41_nat else None
        nat_table[k] = ev

    nat_order = sorted(nat_table, key=lambda k: (-nat_table[k]["f1"], nat_table[k]["errors"]))
    leader_nat = nat_order[0]
    lead_nat_ok = [int((p >= models_pr[leader_nat]["frozen_thr"]) == bool(t)) for p, t in zip(models_pr[leader_nat]["prob"], y)]
    mc_nat_raw, mc_nat = {}, {}
    for k in nat_order[1:]:
        ok = [int((p >= models_pr[k]["frozen_thr"]) == bool(t)) for p, t in zip(models_pr[k]["prob"], y)]
        b = sum(1 for a, c in zip(lead_nat_ok, ok) if a and not c)
        c = sum(1 for a, cc in zip(lead_nat_ok, ok) if cc and not a)
        pv = mcnemar_exact(b, c)
        mc_nat_raw[k] = pv
        mc_nat[k] = {"b_leader_only_correct": b, "c_other_only_correct": c, "p_exact": round(pv, 6)}
    for k, hp in holm(mc_nat_raw).items():
        mc_nat[k]["p_holm"] = hp

    # Threshold 0.05 table + McNemar vs leader
    t05_table = {}
    for k, v in models_pr.items():
        ev = eval_at(v["prob"], y, 0.05)
        ev["exp041_f1_at_0_05"] = e41_05.get(k)
        ev["delta_vs_exp041_at_0_05"] = round(ev["f1"] - e41_05[k], 4) if k in e41_05 else None
        t05_table[k] = ev

    t05_order = sorted(t05_table, key=lambda k: (-t05_table[k]["f1"], t05_table[k]["errors"]))
    leader_05 = t05_order[0]
    lead_05_ok = [int((p >= 0.05) == bool(t)) for p, t in zip(models_pr[leader_05]["prob"], y)]
    mc_05_raw, mc_05 = {}, {}
    for k in t05_order[1:]:
        ok = [int((p >= 0.05) == bool(t)) for p, t in zip(models_pr[k]["prob"], y)]
        b = sum(1 for a, c in zip(lead_05_ok, ok) if a and not c)
        c = sum(1 for a, cc in zip(lead_05_ok, ok) if cc and not a)
        pv = mcnemar_exact(b, c)
        mc_05_raw[k] = pv
        mc_05[k] = {"b_leader_only_correct": b, "c_other_only_correct": c, "p_exact": round(pv, 6)}
    for k, hp in holm(mc_05_raw).items():
        mc_05[k]["p_holm"] = hp

    report = {
        "experiment": "EXP-042",
        "date": "2026-12-22",
        "air_run": "51073853854",
        "air_commit": "d79146c",
        "results_commit": "691e25e",
        "train_path": "datasets/de_jobs/split_v3_train.jsonl",
        "train_rows": 4172,
        "test_path": "datasets/de_jobs/split_v2_unseen_test.jsonl",
        "test_rows": 160,
        "leader_native": leader_nat,
        "leader_at_0_05": leader_05,
        "ranking_native": nat_order,
        "ranking_at_0_05": t05_order,
        "native_frozen_thr": nat_table,
        "at_0_05": t05_table,
        "boosting_native_only": agg_only,
        "mcnemar_native_vs_leader": mc_nat,
        "mcnemar_at_0_05_vs_leader": mc_05,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} | leader_native={leader_nat} ({nat_table[leader_nat]['f1']}) | leader_005={leader_05} ({t05_table[leader_05]['f1']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
