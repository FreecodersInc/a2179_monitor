#!/usr/bin/env python3
"""EXP-041: Exact side-by-side comparison of SetFit vs all 9 model_zoo_9 models at threshold 0.05
on the frozen 160-row split_v2_unseen_test.jsonl.

Inputs (existing green Air CI / zoo outputs, zero new model training):
  - reports/exp041/zoo_per_row.json (9 models, 160 rows)
  - results/2026-12-22_1875a37/reports/runner_exp/exp041-setfit-per-row-2026-12-22/exp041/air_setfit_results.json (Air run 51028475181)
Output:
  - reports/exp041/thr005_comparison.json
"""
from __future__ import annotations

import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZOO = ROOT / "reports/exp041/zoo_per_row.json"
AIR_SF = ROOT / "results/2026-12-22_1875a37/reports/runner_exp/exp041-setfit-per-row-2026-12-22/exp041/air_setfit_results.json"
OUT = ROOT / "reports/exp041/thr005_comparison.json"
THR = 0.05


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=pvals.get)
    m, prev, out = len(order), 0.0, {}
    for i, key in enumerate(order):
        prev = min(1.0, max(prev, (m - i) * pvals[key]))
        out[key] = round(prev, 6)
    return out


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
        "thr": thr,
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


def main() -> int:
    zoo = json.loads(ZOO.read_text(encoding="utf-8"))
    air_sf = json.loads(AIR_SF.read_text(encoding="utf-8"))
    y = [int(v) for v in zoo["y"]]

    sf = air_sf["dense_and_setfit"]["models"]["setfit_multilingual"]
    sf_prob = [float(v) for v in sf["unseen_test_per_row"]["prob"]]
    sf_frozen_thr = float(sf["unseen_test"]["frozen_thr"])
    assert len(sf_prob) == len(y) == 160

    models: dict[str, dict] = {
        "setfit_multilingual": {
            "source": "Air CI run 51028475181 (commit 1875a37, results 70adcda)",
            "frozen_thr": sf_frozen_thr,
            "at_frozen_thr": eval_at(sf_prob, y, sf_frozen_thr),
            "at_0_05": eval_at(sf_prob, y, THR),
        }
    }
    sf_ok_005 = [int((p >= THR) == bool(t)) for p, t in zip(sf_prob, y)]

    mc_raw: dict[str, float] = {}
    mc_rows: dict[str, dict] = {}
    for name, mdata in zoo["models"].items():
        probs = [float(v) for v in mdata["prob"]]
        f_thr = float(mdata["frozen_thr"])
        models[name] = {
            "source": "EXP-041 model_zoo_9 (bit-identical to Air CI run 50902950439)",
            "frozen_thr": f_thr,
            "at_frozen_thr": eval_at(probs, y, f_thr),
            "at_0_05": eval_at(probs, y, THR),
        }
        o_ok_005 = [int((p >= THR) == bool(t)) for p, t in zip(probs, y)]
        b = sum(1 for a, c in zip(sf_ok_005, o_ok_005) if a and not c)
        c = sum(1 for a, cc in zip(sf_ok_005, o_ok_005) if cc and not a)
        p_val = mcnemar_exact(b, c)
        mc_raw[name] = p_val
        mc_rows[name] = {
            "b_setfit_only_correct": b,
            "c_other_only_correct": c,
            "p_exact": round(p_val, 6),
            "delta_f1_setfit_minus_other": round(models["setfit_multilingual"]["at_0_05"]["f1"] - models[name]["at_0_05"]["f1"], 4),
        }

    adj = holm(mc_raw)
    for name in mc_rows:
        mc_rows[name]["p_holm_9"] = adj[name]

    ranking_005 = sorted(models.keys(), key=lambda k: -models[k]["at_0_05"]["f1"])
    out = {
        "experiment": "EXP-041-thr005-comparison",
        "date": "2026-12-22",
        "test_path": zoo["test_path"],
        "n": len(y),
        "positives": sum(y),
        "negatives": len(y) - sum(y),
        "threshold": THR,
        "ranking_at_0_05": ranking_005,
        "models": models,
        "mcnemar_setfit_vs_zoo_at_0_05": mc_rows,
        "note_missing_air_per_row": (
            "deepset/gbert-base (3 seeds) and dense_multilingual_logreg (e5-small) did not save "
            "per-row probabilities in Air run 50902950439; per-row dumps are now enabled for EXP-042 Air CI."
        ),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("RANKING @ 0.05:")
    for k in ranking_005:
        m = models[k]["at_0_05"]
        mc = mc_rows.get(k)
        mc_str = f" | McNemar vs SetFit: {mc['b_setfit_only_correct']}:{mc['c_other_only_correct']} p={mc['p_exact']} (Holm={mc['p_holm_9']})" if mc else ""
        print(f"  {k:20s} F1={m['f1']:.4f} P={m['precision']:.4f} R={m['recall']:.4f} Acc={m['accuracy']:.4f} TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}{mc_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
