"""EXP-041: exact two-sided McNemar for setfit_multilingual vs moe_gating / all_feat_logreg.

Inputs: reports/exp041/zoo_per_row.json (local zoo, 160 rows of split_v2_unseen_test.jsonl)
and the Air SetFit per-row dump (run 51028475181, commit 1875a37).
Output: reports/exp041/setfit_mcnemar.json. Holm correction over the 2 comparisons.
"""
import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZOO = ROOT / "reports/exp041/zoo_per_row.json"
AIR = ROOT / "results/2026-12-22_1875a37/reports/runner_exp/exp041-setfit-per-row-2026-12-22/exp041/air_setfit_results.json"
OUT = ROOT / "reports/exp041/setfit_mcnemar.json"
OTHERS = ["moe_gating", "all_feat_logreg"]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(pvals):
    order = sorted(pvals, key=pvals.get)
    m, prev, out = len(order), 0.0, {}
    for i, key in enumerate(order):
        prev = min(1.0, max(prev, (m - i) * pvals[key]))
        out[key] = prev
    return out


def main():
    zoo = json.loads(ZOO.read_text())
    air = json.loads(AIR.read_text())
    y = zoo["y"]
    sf = air["dense_and_setfit"]["models"]["setfit_multilingual"]
    s_pred = sf["unseen_test_per_row"]["pred"]
    assert len(s_pred) == len(y) == 160
    agg = sf["unseen_test"]
    tp = sum(1 for p, t in zip(s_pred, y) if p and t)
    fp = sum(1 for p, t in zip(s_pred, y) if p and not t)
    assert (tp, fp) == (agg["tp"], agg["fp"]), "per-row dump disagrees with Air aggregates"
    s_ok = [int(p == t) for p, t in zip(s_pred, y)]
    rows, raw = {}, {}
    for o in OTHERS:
        o_ok = [int(p == t) for p, t in zip(zoo["models"][o]["pred"], y)]
        b = sum(1 for a, c in zip(s_ok, o_ok) if a and not c)
        c = sum(1 for a, cc in zip(s_ok, o_ok) if cc and not a)
        raw[o] = mcnemar_exact(b, c)
        rows[o] = {"b_setfit_only_correct": b, "c_other_only_correct": c, "p": raw[o],
                   "errors_setfit": 160 - sum(s_ok), "errors_other": 160 - sum(o_ok)}
    adj = holm(raw)
    for o in OTHERS:
        rows[o]["p_holm"] = adj[o]
    out = {"experiment": "EXP-041-setfit-mcnemar", "test_path": zoo["test_path"], "n": 160,
           "air_run": "51028475181", "air_commit": "1875a37", "results_commit": "70adcda",
           "setfit_frozen_thr": sf["unseen_test_per_row"].get("frozen_thr", agg["frozen_thr"]),
           "test": "exact two-sided binomial McNemar, Holm over 2 comparisons",
           "setfit_vs": rows}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
