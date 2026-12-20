"""Tests for eval/hypothesis_queue.py and its CI wiring."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ci"))
sys.path.insert(0, str(ROOT / "eval"))

import hypothesis_queue as HQ  # noqa: E402
import run_experiments as RE  # noqa: E402


class HypothesisQueueTests(unittest.TestCase):
    def test_fault_tolerance_in_process_continues_after_failure(self):
        order = []

        def ok_first(cfg):
            order.append("H-A")
            return {
                "id": "H-A",
                "title": "first ok",
                "cases": {
                    "a2179_screen": {"best_f1": 0.85, "pr_auc": 0.88, "delta_vs_mlp_baseline": 0.0134, "delta_vs_best_graph": -0.0071},
                },
            }

        def boom(cfg):
            order.append("H-B")
            raise RuntimeError("simulated OOM or convergence failure")

        def ok_last(cfg):
            order.append("H-C")
            return {"id": "H-C", "title": "third ok", "cases": {"de_jobs": {"best_f1": 0.89, "pr_auc": 0.95}}}

        reg = {"H-A": ok_first, "H-B": boom, "H-C": ok_last}
        cfg = {"folds": 3, "repeats": 1, "epochs": 5, "hidden": 16, "seed": 42, "device": "cpu"}
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d)
            summary = HQ.run_queue(["H-A", "H-B", "H-C", "H-MISSING"], out_dir, cfg, in_process=True, registry=reg)
            self.assertEqual(order, ["H-A", "H-B", "H-C"])
            self.assertEqual(summary["counts"], {"total": 4, "ok": 2, "failed": 1, "skipped": 1})
            by_id = {r["id"]: r for r in summary["results"]}
            self.assertEqual(by_id["H-A"]["status"], "ok")
            self.assertEqual(by_id["H-B"]["status"], "failed")
            self.assertIn("simulated OOM", by_id["H-B"]["error"])
            self.assertEqual(by_id["H-C"]["status"], "ok")
            self.assertEqual(by_id["H-MISSING"]["status"], "skipped")
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertTrue((out_dir / "summary.md").is_file())
            md = (out_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("H-B", md)
            self.assertIn("simulated OOM", md)

    def test_heavy_timeouts_order_and_total_budget(self):
        for hid in ("H-47", "H-48", "H-49", "H-50", "H-51", "H-52"):
            self.assertEqual(HQ.PER_HYP_TIMEOUT_S[hid], 2400)
        self.assertNotIn("H-26", HQ.PER_HYP_TIMEOUT_S)
        # cheap backlog runs before the heavy six
        self.assertEqual(HQ.DEFAULT_QUEUE[:6], ["H-26", "H-28", "H-36", "H-21", "H-29", "H-10"])

        reg = {
            "H-A": lambda cfg: {"id": "H-A", "title": "a", "cases": {}},
            "H-B": lambda cfg: {"id": "H-B", "title": "b", "cases": {}},
        }
        cfg = {"folds": 3, "repeats": 1, "epochs": 5, "hidden": 16, "seed": 42, "device": "cpu"}
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d)
            s = HQ.run_queue(["H-A", "H-B"], out_dir, cfg, per_hyp_timeout=600, in_process=True, registry=reg,
                             per_hyp_timeouts={"H-B": 2400})
            by_id = {r["id"]: r for r in s["results"]}
            self.assertEqual(by_id["H-A"]["timeout_s"], 600)
            self.assertEqual(by_id["H-B"]["timeout_s"], 2400)
            self.assertIn("total_elapsed_s", s)
            md = (out_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("Timeout (s)", md)
            self.assertIn("Queue wall time", md)

            # budget below the start threshold: nothing starts, everything is skipped with a reason
            s2 = HQ.run_queue(["H-A", "H-B"], out_dir, cfg, in_process=True, registry=reg, total_budget_s=30)
            self.assertEqual(s2["counts"]["skipped"], 2)
            self.assertIn("budget exhausted", s2["results"][0]["error"])
            # budget clips the per-hypothesis timeout to what is left
            s3 = HQ.run_queue(["H-B"], out_dir, cfg, in_process=True, registry=reg,
                              per_hyp_timeouts={"H-B": 2400}, total_budget_s=900)
            self.assertLessEqual(s3["results"][0]["timeout_s"], 900)
            self.assertEqual(s3["protocol"]["total_budget_s"], 900)

    def test_subprocess_isolation_handles_unknown_and_real_hypothesis(self):
        cfg = {"folds": 5, "repeats": 1, "epochs": 5, "hidden": 16, "seed": 42, "device": "cpu"}
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d)
            # H-NOPE is skipped inside subprocess (exit 1), H-10 runs next and succeeds
            summary = HQ.run_queue(["H-NOPE", "H-10"], out_dir, cfg, per_hyp_timeout=60, in_process=False)
            self.assertEqual(summary["counts"]["total"], 2)
            self.assertEqual(summary["results"][0]["status"], "skipped")
            self.assertEqual(summary["results"][1]["status"], "ok")
            self.assertIn("a2179_screen", summary["results"][1]["cases"])

    def test_smoke_pure_numpy_hypotheses_and_helpers(self):
        cfg = {"folds": 5, "repeats": 1, "epochs": 5, "hidden": 16, "seed": 42, "device": "cpu"}
        r21 = HQ.run_h21(cfg)
        self.assertIn("raw_shift_abs", r21["cases"]["a2179_screen"])
        self.assertIn("cal_shift_abs", r21["cases"]["a2179_screen"])

        # Synthetic bipartite graph helper check
        rows = [
            {"title": "MacBook Air A2179 screen", "snippet": "display lcd", "source": "kp", "lang": "sr"},
            {"title": "MacBook Air A2179 display", "snippet": "broken screen", "source": "kp", "lang": "sr"},
            {"title": "Data Engineer Python", "snippet": "spark sql", "company": "Acme", "source": "jobs", "lang": "en"},
            {"title": "Senior Data Engineer", "snippet": "python dbt", "company": "Acme", "source": "jobs", "lang": "en"},
        ]
        edges, n_attrs = HQ._build_bipartite_attr_edges(rows)
        self.assertEqual(edges.shape[0], 2)
        self.assertGreater(n_attrs, 0)
        self.assertGreater(edges.shape[1], 0)

        # Spearman & Platt helpers
        self.assertAlmostEqual(HQ._spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=6)
        self.assertAlmostEqual(HQ._spearman([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=6)
        a, b = HQ._fit_platt(np.array([-2.0, -1.0, 1.0, 2.0]), np.array([0, 0, 1, 1]))
        self.assertGreater(a, 0.0)

    def test_ci_runner_request_and_step_for_hypothesis_queue(self):
        with mock.patch.dict(os.environ, {"A2179_CI_RUNNER_EXP": "auto"}), tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "ci" / "requests").mkdir(parents=True)
            (root / "results").mkdir()
            (root / "ci" / "requests" / "runner_experiments.json").write_text(
                json.dumps({"id": "hq-v1", "steps": ["hypothesis_queue"]}), encoding="utf-8"
            )
            req = RE.runner_request(root)
            self.assertIsNotNone(req)
            self.assertEqual(req["steps"], ["hypothesis_queue"])

            fake_rec = {"name": "runner_exp[hypothesis_queue]", "ok": True, "exit_code": 0}
            with mock.patch.object(RE, "run", return_value=dict(fake_rec)) as m_run:
                recs = RE.runner_steps("python", root / "out", 60, req, dense=True)
                self.assertEqual(len(recs), 1)
                self.assertTrue(recs[0]["advisory"])
                name, cmd = m_run.call_args[0][0], m_run.call_args[0][1]
                self.assertEqual(name, "runner_exp[hypothesis_queue]")
                self.assertIn("eval/hypothesis_queue.py", cmd)

            # Once summary.json lands in results/, runner_request marks it fulfilled
            done_p = root / "results" / "2026-12-20_abc1234" / "reports" / "runner_exp" / "hq-v1" / "hypothesis_queue"
            done_p.mkdir(parents=True)
            (done_p / "summary.json").write_text("{}", encoding="utf-8")
            self.assertIsNone(RE.runner_request(root))


if __name__ == "__main__":
    unittest.main()
