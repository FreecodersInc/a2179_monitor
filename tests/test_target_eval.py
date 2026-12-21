"""T-002 / T-004: eval and sweep per target profile, CI loops the other targets."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.helpers import ROOT

sys.path.insert(0, str(ROOT / "ci"))
sys.path.insert(0, str(ROOT / "eval"))
import run_experiments as rx  # noqa: E402
import write_results as wr  # noqa: E402
from a2179.target import eval_data_path, load_target  # noqa: E402

JOBS = [  # a tiny hand-made set, only to exercise the plumbing (not a measurement)
    ("Senior Data Engineer (Python, Spark, Airflow), Remote Canada", "Build batch and streaming pipelines", 1),
    ("Data Engineer, dbt + Snowflake, Toronto", "ELT pipelines, data modelling", 1),
    ("Data Engineer, Kafka, remote EU (English)", "Streaming platform team", 1),
    ("Frontend Engineer, React", "Build UI components", 0),
    ("Data Analyst, Tableau dashboards", "Reporting for sales", 0),
    ("Sales Manager, SaaS", "Quota carrying role", 0),
    ("Machine Learning Researcher, PhD", "Publish papers", 0),
    ("Customer Support Specialist", "Help our customers", 0),
]


def write_jobs(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"id": i, "title": t, "snippet": s, "label": y, "lang": "en",
                                        "kind": "job", "source": "test"}) + "\n"
                            for i, (t, s, y) in enumerate(JOBS, 1)), encoding="utf-8")


def py(*args, cwd=ROOT):
    return subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True, timeout=120,
                          env={**os.environ, "HF_HUB_OFFLINE": "1"})


class TestProfilePaths(unittest.TestCase):
    def test_labeled_set_from_profile(self):
        self.assertEqual(eval_data_path("a2179_screen"), ROOT / "datasets" / "a2179_screen" / "labeled.jsonl")
        self.assertEqual(eval_data_path("de_jobs"), ROOT / "datasets" / "de_jobs" / "labeled.jsonl")
        self.assertEqual(load_target("a2179_screen").eval.get("data"), "datasets/a2179_screen/labeled.jsonl")
        # Transitional aliases in eval/ resolve to the canonical datasets/ files
        self.assertEqual((ROOT / "eval" / "labeled.jsonl").resolve(), eval_data_path("a2179_screen").resolve())
        self.assertEqual((ROOT / "eval" / "de_jobs" / "labeled.jsonl").resolve(), eval_data_path("de_jobs").resolve())


class TestDeJobsRules(unittest.TestCase):
    def test_geography_and_bare_title(self):
        # CI run 2cf7478: "Senior Data Engineer" was dropped (no part term) and any title with
        # Toronto / Canada was dropped as "laptop_specs" (the A2179 whole laptop exclusion)
        from a2179.rules import classify
        for t in ("Senior Data Engineer", "Data Engineer, Python, Toronto", "Data Engineer (SQL) remote Canada"):
            self.assertTrue(classify(t, "", target="de_jobs").match, t)
        for t in ("Data Analyst, SQL, Toronto", "Data Engineering Bootcamp Toronto"):
            self.assertFalse(classify(t, "", target="de_jobs").match, t)

    def test_exp036_frozen_rules_alignment(self):
        # EXP-036: docs/labeling_rules_2026-12-21.md boundaries
        import cv_distance as CVD
        from a2179.rules import classify
        tg = load_target("de_jobs")
        stack = CVD.stack_terms(json.loads((ROOT / "targets" / "de_jobs.json").read_text()).get("skills", {}))
        pos_titles = (
            "Senior Data Platform Engineer",
            "Staff Machine Learning Engineer",
            "Senior AI Engineer",
            "Principal Engineer, AI Platform",
            "Site Reliability Engineer",
            "Senior Software Engineer — Kubernetes Control Plane",
            "Staff Software Engineer - Distributed Data Systems",
        )
        neg_titles = (
            "AI Engineer - FDE (Forward Deployed Engineer)",
            "Senior Solutions Architect (AI/ML)",
            "Data Engineer Intern (Summer 2027)",
            "Engineering Manager, Data Platform",
            "Director of Data Engineering",
            "Staff Data Scientist",
            "Senior Mobile Cross Platform Engineer",
            "Technical Product Lead AI Finance App",
        )
        for t in pos_titles:
            p = CVD.parts(t, "", tg, stack)
            self.assertGreaterEqual(p["cv_score"], 0.30, f"expected positive cv_score for {t}: {p}")
        for t in neg_titles:
            p = CVD.parts(t, "", tg, stack)
            self.assertLess(p["cv_score"], 0.20, f"expected excluded/low cv_score for {t}: {p}")
            self.assertFalse(classify(t, "", target="de_jobs").match, t)


class TestFeatureGroups(unittest.TestCase):
    def test_profile_groups(self):
        import sweep as S
        rx = S.feature_rx("de_jobs")
        self.assertEqual(S.features("Senior Data Engineer, Spark", "", rx), (1.0, ["display"]))
        self.assertEqual(S.features("Data Analyst, Tableau", "", rx), (-1.0, ["analyst"]))
        self.assertIs(S.feature_rx("a2179_screen")[0], S.RX_DISPLAY)   # A2179 keeps its fixed groups


class TestEvalSweepPerTarget(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_de_jobs_runs_on_its_own_rules_and_prototypes(self):
        data = self.tmp / "jobs.jsonl"
        write_jobs(data)
        p = py("eval/run_eval.py", "--target", "de_jobs", "--data", str(data), "--no-embed",
               "--out-dir", str(self.tmp / "ev"), "--config", str(self.tmp / "x.json"))
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        rep = json.loads((self.tmp / "ev" / "eval_report.json").read_text())
        self.assertEqual((rep["target"], rep["dataset"]["n"], rep["dataset"]["positives"]), ("de_jobs", 8, 3))
        self.assertIn("DE jobs", (self.tmp / "ev" / "eval_report.md").read_text())
        p = py("eval/sweep.py", "--target", "de_jobs", "--data", str(data), "--out", str(self.tmp / "sw" / "s.json"),
               "--dense-scores", str(self.tmp / "sw" / "none.jsonl"))
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        sw = json.loads((self.tmp / "sw" / "s.json").read_text())
        self.assertEqual((sw["target"], sw["n"]), ("de_jobs", 8))
        # the A2179 display / hinge feature groups must not fire on job titles
        self.assertTrue(all("hinge" not in g for g in sw["features"].values()))

    def test_missing_labeled_set_is_exit_4(self):
        for script in ("eval/run_eval.py", "eval/sweep.py"):
            p = py(script, "--target", "de_jobs", "--data", str(self.tmp / "none.jsonl"),
                   *(["--out-dir", str(self.tmp)] if "eval" in script.split("/")[1] else ["--out", str(self.tmp / "s.json")]))
            self.assertEqual(p.returncode, 4, (script, p.stderr))
            self.assertIn("no labeled set", p.stderr)


class TestCiTargets(unittest.TestCase):
    def test_other_targets(self):
        self.assertEqual(rx.other_targets("a2179_screen,de_jobs,de_jobs, x;y ,"), ["de_jobs"])

    def test_skipped_without_labels_and_metrics(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            fake = tmp / "fake.py"   # stands in for the venv python: exits 4 like a target with no set
            fake.write_text("import sys; print('target de_jobs: no labeled set at x', file=sys.stderr); sys.exit(4)\n")
            steps = rx.target_steps("de_jobs", sys.executable, tmp, False, True, 30)
            # with the real scripts: de_jobs has no eval/de_jobs/labeled.jsonl in the repo yet
            if not eval_data_path("de_jobs").is_file():
                self.assertEqual(len(steps), 1)
                self.assertTrue(steps[0]["ok"] and steps[0]["advisory"])
                self.assertIn("no labeled set", steps[0]["skipped"])
                m = wr.target_metrics(tmp, steps)
                self.assertIn("no labeled set", m["de_jobs"]["skipped"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_metrics_and_reports_per_target(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            d = tmp / "targets" / "de_jobs"
            (d / "eval").mkdir(parents=True)
            (d / "sweep").mkdir(parents=True)
            shutil.copy(ROOT / "tests" / "fixtures" / "eval_report_99.json", d / "eval" / "eval_report.json")
            (d / "eval" / "eval_report.md").write_text("# Eval report: DE jobs\n")
            shutil.copy(ROOT / "tests" / "fixtures" / "sweep_99.json", d / "sweep" / "sweep.json")
            (d / "sweep" / "dense_scores_e5-small.jsonl").write_text('{"id": 1}\n')   # T-029: extra embedders kept
            m = wr.target_metrics(tmp, [])
            self.assertIn("modes", m["de_jobs"]["eval"])
            self.assertIn("variants", m["de_jobs"]["sweep"])
            res = tmp / "results" / "r.json"
            res.parent.mkdir()
            res.write_text("{}")
            out = wr.attach_reports(tmp, res)
            self.assertTrue((out / "targets" / "de_jobs" / "eval_report.md").is_file())
            self.assertFalse((out / "targets" / "de_jobs" / "sweep.json").exists())   # big file stays out
            self.assertTrue((out / "targets" / "de_jobs" / "dense_scores_e5-small.jsonl").is_file())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()


class TestCpuDefaults(unittest.TestCase):
    def test_compute_env_cpu_by_default(self):
        e = rx.compute_env({})
        self.assertEqual((e["A2179_DEVICE"], e["CUDA_VISIBLE_DEVICES"], e["A2179_EMBED_BATCH"]), ("cpu", "", "16"))
        self.assertLessEqual(int(e["OMP_NUM_THREADS"]), 4)
        g = rx.compute_env({"A2179_CI_DEVICE": "cuda", "A2179_CI_THREADS": "2", "A2179_CI_EMBED_BATCH": "8"})
        self.assertNotIn("CUDA_VISIBLE_DEVICES", g)
        self.assertEqual((g["OMP_NUM_THREADS"], g["A2179_EMBED_BATCH"]), ("2", "8"))

    def test_cached_small_skips_large_models(self):
        import sweep as S
        from unittest import mock
        with mock.patch.object(S, "hf_cached", lambda mid: True):
            short = [m["short"] for m in S.select_embedders("cached-small")]
        self.assertIn("e5-base", short)
        for big in ("bge-m3", "e5-large", "labse", "e5-large-instruct"):
            self.assertNotIn(big, short)
        self.assertEqual([m["short"] for m in S.select_embedders("bge-m3")], ["bge-m3"])   # by name: allowed


class TestDenseCache(unittest.TestCase):
    def test_second_run_reuses_scores(self):
        import sweep as S
        from unittest import mock
        from a2179 import embedder as E
        made = []

        class Sim:
            def __init__(self, model, **kw):
                made.append(model)
                self.device = "cpu"

            def score_many(self, texts):
                return [(0.5, 0.25)] * len(texts)
        tmp = Path(tempfile.mkdtemp())
        rows = [{"id": 1, "title": "a", "snippet": ""}, {"id": 2, "title": "b", "snippet": ""}]
        try:
            with mock.patch.dict(os.environ, {"A2179_DENSE_CACHE": str(tmp / "cache")}), \
                    mock.patch.object(E, "EmbedSim", Sim):
                self.assertEqual(S.compute_dense(rows, tmp / "1.jsonl", "m", "query: ", "query: "), "computed")
                self.assertEqual(S.compute_dense(rows, tmp / "2.jsonl", "m", "query: ", "query: "), "cached")
                self.assertEqual((tmp / "1.jsonl").read_text(), (tmp / "2.jsonl").read_text())
                # another prefix, another row text: computed again
                self.assertEqual(S.compute_dense(rows, tmp / "3.jsonl", "m", "passage: ", "query: "), "computed")
                rows2 = [dict(rows[0], title="changed"), rows[1]]
                self.assertEqual(S.compute_dense(rows2, tmp / "4.jsonl", "m", "query: ", "query: "), "computed")
            self.assertEqual(made, ["m", "m", "m"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_mixed_embedder_spec(self):
        import sweep as S
        from unittest import mock
        with mock.patch.object(S, "hf_cached", lambda mid: True):
            short = [m["short"] for m in S.select_embedders("cached-small,bge-m3,e5-large,mpnet")]
        self.assertIn("bge-m3", short)
        self.assertIn("e5-large", short)
        self.assertEqual(short.count("mpnet"), 1)
