import hashlib
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9äöüß]+", " ", (s or "").lower())).strip()


def _norm_url(u: str) -> str:
    return (u or "").strip().rstrip("/")


def _toks(s: str) -> set[str]:
    return set(_norm_text(s).split())


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / len(a | b) if inter else 0.0


class TestExp041SplitV2(unittest.TestCase):
    def test_split_v2_files_and_manifest_sha256(self):
        tr_path = ROOT / "datasets/de_jobs/split_v2_train.jsonl"
        te_path = ROOT / "datasets/de_jobs/split_v2_unseen_test.jsonl"
        self.assertTrue(tr_path.is_file())
        self.assertTrue(te_path.is_file())

        tr = _load_jsonl(tr_path)
        te = _load_jsonl(te_path)
        self.assertEqual(len(tr), 579)
        self.assertEqual(len(te), 160)
        self.assertEqual(sum(int(r["label"]) for r in tr), 282)
        self.assertEqual(sum(int(r["label"]) for r in te), 56)

        manifest = json.loads((ROOT / "datasets/manifest.json").read_text(encoding="utf-8"))
        by_role = {e["role"]: e for e in manifest["datasets"] if e.get("target") == "de_jobs"}
        self.assertIn("split_v2_train", by_role)
        self.assertIn("split_v2_unseen_test", by_role)
        self.assertTrue(by_role["split_v2_unseen_test"].get("frozen"))

        tr_sha = hashlib.sha256(tr_path.read_bytes()).hexdigest()
        te_sha = hashlib.sha256(te_path.read_bytes()).hexdigest()
        self.assertEqual(by_role["split_v2_train"]["sha256"], tr_sha)
        self.assertEqual(by_role["split_v2_unseen_test"]["sha256"], te_sha)

    def test_split_v2_zero_overlap_all_five_rules(self):
        tr = _load_jsonl(ROOT / "datasets/de_jobs/split_v2_train.jsonl")
        te = _load_jsonl(ROOT / "datasets/de_jobs/split_v2_unseen_test.jsonl")

        tr_urls = {_norm_url(str(r.get("url", ""))) for r in tr if _norm_url(str(r.get("url", "")))}
        tr_tc = {(_norm_text(str(r.get("title", ""))), _norm_text(str(r.get("company", "")))) for r in tr}
        tr_t = {_norm_text(str(r.get("title", ""))) for r in tr}
        tr_parsed = [(_norm_text(str(r.get("company", ""))), _toks(str(r.get("title", "")))) for r in tr]

        for r in te:
            u = _norm_url(str(r.get("url", "")))
            nt = _norm_text(str(r.get("title", "")))
            nc = _norm_text(str(r.get("company", "")))
            tk = _toks(str(r.get("title", "")))
            if u:
                self.assertNotIn(u, tr_urls)
            self.assertNotIn((nt, nc), tr_tc)
            self.assertNotIn(nt, tr_t)
            for c2, tk2 in tr_parsed:
                j = _jaccard(tk, tk2)
                if nc and nc == c2:
                    self.assertLess(j, 0.75)
                self.assertLess(j, 0.85)

    def test_exp041_results_artifact_complete(self):
        res_path = ROOT / "reports/exp041/results.json"
        self.assertTrue(res_path.is_file())
        d = json.loads(res_path.read_text(encoding="utf-8"))
        expected_models = {
            "pure_tfidf_svd", "tfidf_feat", "cv_score", "all_feat_logreg",
            "char_ngram_svm", "gbdt_feat", "stack_logreg", "stack_convex", "moe_gating",
        }
        self.assertEqual(set(d["outer_cv_summary"].keys()), expected_models)
        self.assertEqual(set(d["unseen_test_eval"].keys()), expected_models)
        self.assertEqual(len(d["calibration_top3"]), 3)
        self.assertIn("error_overlap", d["uniqueness_cross"])
        self.assertIn("mcnemar", d["uniqueness_cross"])
        self.assertIn("spearman_corr", d["uniqueness_cross"])
        self.assertIn("pearson_corr", d["uniqueness_cross"])

    def test_ci_air_suite_wiring(self):
        import sys
        sys.path.insert(0, str(ROOT / "ci"))
        import run_experiments as RE
        for step in (
            "exp041_air_suite",
            "exp041_air_missing_arms",
            "exp041_air_setfit",
            "exp041_air_lightgbm",
            "exp041_air_catboost",
        ):
            self.assertIn(step, RE.RUNNER_OUT)
        req = json.loads((ROOT / "ci/requests/runner_experiments.json").read_text(encoding="utf-8"))
        self.assertEqual(req["id"], "exp041-missing-arms-split-2026-12-22")
        self.assertEqual(
            req["steps"],
            ["exp041_air_setfit", "exp041_air_lightgbm", "exp041_air_catboost"],
        )
        air_src = (ROOT / "eval/exp041_air_suite.py").read_text(encoding="utf-8")
        self.assertIn("E41.run(write_report=False)", air_src)
        self.assertIn('"model_zoo_9"', air_src)
        self.assertIn("--arms", air_src)
        self.assertIn("--out-file", air_src)
        self.assertIn("faulthandler.enable", air_src)
        self.assertIn("run_lightgbm", air_src)
        self.assertIn("run_catboost", air_src)


if __name__ == "__main__":
    unittest.main()
