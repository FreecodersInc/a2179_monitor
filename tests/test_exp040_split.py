"""Unit tests for EXP-040 deduplicated stratified 80/20 train/test split and manifest integrity."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import exp040_train_test_split as E40  # noqa: E402


class TestExp040Split(unittest.TestCase):
    def setUp(self) -> None:
        self.train_path = ROOT / "datasets/de_jobs/split_v1_train.jsonl"
        self.test_path = ROOT / "datasets/de_jobs/split_v1_test.jsonl"
        self.manifest_path = ROOT / "datasets/manifest.json"
        self.report_path = ROOT / "reports/exp040/results.json"

    def test_split_files_exist_and_zero_leakage(self) -> None:
        self.assertTrue(self.train_path.is_file(), "split_v1_train.jsonl missing")
        self.assertTrue(self.test_path.is_file(), "split_v1_test.jsonl missing")
        train_rows = E40._load_jsonl(self.train_path)
        test_rows = E40._load_jsonl(self.test_path)

        # Zero exact or near-duplicate leakage
        E40.verify_zero_leakage(train_rows, test_rows)

        # Sum matches deduplicated pool (612 raw - 33 exact norm(title, company) duplicates = 579)
        self.assertEqual(len(train_rows) + len(test_rows), 579)
        self.assertEqual(len(train_rows), 463)
        self.assertEqual(len(test_rows), 116)

        # Stratified class balance closely matches (~48.7% pos)
        tr_rate = sum(int(r["label"]) for r in train_rows) / len(train_rows)
        te_rate = sum(int(r["label"]) for r in test_rows) / len(test_rows)
        self.assertLess(abs(tr_rate - te_rate), 0.015)

    def test_manifest_matches_split_sha256_and_metadata(self) -> None:
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        by_role = {
            (d.get("target"), d.get("role")): d
            for d in manifest.get("datasets", [])
        }
        for role, path, expected_split in (
            ("split_v1_train", self.train_path, "train"),
            ("split_v1_test", self.test_path, "test"),
        ):
            entry = by_role.get(("de_jobs", role))
            self.assertIsNotNone(entry, f"Missing manifest entry for de_jobs/{role}")
            actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(entry["sha256"], actual_sha)
            self.assertEqual(entry["seed"], 42)
            self.assertEqual(entry["split"], expected_split)
            self.assertEqual(entry["label_version"], "2026-12-21")
            rows = E40._load_jsonl(path)
            self.assertEqual(entry["rows"], len(rows))
            self.assertEqual(entry["positives"], sum(int(r["label"]) for r in rows))

        self.assertTrue(by_role[("de_jobs", "split_v1_test")].get("frozen"))

    def test_report_artifact_present_and_honest(self) -> None:
        self.assertTrue(self.report_path.is_file(), "reports/exp040/results.json missing")
        rep = json.loads(self.report_path.read_text(encoding="utf-8"))
        self.assertEqual(rep["exp"], "EXP-040")
        self.assertTrue(rep["split"]["zero_overlap_verified"])
        self.assertEqual(rep["leakage_audit"]["pure_tfidf_svd"]["status"], "clean")
        self.assertEqual(rep["leakage_audit"]["cv_score"]["status"], "optimistic_rule_leakage")
        for m in ("pure_tfidf_svd", "tfidf_feat", "cv_score", "all_feat_logreg", "stack_logreg", "stack_convex", "moe_gating"):
            self.assertIn(m, rep["test_frozen_eval"])
            self.assertIn("bootstrap_95ci", rep["test_frozen_eval"][m])


if __name__ == "__main__":
    unittest.main()
