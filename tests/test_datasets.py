"""Tests for unified datasets/ layout, manifest integrity, candidate dedup-merge, and canonical dense_scores."""
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from tests.helpers import ROOT

sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "ci"))
import dataset_sync as DS  # noqa: E402
import gnn_experiment as G  # noqa: E402
import select_steps as SS  # noqa: E402
from a2179.target import dense_scores_dir, eval_data_path  # noqa: E402


class TestDatasetManifest(unittest.TestCase):
    def test_manifest_matches_files_and_hashes(self):
        mpath = ROOT / "datasets" / "manifest.json"
        self.assertTrue(mpath.is_file(), "datasets/manifest.json must exist")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], 1)

        by_key = {(d["target"], d["role"]): d for d in manifest["datasets"]}
        for expected in (
            ("a2179_screen", "labeled"),
            ("a2179_screen", "holdout"),
            ("a2179_screen", "unlabeled_pool"),
            ("de_jobs", "labeled"),
            ("de_jobs", "holdout"),
        ):
            self.assertIn(expected, by_key)

        for entry in manifest["datasets"]:
            p = ROOT / entry["path"]
            self.assertTrue(p.is_file(), f"missing dataset file: {entry['path']}")
            rows = DS.load_jsonl(p)
            self.assertEqual(len(rows), entry["rows"], entry["path"])
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(sha, entry["sha256"], entry["path"])
            for alias in entry.get("aliases", []):
                ap = ROOT / alias
                self.assertTrue(ap.is_file(), f"missing alias: {alias}")

        for target in ("a2179_screen", "de_jobs"):
            entries = manifest["dense_scores"].get(target, [])
            self.assertEqual(len(entries), 12, f"expected 12 canonical dense_scores for {target}")
            for e in entries:
                p = ROOT / e["path"]
                self.assertTrue(p.is_file(), f"missing dense_scores: {e['path']}")
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), e["sha256"], e["path"])

    def test_canonical_dense_scores_discovery(self):
        for target in ("a2179_screen", "de_jobs"):
            ddir = dense_scores_dir(target)
            self.assertEqual(ddir, ROOT / "datasets" / target / "dense_scores")
            found = G.find_dense_files(None, target_name=target)
            self.assertEqual(len(found), 12)
            self.assertIn("minilm", found)
            self.assertIn("bge-m3", found)
            self.assertEqual(found["minilm"].parent, ddir)

    def test_transitional_symlinks_resolve_to_canonical(self):
        self.assertEqual((ROOT / "eval" / "labeled.jsonl").resolve(), eval_data_path("a2179_screen").resolve())
        self.assertEqual((ROOT / "eval" / "de_jobs" / "labeled.jsonl").resolve(), eval_data_path("de_jobs").resolve())
        self.assertEqual(
            (ROOT / "eval" / "de_jobs" / "batch3.jsonl").resolve(),
            (ROOT / "datasets" / "de_jobs" / "holdout.jsonl").resolve(),
        )
        self.assertEqual(
            (ROOT / "eval" / "dense_scores.jsonl").resolve(),
            (ROOT / "datasets" / "a2179_screen" / "dense_scores" / "dense_scores.jsonl").resolve(),
        )

    def test_ci_select_steps_recognizes_datasets_paths(self):
        self.assertEqual(SS.decide(["datasets/a2179_screen/labeled.jsonl"])["mode"], "full")
        de = SS.decide(["datasets/de_jobs/labeled.jsonl"])
        self.assertEqual(de["mode"], "targeted")
        self.assertIn("targets", de["steps"])


class TestCandidateDedupMerge(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_jsonl(self, path: Path, rows: list[dict]):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_dedup_by_key_and_url_skips_known_and_is_idempotent(self):
        known = self.tmp / "known.jsonl"
        self._write_jsonl(known, [
            {"key": "kp:1", "url": "https://kp.rs/1/", "title": "already labeled"},
            {"key": "kp:2", "url": "https://kp.rs/2", "title": "already holdout"},
        ])

        d1 = self.tmp / "kp_daily" / "2026-11-20" / "candidates.jsonl"
        d2 = self.tmp / "kp_daily" / "2026-11-21" / "candidates.jsonl"
        self._write_jsonl(d1, [
            {"key": "kp:1", "url": "https://kp.rs/1", "title": "dup of labeled"},
            {"key": "kp:3", "url": "https://kp.rs/3/", "title": "new item A"},
            {"key": "", "url": "https://kp.rs/4/", "title": "url-only item B"},
        ])
        self._write_jsonl(d2, [
            {"key": "kp:999", "url": "https://kp.rs/2/", "title": "url matches holdout"},
            {"key": "kp:3", "url": "https://kp.rs/3", "title": "new item A seen again"},
            {"key": "", "url": "https://kp.rs/4", "title": "url-only item B seen again"},
            {"key": "kp:5", "url": "https://kp.rs/5", "title": "new item C"},
        ])

        out = self.tmp / "unlabeled_pool.jsonl"
        st1 = DS.merge_candidates([d1, d2], known_paths=[known], existing_pool_path=out, out_path=out)
        self.assertEqual(st1["source_files"], 2)
        self.assertEqual(st1["raw_rows"], 7)
        self.assertEqual(st1["skipped_known"], 2)
        self.assertEqual(st1["dup_within_sources"], 2)
        self.assertEqual(st1["added_rows"], 3)
        self.assertEqual(st1["total_pool_rows"], 3)

        rows = DS.load_jsonl(out)
        by_title = {r["title"]: r for r in rows}
        self.assertEqual(by_title["new item A"]["seen_dates"], ["2026-11-20", "2026-11-21"])
        self.assertEqual(by_title["new item A"]["first_seen"], "2026-11-20")
        self.assertEqual(by_title["new item A"]["last_seen"], "2026-11-21")
        self.assertEqual(by_title["new item A"]["seen_count"], 2)
        self.assertEqual(by_title["url-only item B"]["seen_dates"], ["2026-11-20", "2026-11-21"])
        self.assertEqual(by_title["new item C"]["seen_dates"], ["2026-11-21"])

        # Re-running on the same inputs is idempotent
        st2 = DS.merge_candidates([d1, d2], known_paths=[known], existing_pool_path=out, out_path=out)
        self.assertEqual(st2["existing_pool_rows"], 3)
        self.assertEqual(st2["added_rows"], 0)
        self.assertEqual(st2["total_pool_rows"], 3)


if __name__ == "__main__":
    unittest.main()
