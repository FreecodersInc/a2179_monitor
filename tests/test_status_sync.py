"""CI guard: HYPOTHESES, EXP verdict lines/headers, work/T-* headers, datasets/manifest.json,
work/STATUS.md and the PROJECT_REPORT status block agree."""
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import status_check  # noqa: E402


class StatusSync(unittest.TestCase):
    def test_repo_is_in_sync(self):
        errs = status_check.problems() + status_check.stale()
        self.assertEqual(errs, [], "\n".join(errs))

    def _copy(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        for sub in ("experiments", "work", "reports"):
            (d / sub).mkdir()
        for f in (ROOT / "experiments").glob("*.md"):
            shutil.copy(f, d / "experiments" / f.name)
        for f in (ROOT / "work").glob("*.md"):
            shutil.copy(f, d / "work" / f.name)
        shutil.copy(ROOT / "reports" / "PROJECT_REPORT.md", d / "reports" / "PROJECT_REPORT.md")
        return d

    def test_verdict_divergence_is_caught(self):
        d = self._copy()
        f = next((d / "experiments").glob("EXP-026_*.md"))
        f.write_text(f.read_text().replace("| вердикты | H-45 refuted |", "| вердикты | H-45 accepted |"))
        self.assertTrue(any("H-45" in e for e in status_check.problems(d)))

    def test_stale_status_file_is_caught(self):
        d = self._copy()
        (d / "work" / "STATUS.md").write_text("old\n")
        self.assertTrue(status_check.stale(d))

    def test_checked_hypothesis_needs_a_decision(self):
        d = self._copy()
        h = d / "experiments" / "HYPOTHESES.md"
        lines = [l if not l.startswith("| H-43 | accepted |") else "|".join(l.split("|")[:5]) + "|  |" for l in h.read_text().split("\n")]
        h.write_text("\n".join(lines))
        self.assertTrue(any(e.startswith("H-43") and "решения" in e for e in status_check.problems(d)))

    def test_parse_verdicts_handles_backticks_and_russian_prose(self):
        self.assertEqual(status_check.parse_verdicts("H-55 `partial`"), [("H-55", "partial")])
        self.assertEqual(
            status_check.parse_verdicts("H-55 остаётся `partial` (шум разметки подтверждён, не accepted)"),
            [("H-55", "partial")],
        )
        self.assertEqual(
            status_check.parse_verdicts("H-47 partial, H-48 refuted"),
            [("H-47", "partial"), ("H-48", "refuted")],
        )

    def test_singular_verdict_field_and_divergence_caught(self):
        d = self._copy()
        f = d / "experiments" / "EXP-039_blind-holdout-relabel-and-cv-score.md"
        f.write_text(
            f.read_text()
            .replace("| вердикты |", "| вердикт |")
            .replace("H-55 финализирована как `partial`", "H-55 финализирована как `accepted`")
        )
        errs = status_check.problems(d)
        self.assertTrue(any("H-55" in e and "accepted" in e for e in errs), errs)

    def test_duplicate_active_exp_prefix_is_caught(self):
        d = self._copy()
        dup = d / "experiments" / "EXP-033_label_review.md"
        dup.write_text(dup.read_text().replace("| статус | superseded", "| статус | done"))
        errs = status_check.problems(d)
        self.assertTrue(any("EXP-033" in e and "дубликат" in e for e in errs), errs)

    def test_hypotheses_prose_counts_drift_is_caught(self):
        d = self._copy()
        h = d / "experiments" / "HYPOTHESES.md"
        h.write_text(h.read_text().replace("Из 55 гипотез проверено 40:", "Из 45 гипотез проверено 24:"))
        errs = status_check.problems(d)
        self.assertTrue(any("в шапке всего 45" in e for e in errs), errs)

    def test_hypotheses_section_heading_range_is_caught(self):
        d = self._copy()
        h = d / "experiments" / "HYPOTHESES.md"
        h.write_text(h.read_text().replace("(H-47…H-55)", "(H-47…H-52)"))
        errs = status_check.problems(d)
        self.assertTrue(any("заявляет H-47…H-52" in e for e in errs), errs)

    def test_hypotheses_top_vs_bottom_exp_parity_is_caught(self):
        d = self._copy()
        h = d / "experiments" / "HYPOTHESES.md"
        import re as _re
        h.write_text(_re.sub(r"(\| H-53 \| refuted \| )[^|]+(\|)", r"\1EXP-033 \2", h.read_text(), count=1))
        errs = status_check.problems(d)
        self.assertTrue(any("H-53: список EXP" in e for e in errs), errs)

    def test_missing_exp_commit_hash_is_caught(self):
        d = self._copy()
        f = d / "experiments" / "EXP-035_full-blind-relabel-de-jobs.md"
        f.write_text(f.read_text().replace("`05321c6`, ", ""))
        errs = status_check.problems(d)
        self.assertTrue(any("EXP-035_full-blind-relabel-de-jobs.md" in e and "commit hash" in e for e in errs), errs)

    def test_broken_exp_header_path_is_caught(self):
        d = self._copy()
        (d / "eval").mkdir()
        (d / "reports" / "exp035").mkdir(parents=True)
        (d / "reports" / "exp035" / "results.json").write_text("{}")
        f = d / "experiments" / "EXP-035_full-blind-relabel-de-jobs.md"
        f.write_text(f.read_text().replace("`reports/exp035/results.json`", "`reports/exp035/missing.json`"))
        errs = status_check._check_exp_headers(d)
        self.assertTrue(any("reports/exp035/missing.json" in e for e in errs), errs)

    def test_manifest_drift_and_label_version_are_caught(self):
        d = self._copy()
        ds_dir = d / "datasets" / "de_jobs"
        ds_dir.mkdir(parents=True)
        data_file = ds_dir / "labeled.jsonl"
        content = (
            json.dumps({"id": 1, "label": 1, "label_version": "EXP-035"}) + "\n"
            + json.dumps({"id": 2, "label": 0, "label_version": "OLD"}) + "\n"
        )
        data_file.write_text(content, encoding="utf-8")
        sha = hashlib.sha256(data_file.read_bytes()).hexdigest()
        manifest = {
            "schema_version": 1,
            "datasets": [
                {
                    "target": "de_jobs",
                    "role": "labeled",
                    "path": "datasets/de_jobs/labeled.jsonl",
                    "rows": 2,
                    "positives": 2,
                    "label_version": "EXP-035",
                    "sha256": "0" * 64,
                }
            ],
            "dense_scores": {},
        }
        (d / "datasets" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        errs = status_check._check_manifest(d)
        self.assertTrue(any("sha256" in e for e in errs), errs)
        self.assertTrue(any("positives=2" in e for e in errs), errs)
        self.assertTrue(any("label_version" in e for e in errs), errs)
        # Fix all three -> 0 errors
        manifest["datasets"][0]["sha256"] = sha
        manifest["datasets"][0]["positives"] = 1
        data_file.write_text(content.replace('"OLD"', '"EXP-035"'), encoding="utf-8")
        manifest["datasets"][0]["sha256"] = hashlib.sha256(data_file.read_bytes()).hexdigest()
        (d / "datasets" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(status_check._check_manifest(d), [])


if __name__ == "__main__":
    unittest.main()
