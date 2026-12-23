import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "music"))
sys.path.insert(0, str(ROOT / "ci"))
import generate_ace_step as g  # noqa: E402
import run_experiments as rexp  # noqa: E402


class TestMusicSingleContinuousSuite(unittest.TestCase):
    def test_tot_kto_ostalsya_config_valid_and_dry_run(self):
        cfg_path = ROOT / "music" / "tot_kto_ostalsya.json"
        cfg = g.load_config(cfg_path)
        self.assertNotIn("parts", cfg)
        self.assertEqual(cfg["audio_duration"], 588)
        self.assertEqual(cfg["bpm"], 60)
        self.assertEqual(cfg["timesignature"], "4")
        self.assertEqual(cfg["keyscale"], "Bb major")
        self.assertEqual(cfg["output_format"], "mp3")
        self.assertEqual(cfg["bitrate_kbps"], 192)
        self.assertTrue(cfg["output_filename"].endswith(".mp3"))
        # Prompt must stay safely within AceStepPipeline's max_text_length=256 tokens
        self.assertLess(len(cfg["prompt"].split()), 180)
        # Lyrics must encode all 6 chapters and all 6 keys in the ascending-fifths chain
        for key in ("Bb major", "F major", "C major", "G major", "D major", "A major"):
            self.assertIn(key, cfg["lyrics"])
        for ch in ("Chapter 1", "Chapter 2", "Chapter 3", "Chapter 4", "Chapter 5a", "Chapter 5b", "Chapter 6"):
            self.assertIn(ch, cfg["lyrics"])

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as d:
            with redirect_stdout(buf):
                rc = g.main(["--config", str(cfg_path), "--output-dir", d, "--dry-run"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["dry_run"])
        res = payload["resolved"]
        self.assertEqual(res["mode"], "single_continuous")
        self.assertEqual(res["audio_duration_s"], 588.0)
        self.assertEqual(res["output_format"], "mp3")
        self.assertEqual(res["bitrate_kbps"], 192)
        self.assertTrue(res["output_path"].endswith("tot_kto_ostalsya_suite_ace_step_v15.mp3"))

    def test_write_audio_artifact_mp3_and_wav_fallback(self):
        class _FakeSF:
            def __init__(self, allow_mp3: bool):
                self.allow_mp3 = allow_mp3

            def write(self, path, data, sr, format="WAV", subtype=None):
                if format == "MP3":
                    if not self.allow_mp3:
                        raise RuntimeError("no mp3 support")
                    Path(path).write_bytes(b"ID3FAKE_MP3_BYTES" * 16)
                else:
                    Path(path).write_bytes(b"RIFFFAKE_WAV_BYTES" * 16)

        import numpy as np

        samples = np.zeros((8000, 2), dtype=np.float32)

        with tempfile.TemporaryDirectory() as d:
            out_mp3 = Path(d) / "suite.mp3"
            with mock.patch("shutil.which", return_value=None):
                art = g.write_audio_artifact(
                    samples, 8000, out_mp3, output_format="mp3", bitrate_kbps=192, sf_mod=_FakeSF(True)
                )
            self.assertEqual(art["format"], "mp3")
            self.assertEqual(art["encoder"], "soundfile_mp3")
            self.assertTrue(out_mp3.is_file())

        with tempfile.TemporaryDirectory() as d:
            out_mp3 = Path(d) / "suite.mp3"
            with mock.patch("shutil.which", return_value=None):
                art = g.write_audio_artifact(
                    samples, 8000, out_mp3, output_format="mp3", bitrate_kbps=192, sf_mod=_FakeSF(False)
                )
            self.assertEqual(art["format"], "wav")
            self.assertTrue(art["mp3_fallback"])
            self.assertTrue((Path(d) / "suite.wav").is_file())

    def test_music_step_has_no_artificial_timeout_when_budget_null(self):
        captured = {}

        def _fake_run(name, cmd, timeout, env=None, with_secrets=False):
            captured.update(name=name, cmd=cmd, timeout=timeout)
            return {"name": name, "ok": True, "exit_code": 0}

        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(rexp, "run", side_effect=_fake_run):
                rec = rexp.music_step(
                    sys.executable,
                    Path(d),
                    1800,
                    {
                        "id": "test-full",
                        "config": "music/tot_kto_ostalsya.json",
                        "output_dir": d,
                        "format": "mp3",
                        "bitrate_kbps": 192,
                        "time_budget_s": None,
                    },
                )
        self.assertTrue(rec["ok"])
        self.assertIsNone(captured["timeout"])
        self.assertIn("--format", captured["cmd"])
        self.assertIn("mp3", captured["cmd"])


if __name__ == "__main__":
    unittest.main()
