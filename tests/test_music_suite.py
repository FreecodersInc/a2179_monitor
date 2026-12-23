import json
import math
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "music"))
import generate_ace_step as g  # noqa: E402


def _make_sine_wav(path: Path, duration_s: float = 0.25, sr: int = 8000, freq: float = 440.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_s * sr))
    frames = bytearray()
    for i in range(n):
        v = int(round(0.3 * 32767 * math.sin(2.0 * math.pi * freq * i / sr)))
        frames.extend(struct.pack("<hh", v, v))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(frames))
    return path


class TestMusicSuite(unittest.TestCase):
    def test_tot_kto_ostalsya_config_valid_and_dry_run(self):
        cfg_path = Path(__file__).resolve().parents[1] / "music" / "tot_kto_ostalsya.json"
        cfg = g.load_config(cfg_path)
        self.assertTrue(g.is_suite_config(cfg))
        self.assertEqual(len(cfg["parts"]), 7)
        total_dur = sum(p["audio_duration"] for p in cfg["parts"])
        self.assertEqual(total_dur, 588)
        keys = [p["keyscale"] for p in cfg["parts"]]
        self.assertEqual(keys, ["Bb major", "F major", "C major", "G major", "D major", "D major", "A major"])
        with tempfile.TemporaryDirectory() as d:
            rc = g.main(["--config", str(cfg_path), "--output-dir", d, "--dry-run"])
            self.assertEqual(rc, 0)

    def test_assemble_only_with_crossfade(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            parts_dir = root / "parts"
            p1 = _make_sine_wav(parts_dir / "p1.wav", duration_s=0.5, sr=8000, freq=220.0)
            p2 = _make_sine_wav(parts_dir / "p2.wav", duration_s=0.5, sr=8000, freq=330.0)
            cfg_path = root / "suite.json"
            cfg_path.write_text(json.dumps({
                "id": "mini_suite",
                "crossfade_s": 0.1,
                "output_filename": "assembled.wav",
                "parts": [
                    {"id": "p1", "prompt": "cello", "audio_duration": 0.5, "keyscale": "Bb major"},
                    {"id": "p2", "prompt": "viola", "audio_duration": 0.5, "keyscale": "F major"},
                ],
            }), encoding="utf-8")
            summary_path = root / "summary.json"
            rc = g.main([
                "--config", str(cfg_path),
                "--output-dir", str(root),
                "--summary-json", str(summary_path),
                "--assemble-only",
            ])
            self.assertEqual(rc, 0)
            out_wav = root / "assembled.wav"
            self.assertTrue(out_wav.is_file())
            self.assertTrue((root / "latest.wav").is_file())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertTrue(summary["ok"])
            self.assertTrue(summary["suite"]["suite_complete"])
            self.assertAlmostEqual(summary["artifact"]["duration_s"], 0.9, places=2)
            self.assertEqual(summary["artifact"]["parts_count"], 2)
            self.assertTrue(p1.is_file() and p2.is_file())

    def test_unknown_part_raises(self):
        cfg_path = Path(__file__).resolve().parents[1] / "music" / "tot_kto_ostalsya.json"
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                g.main(["--config", str(cfg_path), "--output-dir", d, "--part", "no_such_part", "--dry-run"])


if __name__ == "__main__":
    unittest.main()
