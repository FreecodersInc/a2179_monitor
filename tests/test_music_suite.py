import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import ci.run_experiments as run_exp
import music.generate_ace_step as gen

ROOT = Path(__file__).resolve().parent.parent


def _write_sine_wav(path: Path, duration_s: float, freq_hz: float, amp: float = 0.2, sr: int = 48000, ch: int = 2) -> None:
    frames = int(round(duration_s * sr))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        buf = bytearray()
        for i in range(frames):
            val = amp * math.sin(2.0 * math.pi * freq_hz * (i / float(sr)))
            sample = max(-32768, min(32767, int(round(val * 32767.0))))
            packed = struct.pack("<h", sample)
            buf.extend(packed * ch)
        w.writeframes(bytes(buf))


class TestMusicSuite(unittest.TestCase):
    def test_tot_kto_ostalsya_7_segment_config_and_dry_run(self):
        cfg_path = ROOT / "music" / "tot_kto_ostalsya.json"
        cfg = gen.load_config(cfg_path)
        self.assertTrue(gen.is_suite_config(cfg))
        parts = cfg["parts"]
        self.assertEqual(len(parts), 7)
        self.assertEqual(sum(p["audio_duration"] for p in parts), 588)
        self.assertEqual(
            [p["keyscale"] for p in parts],
            ["Bb major", "F major", "C major", "G major", "D major", "D major", "A major"],
        )
        self.assertEqual(cfg["bpm"], 60)
        self.assertEqual(cfg["timesignature"], "4")
        self.assertEqual(cfg["target_sample_rate"], 48000)
        self.assertEqual(cfg["target_channels"], 2)
        self.assertEqual(cfg["target_rms_dbfs"], -18.0)
        self.assertEqual(cfg["target_peak_dbfs"], -1.0)
        self.assertEqual(cfg["crossfade_s"], 1.5)
        self.assertEqual(cfg["part_mp3_bitrate_kbps"], 192)

        self.assertTrue(cfg.get("instrumental"))
        self.assertEqual(cfg.get("vocal_language"), "unknown")
        self.assertEqual(cfg.get("lyrics"), "[Instrumental]")

        for idx, p in enumerate(parts):
            self.assertEqual(p["bpm"], 60)
            self.assertEqual(p["timesignature"], "4")
            self.assertLessEqual(p["audio_duration"], 127)
            self.assertEqual(p["lyrics"], "[Instrumental]")
            self.assertIn("no vocals", p["prompt"].lower())
            self.assertIn("join", p)
            if idx < len(parts) - 1:
                self.assertIn("attacca", p["prompt"].lower())
                self.assertEqual(p["join"]["exit_to"], parts[idx + 1]["id"])
            if idx > 0:
                self.assertIn("attacca", p["prompt"].lower())
                self.assertEqual(p["join"]["entry_from"], parts[idx - 1]["id"])

        with tempfile.TemporaryDirectory() as td:
            summary_json = Path(td) / "summary.json"
            rc = gen.main([
                "--config", str(cfg_path),
                "--output-dir", str(Path(td) / "out"),
                "--part", "01_devyat_vechera_Bb",
                "--summary-json", str(summary_json),
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            res = json.loads(summary_json.read_text(encoding="utf-8"))
            self.assertTrue(res["ok"])
            self.assertTrue(res["dry_run"])
            plan = res["plan"]
            self.assertEqual(plan["mode"], "suite")
            self.assertEqual(plan["total_parts"], 7)
            self.assertEqual(plan["total_duration_s"], 588.0)
            self.assertEqual(plan["selected_parts"], ["01_devyat_vechera_Bb"])
            self.assertEqual(plan["target_sample_rate"], 48000)
            self.assertEqual(plan["target_channels"], 2)
            self.assertEqual(plan["target_rms_dbfs"], -18.0)
            self.assertEqual(plan["bitrate_kbps"], 192)
            self.assertTrue(plan["parts"][0]["wav_path"].endswith("parts/01_devyat_vechera_Bb.wav"))
            self.assertTrue(plan["parts"][0]["mp3_path"].endswith("parts/01_devyat_vechera_Bb.mp3"))
            self.assertTrue(plan["parts"][0]["instrumental"])
            self.assertEqual(plan["parts"][0]["lyrics"], "[Instrumental]")
            self.assertEqual(plan["parts"][0]["vocal_language"], "unknown")

    def test_assemble_suite_wav_equal_power_crossfade_and_loudness_match(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p1 = d / "p1.wav"
            p2 = d / "p2.wav"
            out_wav = d / "suite.wav"
            # Two parts at intentionally different raw amplitudes (0.05 vs 0.6)
            _write_sine_wav(p1, duration_s=1.0, freq_hz=220.0, amp=0.05, sr=8000, ch=2)
            _write_sine_wav(p2, duration_s=1.0, freq_hz=330.0, amp=0.60, sr=8000, ch=2)

            info = gen.assemble_suite_wav(
                [p1, p2],
                out_wav,
                crossfade_s=0.25,
                target_rms_dbfs=-18.0,
                target_peak_dbfs=-1.0,
                target_sample_rate=8000,
                target_channels=2,
            )
            self.assertTrue(out_wav.is_file())
            self.assertEqual(info["parts_count"], 2)
            self.assertAlmostEqual(info["duration_s"], 1.75, places=2)
            self.assertLessEqual(info["peak_dbfs"], -0.95)
            # Both normalized to -18 dBFS RMS -> assembled RMS should be close to -18 dBFS
            self.assertAlmostEqual(info["rms_dbfs"], -18.0, delta=1.5)

    def test_ci_requests_queued_part_consistent_and_music_step_args(self):
        gen_req = json.loads((ROOT / "ci" / "requests" / "music_generation.json").read_text(encoding="utf-8"))
        send_req = json.loads((ROOT / "ci" / "requests" / "music_send.json").read_text(encoding="utf-8"))

        cfg_path = ROOT / gen_req["config"]
        self.assertTrue(cfg_path.is_file())
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(gen_req["bitrate_kbps"], 192)

        if cfg.get("runner") == "native_cover_test":
            self.assertIn(cfg["task_type"], ("cover", "text2music"))
            self.assertTrue(send_req["audio"].endswith(cfg["output_mp3_name"]))
            if cfg["task_type"] == "text2music":
                self.assertGreater(float(cfg["clip_duration_s"]), 0.0)
                self.assertEqual(send_req["duration_s"], int(round(float(cfg["clip_duration_s"]))))
            elif cfg.get("full_source"):
                self.assertLessEqual(float(cfg.get("clip_duration_s") or 0), 0.0)
                self.assertGreater(int(send_req["duration_s"]), 10)
            else:
                self.assertEqual(float(cfg["clip_duration_s"]), 10.0)
                self.assertEqual(send_req["duration_s"], int(round(float(cfg["clip_duration_s"]))))
        elif gen_req.get("assemble_only"):
            self.assertEqual(gen_req["config"], "music/tot_kto_ostalsya.json")
            self.assertTrue(send_req["audio"].endswith(".mp3"))
        else:
            self.assertEqual(gen_req["config"], "music/tot_kto_ostalsya.json")
            parts = {p["id"]: p for p in cfg["parts"]}
            part_ids = [x.strip() for x in str(gen_req["part"]).split(",") if x.strip()]
            self.assertTrue(part_ids)
            for pid in part_ids:
                self.assertIn(pid, parts)
            sent = [pid for pid in part_ids if send_req["audio"].endswith(f"parts/{pid}.mp3")]
            self.assertEqual(len(sent), 1)
            self.assertEqual(send_req["duration_s"], parts[sent[0]]["audio_duration"])

        captured = {}

        def fake_run(name, cmd, timeout, **kwargs):
            captured["name"] = name
            captured["cmd"] = cmd
            captured["timeout"] = timeout
            return {"name": name, "ok": True, "exit_code": 0}

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(run_exp, "run", side_effect=fake_run):
                rec = run_exp.music_step("python3", Path(td), 300, gen_req)
        self.assertTrue(rec["ok"])
        self.assertTrue(rec["advisory"])
        self.assertIn("--config", captured["cmd"])
        self.assertIn(gen_req["config"], captured["cmd"])
        self.assertIn("--bitrate-kbps", captured["cmd"])
        self.assertIn("192", captured["cmd"])
        if gen_req.get("force"):
            self.assertIn("--force", captured["cmd"])

    def test_native_cover_test_cut_wav_clip_and_dry_run(self):
        import music.ace_step_cover_test as cover_test

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "part01.wav"
            dst = Path(td) / "clip10s.wav"
            _write_sine_wav(src, duration_s=1.5, freq_hz=440.0, sr=8000, ch=2)
            info = cover_test.cut_wav_clip(src, dst, start_s=0.0, duration_s=0.5)
            self.assertTrue(dst.is_file())
            self.assertAlmostEqual(info["duration_s"], 0.5, places=2)
            self.assertEqual(info["sample_rate"], 8000)
            self.assertEqual(info["channels"], 2)
            self.assertFalse(info["is_silent"])

            summary_json = Path(td) / "summary.json"
            rc = cover_test.main([
                "--config", str(ROOT / "music" / "tot_kto_ostalsya_cover_test.json"),
                "--output-dir", str(Path(td) / "out"),
                "--summary-json", str(summary_json),
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            s = json.loads(summary_json.read_text(encoding="utf-8"))
            self.assertTrue(s["ok"])
            self.assertTrue(s["dry_run"])


    def test_ensure_weight_norm_default_dim_patches_inplace(self):
        import sys
        import types

        def fake_weight_norm_interface(x, y, dim):
            return (x, y, dim)

        class _FakeOp:
            default = "op_default"

        fake_op = _FakeOp()
        fake_torch = types.ModuleType("torch")
        fake_torch.ops = types.SimpleNamespace(aten=types.SimpleNamespace(_weight_norm_interface=fake_op))
        fake_decomp = types.ModuleType("torch._decomp")
        fake_decomp.decomposition_table = {}
        fake_decomp.meta_table = {"op_default": fake_weight_norm_interface}
        fake_decomps = types.ModuleType("torch._decomp.decompositions")
        fake_decomps._weight_norm_interface = fake_weight_norm_interface
        fake_decomp.decompositions = fake_decomps
        fake_torch._decomp = fake_decomp

        with mock.patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "torch._decomp": fake_decomp,
                "torch._decomp.decompositions": fake_decomps,
            },
        ):
            gen._ensure_weight_norm_default_dim(fake_torch)

        # Already-bound direct reference must now accept 2 args with dim defaulting to 0.
        self.assertEqual(fake_weight_norm_interface("v", "g"), ("v", "g", 0))
        self.assertEqual(fake_weight_norm_interface("v", "g", 1), ("v", "g", 1))

    def test_ensure_sdpa_enable_gqa_wraps_builtin_without_signature(self):
        import types

        calls = []

        class _FakeTensor:
            def __init__(self, shape):
                self.shape = shape

            def dim(self):
                return len(self.shape)

            def repeat_interleave(self, rep, dim=-3):
                s = list(self.shape)
                s[dim] *= rep
                return _FakeTensor(tuple(s))

        def raw_sdpa(q, k, v, *args, **kwargs):
            calls.append((q.shape, k.shape, v.shape, kwargs))
            return "ok"

        fake_functional = types.SimpleNamespace(scaled_dot_product_attention=raw_sdpa)
        fake_torch = types.SimpleNamespace(nn=types.SimpleNamespace(functional=fake_functional))

        with mock.patch("inspect.signature", side_effect=ValueError("no signature found for builtin")):
            gen._ensure_sdpa_enable_gqa(fake_torch)

        wrapped = fake_functional.scaled_dot_product_attention
        self.assertTrue(getattr(wrapped, "_a2179_gqa_compat", False))
        res = wrapped(
            _FakeTensor((1, 16, 4, 8)),
            _FakeTensor((1, 8, 4, 8)),
            _FakeTensor((1, 8, 4, 8)),
            enable_gqa=False,
        )
        self.assertEqual(res, "ok")
        self.assertEqual(calls[0][0], (1, 16, 4, 8))
        self.assertEqual(calls[0][1], (1, 16, 4, 8))
        self.assertEqual(calls[0][2], (1, 16, 4, 8))
        self.assertNotIn("enable_gqa", calls[0][3])


if __name__ == "__main__":
    unittest.main()
