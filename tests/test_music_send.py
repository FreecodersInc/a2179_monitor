import json
import tempfile
import unittest
import wave
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "music"))
import send_tg_audio as s  # noqa: E402


class R:
    def __init__(self, code):
        self.status_code = code


def mkwav(d):
    p = Path(d) / "t.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(48000)
        w.writeframes(b"\0\0\0\0" * 4800)
    return p


class TestSend(unittest.TestCase):
    def test_send_audio_ok(self):
        calls = []
        def post(url, data, files, timeout):
            calls.append((url, data, list(files)))
            return R(200)
        with tempfile.TemporaryDirectory() as d:
            res = s.send(mkwav(d), "TOK", "42", "cap", "title", post=post)
        self.assertTrue(res["ok"]); self.assertEqual(res["method"], "sendAudio")
        self.assertTrue(calls[0][0].endswith("/sendAudio")); self.assertEqual(calls[0][2], ["audio"])
        self.assertNotIn("TOK", json.dumps(res))

    def test_fallback_document(self):
        def post(url, data, files, timeout):
            return R(400) if url.endswith("sendAudio") else R(200)
        with tempfile.TemporaryDirectory() as d:
            res = s.send(mkwav(d), "T", "1", "", "t", post=post)
        self.assertEqual(res["method"], "sendDocument")

    def test_info_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            i = s.wav_info(mkwav(d))
            self.assertEqual((i["sample_rate"], i["channels"], i["duration_s"]), (48000, 2, 0.1))
            self.assertEqual(s.main(["--wav", str(Path(d) / "none.wav"), "--dry-run"]), 1)
            self.assertEqual(s.main(["--wav", str(Path(d) / "t.wav"), "--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
