import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "music"))
import send_tg_audio as s  # noqa: E402


class R:
    def __init__(self, code):
        self.status_code = code


def mkwav(d, name="t.wav"):
    p = Path(d) / name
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
            res = s.send(mkwav(d), "TOK", "42", "cap", "title", post=post, duration_s=127.0)
        self.assertTrue(res["ok"]); self.assertEqual(res["method"], "sendAudio")
        self.assertTrue(calls[0][0].endswith("/sendAudio")); self.assertEqual(calls[0][2], ["audio"])
        self.assertEqual(calls[0][1]["duration"], 127)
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

    def test_oversized_wav_triggers_transcode(self):
        with tempfile.TemporaryDirectory() as d:
            wav = mkwav(d, "big_suite.wav")
            fake_mp3 = Path(d) / "big_suite.mp3"
            fake_mp3.write_bytes(b"ID3" + b"\0" * 1024)
            with mock.patch.object(s, "TG_MAX_BYTES", 100), \
                 mock.patch.object(s, "transcode_for_telegram", return_value=(fake_mp3, {"ok": True, "tool": "ffmpeg_mp3", "format": "mp3", "size_bytes": 1027})), \
                 mock.patch.object(s, "send", return_value={"method": "sendAudio", "ok": True, "status": 200, "attempts": []}) as m_send, \
                 mock.patch.dict("os.environ", {"TG_BOT_TOKEN": "TOK", "TG_CHAT_ID": "42"}):
                summary = Path(d) / "summary.json"
                rc = s.main(["--wav", str(wav), "--title", "Suite", "--summary-json", str(summary)])
            self.assertEqual(rc, 0)
            self.assertEqual(m_send.call_args[0][0], fake_mp3)
            data = json.loads(summary.read_text(encoding="utf-8"))
            self.assertTrue(data["ok"])
            self.assertEqual(data["transcode"]["format"], "mp3")



    def test_send_existing_mp3_direct_no_transcode(self):
        with tempfile.TemporaryDirectory() as d:
            mp3 = Path(d) / "suite.mp3"
            mp3.write_bytes(b"ID3" + b"\x00" * 1024)
            seen = {}

            def fake_post(url, data=None, files=None, timeout=None):
                seen.update(url=url, data=data, files_keys=list(files.keys()), mime=files["audio"][2])
                return R(200)

            res = s.send(mp3, "tok", "123", "cap", "Full Suite", post=fake_post, duration_s=588)
            self.assertTrue(res["ok"])
            self.assertEqual(res["method"], "sendAudio")
            self.assertEqual(seen["mime"], "audio/mpeg")
            self.assertEqual(seen["data"]["duration"], 588)


if __name__ == "__main__":
    unittest.main()
