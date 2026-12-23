"""Send an already generated music wav to the repo's Telegram alert bot (TG_BOT_TOKEN / TG_CHAT_ID).

No generation here: if the file is missing the step fails cleanly. Files up to 50 MB go as
sendAudio (fallback sendDocument); bigger files are refused (Bot API upload limit).
The token is never printed or written to the summary.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import wave
from pathlib import Path

TG_MAX_BYTES = 50 * 1024 * 1024


def wav_info(path: Path) -> dict:
    info = {"path": str(path), "size_bytes": path.stat().st_size}
    try:
        with wave.open(str(path), "rb") as w:
            n, sr = w.getnframes(), w.getframerate()
            info.update(sample_rate=sr, channels=w.getnchannels(), duration_s=round(n / sr, 3) if sr else None)
    except Exception as e:
        info["wav_error"] = type(e).__name__
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    info["sha256"] = h.hexdigest()
    return info


def send(path: Path, token: str, chat: str, caption: str, title: str, post=None, dry_run=False) -> dict:
    if post is None:
        import requests
        post = requests.post
    res = {"method": None, "ok": False, "status": None, "attempts": []}
    if dry_run:
        res.update(method="dry_run", ok=True)
        return res
    base = f"https://api.telegram.org/bot{token}/"
    for method, field in (("sendAudio", "audio"), ("sendDocument", "document")):
        data = {"chat_id": chat, "caption": caption[:1000]}
        if method == "sendAudio":
            data.update(title=title, performer="ACE-Step v1.5")
        for attempt in range(3):
            try:
                with open(path, "rb") as f:
                    r = post(base + method, data=data, files={field: (path.name, f, "audio/wav")}, timeout=300)
                res["attempts"].append({"method": method, "status": r.status_code})
                if r.status_code == 200:
                    res.update(method=method, ok=True, status=200)
                    return res
                res["status"] = r.status_code
                if r.status_code != 429 and r.status_code < 500:
                    break
            except Exception as e:
                res["attempts"].append({"method": method, "error": type(e).__name__})
            time.sleep(2 * (attempt + 1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--caption", default="")
    ap.add_argument("--title", default="track")
    ap.add_argument("--summary-json")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    path = Path(os.path.expanduser(a.wav))
    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ok": False}
    token, chat = os.environ.get("TG_BOT_TOKEN", "").strip(), os.environ.get("TG_CHAT_ID", "").strip()
    if not path.is_file():
        out["error"] = f"wav missing: {path}"
    elif not a.dry_run and not (token and chat):
        out["error"] = "TG_BOT_TOKEN / TG_CHAT_ID absent"
    else:
        out["artifact"] = wav_info(path)
        if out["artifact"]["size_bytes"] > TG_MAX_BYTES:
            out["error"] = "wav over 50 MB Bot API limit"
        else:
            out["telegram"] = send(path, token, chat, a.caption, a.title, dry_run=a.dry_run)
            out["ok"] = out["telegram"]["ok"]
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if a.summary_json:
        p = Path(a.summary_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
