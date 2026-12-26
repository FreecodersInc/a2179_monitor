#!/usr/bin/env python3
"""Send an already generated image to the repo's Telegram alert bot (TG_BOT_TOKEN / TG_CHAT_ID).

No generation here: if the file is missing the step fails cleanly.
The PNG goes as sendPhoto, and as sendDocument if Telegram refuses the photo.
The token is never printed or written to the summary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
import urllib.error
import urllib.request
from pathlib import Path

TG_MAX_BYTES = 10 * 1024 * 1024


def _multipart(fields: dict, file_field: str, path: Path, mime: str) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    chunks: list[bytes] = []
    for key, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
        chunks.append(str(value).encode("utf-8"))
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}\r\n".encode())
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{path.name}"\r\n'.encode()
    )
    chunks.append(f"Content-Type: {mime}\r\n\r\n".encode())
    chunks.append(path.read_bytes())
    chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), boundary


def send(path: Path, token: str, chat: str, caption: str, dry_run: bool = False) -> dict:
    res = {"method": None, "ok": False, "status": None, "attempts": []}
    if dry_run:
        res.update(method="dry_run", ok=True)
        return res
    base = f"https://api.telegram.org/bot{token}/"
    for method, field in (("sendPhoto", "photo"), ("sendDocument", "document")):
        body, boundary = _multipart({"chat_id": chat, "caption": caption[:1000]}, field, path, "image/png")
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    base + method,
                    data=body,
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=300) as resp:
                    status = resp.status
                res["attempts"].append({"method": method, "status": status})
                if status == 200:
                    res.update(method=method, ok=True, status=200)
                    return res
                if status != 429 and status < 500:
                    break
            except urllib.error.HTTPError as e:
                res["attempts"].append({"method": method, "status": e.code})
                if e.code != 429 and e.code < 500:
                    break
            except Exception as e:
                res["attempts"].append({"method": method, "error": type(e).__name__})
            time.sleep(2 * (attempt + 1))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Path to the PNG.")
    ap.add_argument("--caption", default="")
    ap.add_argument("--summary-json")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    path = Path(os.path.expanduser(a.image))
    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ok": False}
    token = os.environ.get("TG_BOT_TOKEN", "").strip()
    chat = os.environ.get("TG_CHAT_ID", "").strip()
    if not path.is_file():
        out["error"] = f"image missing: {path}"
    elif path.stat().st_size > TG_MAX_BYTES:
        out["error"] = f"image over Telegram photo limit: {path.stat().st_size}"
    elif not a.dry_run and not (token and chat):
        out["error"] = "TG_BOT_TOKEN / TG_CHAT_ID absent"
    else:
        out["artifact"] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        out["telegram"] = send(path, token, chat, a.caption, dry_run=a.dry_run)
        out["ok"] = bool(out["telegram"]["ok"])
    if a.summary_json:
        dest = Path(os.path.expanduser(a.summary_json))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
