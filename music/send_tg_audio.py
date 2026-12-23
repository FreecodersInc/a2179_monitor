"""Send an already generated music audio file to the repo's Telegram alert bot (TG_BOT_TOKEN / TG_CHAT_ID).

No generation here: if the file is missing the step fails cleanly. Files up to 50 MB (MP3, WAV,
M4A, OGG) go directly as sendAudio (fallback sendDocument) without re-transcoding. If an audio
file exceeds Telegram's 50 MB Bot API limit (or --compress is passed), it is automatically
transcoded to MP3/M4A/OGG (192 kbps via ffmpeg or macOS built-in afconvert) so it fits under 50 MB.
The token is never printed or written to the summary.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

TG_MAX_BYTES = 50 * 1024 * 1024

MIME_BY_EXT = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
}


def wav_info(path: Path) -> dict:
    info = {"path": str(path), "size_bytes": path.stat().st_size, "format": path.suffix.lstrip(".").lower()}
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as w:
                n, sr = w.getnframes(), w.getframerate()
                info.update(sample_rate=sr, channels=w.getnchannels(), duration_s=round(n / sr, 3) if sr else None)
        except Exception as e:
            info["wav_error"] = type(e).__name__
    else:
        meta_path = path.parent / "metadata.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                art = meta.get("artifact") or {}
                if art.get("duration_s") is not None:
                    info["duration_s"] = art["duration_s"]
                if art.get("sample_rate") is not None:
                    info["sample_rate"] = art["sample_rate"]
                if art.get("channels") is not None:
                    info["channels"] = art["channels"]
            except Exception:
                pass
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    info["sha256"] = h.hexdigest()
    return info


def transcode_for_telegram(src: Path, work_dir: Path, bitrate_kbps: int = 192) -> tuple[Path | None, dict]:
    """Transcode an oversized audio file into a Telegram-friendly compressed file (<50 MB).

    Tries ffmpeg (MP3 -> OGG Opus) and macOS built-in afconvert (M4A AAC).
    Returns (output_path_or_None, metadata_dict).
    """
    attempts = []
    stem = src.stem
    ffmpeg = shutil.which("ffmpeg")
    afconvert = shutil.which("afconvert")

    candidates = []
    if ffmpeg:
        candidates.append((
            "ffmpeg_mp3",
            work_dir / f"{stem}.mp3",
            [ffmpeg, "-y", "-i", str(src), "-vn", "-c:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k", str(work_dir / f"{stem}.mp3")],
        ))
        candidates.append((
            "ffmpeg_ogg",
            work_dir / f"{stem}.ogg",
            [ffmpeg, "-y", "-i", str(src), "-vn", "-c:a", "libopus", "-b:a", f"{min(bitrate_kbps, 160)}k", str(work_dir / f"{stem}.ogg")],
        ))
    if afconvert:
        candidates.append((
            "afconvert_m4a",
            work_dir / f"{stem}.m4a",
            [afconvert, "-f", "m4af", "-d", "aac", "-b", str(bitrate_kbps * 1000), str(src), str(work_dir / f"{stem}.m4a")],
        ))

    for tool_name, dst, cmd in candidates:
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
            ok = proc.returncode == 0 and dst.is_file() and dst.stat().st_size > 0
            size = dst.stat().st_size if dst.is_file() else 0
            attempts.append({"tool": tool_name, "exit_code": proc.returncode, "size_bytes": size})
            if ok and size <= TG_MAX_BYTES:
                return dst, {"ok": True, "tool": tool_name, "format": dst.suffix.lstrip("."), "size_bytes": size, "attempts": attempts}
        except Exception as e:
            attempts.append({"tool": tool_name, "error": type(e).__name__})

    return None, {"ok": False, "attempts": attempts}


def send(path: Path, token: str, chat: str, caption: str, title: str, post=None, dry_run=False, duration_s=None) -> dict:
    if post is None:
        import requests
        post = requests.post
    res = {"method": None, "ok": False, "status": None, "attempts": []}
    if dry_run:
        res.update(method="dry_run", ok=True)
        return res
    mime = MIME_BY_EXT.get(path.suffix.lower(), "application/octet-stream")
    base = f"https://api.telegram.org/bot{token}/"
    for method, field in (("sendAudio", "audio"), ("sendDocument", "document")):
        data = {"chat_id": chat, "caption": caption[:1000]}
        if method == "sendAudio":
            data.update(title=title, performer="ACE-Step v1.5")
            if duration_s is not None:
                data["duration"] = int(round(float(duration_s)))
        for attempt in range(3):
            try:
                with open(path, "rb") as f:
                    r = post(base + method, data=data, files={field: (path.name, f, mime)}, timeout=300)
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
    ap.add_argument("--wav", "--audio", dest="wav", required=True, help="Path to MP3/WAV/M4A/OGG audio file.")
    ap.add_argument("--caption", default="")
    ap.add_argument("--title", default="track")
    ap.add_argument("--duration-s", type=float, default=None, help="Optional duration in seconds for Telegram metadata.")
    ap.add_argument("--summary-json")
    ap.add_argument("--compress", action="store_true", help="Force MP3/M4A/OGG transcoding before sending.")
    ap.add_argument("--bitrate-kbps", type=int, default=192, help="Bitrate when transcoding oversized files.")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    path = Path(os.path.expanduser(a.wav))
    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ok": False}
    token, chat = os.environ.get("TG_BOT_TOKEN", "").strip(), os.environ.get("TG_CHAT_ID", "").strip()
    if not path.is_file() and path.suffix.lower() == ".mp3" and path.with_suffix(".wav").is_file():
        out["fallback_from"] = str(path)
        path = path.with_suffix(".wav")
    if not path.is_file():
        out["error"] = f"audio missing: {path}"
    elif not a.dry_run and not (token and chat):
        out["error"] = "TG_BOT_TOKEN / TG_CHAT_ID absent"
    else:
        out["artifact"] = wav_info(path)
        duration_s = a.duration_s if a.duration_s is not None else out["artifact"].get("duration_s")
        send_path = path
        tmp_dir_obj = None
        try:
            need_compress = a.compress or out["artifact"]["size_bytes"] > TG_MAX_BYTES
            if need_compress:
                if a.dry_run and out["artifact"]["size_bytes"] > TG_MAX_BYTES:
                    out["transcode"] = {"ok": True, "dry_run": True, "reason": "audio over 50 MB Bot API limit"}
                else:
                    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="tg_audio_")
                    encoded, tinfo = transcode_for_telegram(path, Path(tmp_dir_obj.name), bitrate_kbps=a.bitrate_kbps)
                    out["transcode"] = tinfo
                    if encoded is None:
                        out["error"] = "audio over 50 MB Bot API limit and transcoding failed (no ffmpeg/afconvert)"
                    else:
                        send_path = encoded
            if "error" not in out:
                out["telegram"] = send(
                    send_path,
                    token,
                    chat,
                    a.caption,
                    a.title,
                    dry_run=a.dry_run,
                    duration_s=duration_s,
                )
                out["ok"] = out["telegram"]["ok"]
        finally:
            if tmp_dir_obj is not None:
                tmp_dir_obj.cleanup()
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if a.summary_json:
        p = Path(a.summary_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
