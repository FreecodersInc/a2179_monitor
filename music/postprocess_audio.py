#!/usr/bin/env python3
"""Separate dry post-processing step for any model's audio output.

Takes a WAV or MP3 produced by any generator and runs the same dry ffmpeg chain
that the native ACE-Step cover used: low cut, EQ, compression, light saturation,
limiter, no reverb. Writes a new WAV and MP3. Never overwrites the input.

Stdlib only, plus ffmpeg on PATH. If ffmpeg is missing or the chain fails, the
plain input is copied to the output names so the next step still has audio.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_FILTERS = (
    "highpass=f=35,"
    "equalizer=f=90:t=q:w=0.9:g=2.5,"
    "equalizer=f=350:t=q:w=1.0:g=-1.5,"
    "equalizer=f=3500:t=q:w=1.0:g=2,"
    "acompressor=threshold=-18dB:ratio=4:attack=5:release=90:makeup=3,"
    "asoftclip=type=tanh,"
    "alimiter=limit=0.89:attack=3:release=50"
)


def expand(raw: str) -> Path:
    return Path(raw).expanduser()


def encode_mp3(ffmpeg: str, wav_path: Path, mp3_path: Path, bitrate_kbps: int) -> dict:
    tmp = mp3_path.with_suffix(".tmp.mp3")
    proc = subprocess.run(
        [ffmpeg, "-y", "-i", str(wav_path), "-vn", "-c:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k", str(tmp)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=900,
    )
    ok = proc.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0
    if ok:
        tmp.replace(mp3_path)
    elif tmp.exists():
        tmp.unlink()
    return {
        "ok": ok,
        "path": str(mp3_path) if ok else None,
        "exit_code": proc.returncode,
        "error": None if ok else proc.stderr.decode("utf-8", "replace")[-1500:],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dry ffmpeg post chain as a separate pipeline step.")
    ap.add_argument("--input", required=True, help="Input WAV or MP3 from any model.")
    ap.add_argument("--output-dir", required=True, help="Directory for the processed WAV and MP3.")
    ap.add_argument("--stem", default=None, help="Output basename without extension. Default: <input stem>_post.")
    ap.add_argument("--filters", default=DEFAULT_FILTERS, help="ffmpeg -af chain. Default: the dry cover chain.")
    ap.add_argument("--bitrate-kbps", type=int, default=192)
    ap.add_argument("--summary-json", default=None)
    args = ap.parse_args(argv)

    src = expand(args.input)
    out_dir = expand(args.output_dir)
    summary: dict = {
        "ok": False,
        "input": str(src),
        "filters": args.filters,
        "post_ok": False,
        "fallback_plain": False,
    }

    def finish(code: int) -> int:
        if args.summary_json:
            dest = expand(args.summary_json)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return code

    if not src.is_file() or src.stat().st_size == 0:
        summary["error"] = f"input missing or empty: {src}"
        return finish(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.stem or (src.stem + "_post")
    out_wav = out_dir / f"{stem}.wav"
    out_mp3 = out_dir / f"{stem}.mp3"
    if out_wav.resolve() == src.resolve() or out_mp3.resolve() == src.resolve():
        summary["error"] = "refusing to overwrite the input"
        return finish(1)

    ffmpeg = shutil.which("ffmpeg")
    post_error = None
    if not ffmpeg:
        post_error = "ffmpeg is not on PATH"
    else:
        tmp_post = out_dir / f"{stem}.post.tmp.wav"
        try:
            proc = subprocess.run(
                [ffmpeg, "-y", "-i", str(src), "-af", args.filters, "-c:a", "pcm_s16le", str(tmp_post)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=900,
            )
            if proc.returncode != 0 or not tmp_post.is_file() or tmp_post.stat().st_size == 0:
                post_error = f"rc={proc.returncode}: {proc.stderr.decode('utf-8', 'replace')[-1500:]}"
            else:
                tmp_post.replace(out_wav)
                summary["post_ok"] = True
        except Exception as exc:
            post_error = f"{type(exc).__name__}: {exc}"
        if tmp_post.exists():
            tmp_post.unlink()

    if not summary["post_ok"]:
        summary["post_error"] = post_error
        summary["fallback_plain"] = True
        if ffmpeg:
            tmp_plain = out_dir / f"{stem}.plain.tmp.wav"
            proc = subprocess.run(
                [ffmpeg, "-y", "-i", str(src), "-c:a", "pcm_s16le", str(tmp_plain)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=900,
            )
            if proc.returncode == 0 and tmp_plain.is_file() and tmp_plain.stat().st_size > 0:
                tmp_plain.replace(out_wav)
            elif tmp_plain.exists():
                tmp_plain.unlink()
        if not out_wav.is_file() and src.suffix.lower() == ".wav":
            shutil.copyfile(src, out_wav)
        print(f"[postprocess] chain skipped, delivering plain input: {post_error}", flush=True)

    if not out_wav.is_file() or out_wav.stat().st_size == 0:
        summary["error"] = "no output wav"
        return finish(1)

    summary["output_wav"] = str(out_wav)
    if ffmpeg:
        summary["output_mp3"] = encode_mp3(ffmpeg, out_wav, out_mp3, args.bitrate_kbps)
    else:
        summary["output_mp3"] = {"ok": False, "error": "ffmpeg is not on PATH"}

    mp3_ok = bool(summary["output_mp3"].get("ok"))
    summary["ok"] = mp3_ok or out_wav.is_file()
    return finish(0 if summary["ok"] else 1)


if __name__ == "__main__":
    sys.exit(main())
