#!/usr/bin/env python3
"""Isolated native ACE-Step 1.5 cover smoke test (10 s clip) for Intel Mac Air CPU.

Runs in its own venv (.venv-acestep-native), never touches the working diffusers
text2music setup (.venv-music). Cuts a short clip from Part 1, runs native
ACE-Step 1.5 `cover` mode on CPU, measures wall-clock timings for every stage,
and encodes an MP3 copy if inference succeeds.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
import types
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _wav_stats(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        frames = w.getnframes()
        raw = w.readframes(frames)
    dur = round(frames / float(sr), 3) if sr > 0 else 0.0
    stats: dict[str, Any] = {
        "sample_rate": sr,
        "channels": ch,
        "sampwidth": sw,
        "frames": frames,
        "duration_s": dur,
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }
    if sw == 2 and frames > 0:
        samples = array.array("h")
        samples.frombytes(raw)
        if sys.byteorder != "little":
            samples.byteswap()
        n = len(samples)
        peak = max(abs(x) for x in samples) / 32768.0
        rms = math.sqrt(sum((x / 32768.0) ** 2 for x in samples) / float(max(n, 1)))
        stats["peak"] = round(peak, 6)
        stats["peak_dbfs"] = round(20.0 * math.log10(max(peak, 1e-12)), 2)
        stats["rms"] = round(rms, 6)
        stats["rms_dbfs"] = round(20.0 * math.log10(max(rms, 1e-12)), 2)
        stats["is_silent"] = peak < 1e-4
    return stats


def cut_wav_clip(src_wav: Path, dst_wav: Path, start_s: float, duration_s: float) -> dict[str, Any]:
    """Cut [start_s, start_s + duration_s] from a PCM WAV using stdlib wave."""
    if not src_wav.is_file():
        raise FileNotFoundError(f"Source WAV not found: {src_wav}")
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(src_wav), "rb") as r:
        ch = r.getnchannels()
        sw = r.getsampwidth()
        sr = r.getframerate()
        total_frames = r.getnframes()
        start_frame = max(0, min(total_frames, int(round(start_s * sr))))
        want_frames = max(1, int(round(duration_s * sr)))
        avail_frames = max(0, total_frames - start_frame)
        read_frames = min(want_frames, avail_frames)
        if read_frames <= 0:
            raise ValueError(f"Clip range [{start_s}, {start_s + duration_s}]s outside source WAV ({total_frames / sr:.2f}s)")
        r.setpos(start_frame)
        raw = r.readframes(read_frames)
    tmp = dst_wav.with_suffix(".tmp.wav")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(sw)
        w.setframerate(sr)
        w.writeframes(raw)
    tmp.replace(dst_wav)
    info = _wav_stats(dst_wav)
    info["source_path"] = str(src_wav)
    info["source_duration_s"] = round(total_frames / float(sr), 3) if sr > 0 else 0.0
    info["path"] = str(dst_wav)
    return info


def _ensure_torch_compat(torch_mod: Any) -> None:
    """Shim torch>=2.4 attributes for diffusers/transformers/acestep on torch==2.2.2 (macOS x86_64)."""
    if not hasattr(torch_mod, "xpu"):
        torch_mod.xpu = types.SimpleNamespace(
            is_available=lambda: False,
            empty_cache=lambda: None,
            device_count=lambda: 0,
            manual_seed=lambda _seed: None,
            manual_seed_all=lambda _seed: None,
            synchronize=lambda _device=None: None,
            reset_peak_memory_stats=lambda _device=None: None,
            max_memory_allocated=lambda _device=None: 0,
            memory_allocated=lambda _device=None: 0,
            current_device=lambda: 0,
        )
    if hasattr(torch_mod, "backends") and not hasattr(torch_mod.backends, "xpu"):
        class _XPUBackendStub:
            @staticmethod
            def is_available() -> bool:
                return False
        torch_mod.backends.xpu = _XPUBackendStub()

    dist = getattr(torch_mod, "distributed", None)
    if dist is not None and not hasattr(dist, "device_mesh"):
        try:
            import importlib
            dist.device_mesh = importlib.import_module("torch.distributed.device_mesh")
        except Exception:
            mod = types.ModuleType("torch.distributed.device_mesh")
            class DeviceMesh:
                pass
            def init_device_mesh(*args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("torch.distributed.device_mesh is unavailable in this torch build")
            mod.DeviceMesh = DeviceMesh
            mod.init_device_mesh = init_device_mesh
            sys.modules["torch.distributed.device_mesh"] = mod
            dist.device_mesh = mod

    # Restore aten._weight_norm_interface default dim=0 on torch 2.2.2 meta device
    try:
        import torch._decomp as decomp_mod
        import torch._decomp.decompositions as decomps
        seen: set[int] = set()
        candidates: list[Any] = [getattr(decomps, "_weight_norm_interface", None)]
        op = getattr(getattr(getattr(torch_mod, "ops", None), "aten", None), "_weight_norm_interface", None)
        if op is not None:
            for table_name in ("decomposition_table", "meta_table"):
                for mod in (decomp_mod, decomps):
                    table = getattr(mod, table_name, None) or {}
                    for key in (op, getattr(op, "default", None)):
                        if key is not None and key in table:
                            candidates.append(table[key])
        for fn in candidates:
            while fn is not None and id(fn) not in seen:
                seen.add(id(fn))
                code = getattr(fn, "__code__", None)
                if code is not None and code.co_argcount == 3 and not getattr(fn, "__defaults__", None):
                    if code.co_varnames[2] == "dim":
                        fn.__defaults__ = (0,)
                fn = getattr(fn, "__wrapped__", None)
    except Exception:
        pass

    # Wrap SDPA to drop enable_gqa and repeat K/V heads on torch 2.2.2
    functional = getattr(getattr(torch_mod, "nn", None), "functional", None)
    sdpa = getattr(functional, "scaled_dot_product_attention", None)
    if sdpa is not None and not getattr(sdpa, "_a2179_gqa_compat", False):
        import inspect
        need_wrap = True
        try:
            if "enable_gqa" in inspect.signature(sdpa).parameters:
                need_wrap = False
        except (TypeError, ValueError):
            need_wrap = True
        if need_wrap:
            def _sdpa_compat(query: Any, key: Any, value: Any, *args: Any, enable_gqa: bool = False, **kwargs: Any) -> Any:
                if query.dim() >= 3 and key.dim() >= 3:
                    q_heads, kv_heads = int(query.shape[-3]), int(key.shape[-3])
                    if kv_heads != q_heads and kv_heads > 0 and q_heads % kv_heads == 0:
                        rep = q_heads // kv_heads
                        key = key.repeat_interleave(rep, dim=-3)
                        value = value.repeat_interleave(rep, dim=-3)
                    v_heads = int(value.shape[-3]) if value.dim() >= 3 else q_heads
                    if v_heads != q_heads and v_heads > 0 and q_heads % v_heads == 0:
                        value = value.repeat_interleave(q_heads // v_heads, dim=-3)
                return sdpa(query, key, value, *args, **kwargs)
            _sdpa_compat._a2179_gqa_compat = True  # type: ignore[attr-defined]
            functional.scaled_dot_product_attention = _sdpa_compat


def _encode_mp3(wav_path: Path, mp3_path: Path, bitrate_kbps: int = 192) -> dict[str, Any]:
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = mp3_path.with_suffix(".tmp.mp3")
    attempts: list[dict[str, Any]] = []
    encoder_used: str | None = None

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-y", "-i", str(wav_path), "-vn", "-c:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k", str(tmp_mp3)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        ok = proc.returncode == 0 and tmp_mp3.is_file() and tmp_mp3.stat().st_size > 0
        attempts.append({"encoder": "ffmpeg_libmp3lame", "exit_code": proc.returncode, "ok": ok})
        if ok:
            encoder_used = "ffmpeg_libmp3lame"

    if not encoder_used:
        lame = shutil.which("lame")
        if lame:
            cmd = [lame, "--silent", "-b", str(bitrate_kbps), str(wav_path), str(tmp_mp3)]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
            ok = proc.returncode == 0 and tmp_mp3.is_file() and tmp_mp3.stat().st_size > 0
            attempts.append({"encoder": "lame", "exit_code": proc.returncode, "ok": ok})
            if ok:
                encoder_used = "lame"

    if not encoder_used:
        try:
            import soundfile as sf
            data, sr = sf.read(str(wav_path), dtype="float32")
            sf.write(str(tmp_mp3), data, sr, format="MP3")
            ok = tmp_mp3.is_file() and tmp_mp3.stat().st_size > 0
            attempts.append({"encoder": "soundfile_mp3", "ok": ok})
            if ok:
                encoder_used = "soundfile_mp3"
        except Exception as exc:
            attempts.append({"encoder": "soundfile_mp3", "error": f"{type(exc).__name__}: {exc}"})

    if not encoder_used:
        raise RuntimeError(f"Failed to encode MP3 from {wav_path}: {attempts}")
    tmp_mp3.replace(mp3_path)
    return {
        "path": str(mp3_path),
        "encoder": encoder_used,
        "bitrate_kbps": bitrate_kbps,
        "size_bytes": mp3_path.stat().st_size,
        "sha256": _sha256(mp3_path),
    }


def _ensure_pcm16_wav(src_audio_path: Path, dst_wav: Path) -> dict[str, Any]:
    """Convert generated audio (WAV/FLAC) to standard PCM-16 WAV and compute stats."""
    import numpy as np
    import soundfile as sf
    data, sr = sf.read(str(src_audio_path), dtype="float32", always_2d=True)
    clipped = np.clip(data, -1.0, 1.0)
    pcm = (clipped * 32767.0).round().astype("<i2")
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_wav.with_suffix(".tmp.wav")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(int(pcm.shape[1]))
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    tmp.replace(dst_wav)
    info = _wav_stats(dst_wav)
    info["path"] = str(dst_wav)
    return info


def _write_summary(summary: dict[str, Any], paths: list[Path]) -> None:
    payload = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(payload, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Isolated native ACE-Step 1.5 cover smoke test")
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--summary-json", default=None)
    p.add_argument("--part", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--assemble-only", action="store_true")
    p.add_argument("--crossfade-s", type=float, default=None)
    p.add_argument("--bitrate-kbps", type=int, default=None)
    p.add_argument("--time-budget-s", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    t_script_start = time.monotonic()
    args = build_parser().parse_args(argv)
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    out_dir = Path(os.path.expanduser(args.output_dir or cfg.get("output_dir") or "~/.a2179_monitor/music/tot_kto_ostalsya_cover_test"))
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_paths = [out_dir / "summary.json"]
    if args.summary_json:
        summary_paths.append(Path(args.summary_json))

    venv_setup_s = float(os.environ.get("A2179_COVER_SETUP_S", "0") or 0.0)
    timings: dict[str, float] = {"venv_setup_s": round(venv_setup_s, 3)}
    summary: dict[str, Any] = {
        "ok": False,
        "runner": "native_cover_test",
        "id": cfg.get("id", cfg_path.stem),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "env": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "executable": sys.executable,
        },
        "timings_s": timings,
    }

    stage = "init"
    try:
        src_wav = Path(os.path.expanduser(str(cfg["source_wav"])))
        clip_start_s = float(cfg.get("clip_start_s", 0.0))
        # clip_duration_s <= 0 (or null with "full_source": true) means: take the whole source from clip_start_s.
        raw_clip = cfg.get("clip_duration_s", 10.0)
        full_source = bool(cfg.get("full_source", False)) or raw_clip is None or float(raw_clip) <= 0
        clip_dur_s = float(raw_clip) if raw_clip is not None else 0.0
        if full_source and src_wav.is_file():
            with wave.open(str(src_wav), "rb") as _w:
                _total_s = _w.getnframes() / float(_w.getframerate() or 1)
            clip_dur_s = max(0.001, _total_s - clip_start_s)
        elif full_source and not args.dry_run:
            raise FileNotFoundError(f"Source WAV not found: {src_wav}")
        clip_wav = out_dir / str(cfg.get("source_clip_name", "src_01_10s.wav"))

        if args.dry_run:
            summary["ok"] = True
            summary["dry_run"] = True
            summary["planned"] = {
                "source_wav": str(src_wav),
                "clip_wav": str(clip_wav),
                "clip_start_s": clip_start_s,
                "clip_duration_s": clip_dur_s,
                "full_source": full_source,
                "config_path": cfg.get("config_path", "acestep-v15-turbo"),
                "task_type": cfg.get("task_type", "cover"),
            }
            _write_summary(summary, summary_paths)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0

        # Stage 1: Cut 10 s clip from Part 1
        stage = "cut_clip"
        t0 = time.monotonic()
        clip_info = cut_wav_clip(src_wav, clip_wav, clip_start_s, clip_dur_s)
        timings["clip_cut_s"] = round(time.monotonic() - t0, 3)
        summary["source_clip"] = clip_info
        print(f"[acestep-native] cut {clip_info['duration_s']}s clip from {src_wav} in {timings['clip_cut_s']}s", flush=True)

        # Stage 2: Import torch + shims + native acestep
        stage = "import_packages"
        t0 = time.monotonic()
        import torch
        _ensure_torch_compat(torch)
        import torchaudio
        import diffusers
        import transformers
        from huggingface_hub import snapshot_download
        import acestep
        from acestep.handler import AceStepHandler
        from acestep.inference import GenerationConfig, GenerationParams, generate_music
        timings["import_s"] = round(time.monotonic() - t0, 3)
        summary["env"].update({
            "torch": torch.__version__,
            "torchaudio": torchaudio.__version__,
            "diffusers": diffusers.__version__,
            "transformers": transformers.__version__,
            "acestep_file": str(getattr(acestep, "__file__", "")),
        })
        print(f"[acestep-native] imported torch={torch.__version__} torchaudio={torchaudio.__version__} diffusers={diffusers.__version__} transformers={transformers.__version__} in {timings['import_s']}s", flush=True)

        # Stage 3: Download only required DiT + VAE + Qwen3-Embedding checkpoints (skip 1.7B LM)
        stage = "model_download"
        t0 = time.monotonic()
        project_root = Path(os.path.expanduser(str(cfg.get("project_root", "~/.a2179_monitor/acestep15_native"))))
        checkpoints_dir = project_root / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        model_repo = str(cfg.get("model_repo", "ACE-Step/Ace-Step1.5"))
        config_name = str(cfg.get("config_path", "acestep-v15-turbo"))
        allow_patterns = [f"{config_name}/*", "vae/*", "Qwen3-Embedding-0.6B/*"]
        print(f"[acestep-native] ensuring checkpoints from {model_repo} ({allow_patterns}) into {checkpoints_dir}", flush=True)
        snapshot_download(repo_id=model_repo, local_dir=str(checkpoints_dir), allow_patterns=allow_patterns)
        timings["model_download_s"] = round(time.monotonic() - t0, 3)
        print(f"[acestep-native] checkpoints ready in {timings['model_download_s']}s", flush=True)

        # Stage 4: Initialize native AceStepHandler on CPU
        stage = "model_load"
        t0 = time.monotonic()
        dit_handler = AceStepHandler()
        init_msg, init_ok = dit_handler.initialize_service(
            project_root=str(project_root),
            config_path=config_name,
            device=str(cfg.get("device", "cpu")),
            use_flash_attention=False,
            compile_model=False,
            offload_to_cpu=False,
            offload_dit_to_cpu=False,
            quantization=None,
            use_mlx_dit=False,
        )
        timings["model_load_s"] = round(time.monotonic() - t0, 3)
        summary["init_message"] = str(init_msg)
        print(f"[acestep-native] initialize_service ok={init_ok} in {timings['model_load_s']}s: {init_msg}", flush=True)
        if not init_ok:
            raise RuntimeError(f"AceStepHandler.initialize_service failed: {init_msg}")

        # Stage 5: Run native cover inference on 10 s clip
        stage = "cover_inference"
        t0 = time.monotonic()
        raw_dir = out_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        seed = int(cfg.get("seed", 20261201))
        params = GenerationParams(
            task_type=str(cfg.get("task_type", "cover")),
            src_audio=str(clip_wav),
            caption=str(cfg.get("caption", "")),
            lyrics=str(cfg.get("lyrics", "[Instrumental]")),
            instrumental=bool(cfg.get("instrumental", True)),
            vocal_language=str(cfg.get("vocal_language", "unknown")),
            bpm=int(cfg["bpm"]) if cfg.get("bpm") is not None else None,
            keyscale=str(cfg.get("keyscale", "")),
            timesignature=str(cfg.get("timesignature", "")),
            duration=float(clip_dur_s),
            inference_steps=int(cfg.get("inference_steps", 8)),
            guidance_scale=float(cfg.get("guidance_scale", 1.0)),
            shift=float(cfg.get("shift", 3.0)),
            seed=seed,
            audio_cover_strength=float(cfg.get("audio_cover_strength", 0.6)),
            cover_noise_strength=float(cfg.get("cover_noise_strength", 0.0)),
            thinking=False,
        )
        gen_cfg = GenerationConfig(
            batch_size=1,
            use_random_seed=False,
            seeds=[seed],
            audio_format="wav",
        )
        print(f"[acestep-native] running cover inference (steps={params.inference_steps}, cover_strength={params.audio_cover_strength}, duration={params.duration}s)...", flush=True)
        result = generate_music(dit_handler, None, params, gen_cfg, save_dir=str(raw_dir))
        timings["inference_s"] = round(time.monotonic() - t0, 3)
        print(f"[acestep-native] generate_music success={result.success} in {timings['inference_s']}s", flush=True)
        if not result.success or not result.audios:
            raise RuntimeError(f"generate_music failed: error={result.error!r} status={result.status_message!r}")

        # Stage 6: Save canonical WAV + optional post chain + encode MP3
        stage = "encode_output"
        t0 = time.monotonic()
        gen_path = Path(str(result.audios[0]["path"]))
        out_wav = out_dir / str(cfg.get("output_wav_name", "cover_01_10s.wav"))
        out_mp3 = out_dir / str(cfg.get("output_mp3_name", "cover_01_10s.mp3"))
        post_filters = str(cfg.get("post_filters", "") or "").strip()
        post_done = False
        if post_filters:
            # Post chain is best effort: if ffmpeg is missing or the chain fails, deliver the plain cover.
            stage = "postprocess"
            raw_wav = out_dir / ("raw_" + out_wav.name)
            _ensure_pcm16_wav(gen_path, raw_wav)
            post_error = None
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                post_error = "ffmpeg is not on PATH"
            else:
                tmp_post = out_wav.with_suffix(".post.tmp.wav")
                try:
                    proc = subprocess.run(
                        [ffmpeg, "-y", "-i", str(raw_wav), "-af", post_filters, "-c:a", "pcm_s16le", str(tmp_post)],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900,
                    )
                    if proc.returncode != 0 or not tmp_post.is_file() or tmp_post.stat().st_size == 0:
                        post_error = f"rc={proc.returncode}: {proc.stderr.decode('utf-8', 'replace')[-1500:]}"
                    else:
                        tmp_post.replace(out_wav)
                        post_done = True
                except Exception as exc:
                    post_error = f"{type(exc).__name__}: {exc}"
            summary["postprocess"] = {"filters": post_filters, "ok": post_done, "error": post_error, "raw_wav": str(raw_wav)}
            if post_error:
                print(f"[acestep-native] postprocess skipped: {post_error}", flush=True)
            timings["postprocess_s"] = round(time.monotonic() - t0, 3)
            stage = "encode_output"
            t0 = time.monotonic()
        if post_done:
            wav_info = _wav_stats(out_wav)
            wav_info["path"] = str(out_wav)
        elif post_filters:
            wav_info = _ensure_pcm16_wav(raw_wav, out_wav)
        else:
            wav_info = _ensure_pcm16_wav(gen_path, out_wav)
        bitrate_kbps = int(args.bitrate_kbps or cfg.get("bitrate_kbps", 192))
        mp3_info = _encode_mp3(out_wav, out_mp3, bitrate_kbps=bitrate_kbps)
        timings["encode_mp3_s"] = round(time.monotonic() - t0, 3)

        timings["script_total_s"] = round(time.monotonic() - t_script_start, 3)
        timings["grand_total_s"] = round(venv_setup_s + timings["script_total_s"], 3)
        summary["ok"] = True
        summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
        summary["output_wav"] = wav_info
        summary["output_mp3"] = mp3_info
        summary["status_message"] = str(getattr(result, "status_message", ""))
        _write_summary(summary, summary_paths)
        print("=== NATIVE COVER TEST SUMMARY ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0
    except Exception as exc:
        timings["script_total_s"] = round(time.monotonic() - t_script_start, 3)
        timings["grand_total_s"] = round(venv_setup_s + timings["script_total_s"], 3)
        summary["ok"] = False
        summary["failed_stage"] = stage
        summary["error_type"] = type(exc).__name__
        summary["error_message"] = str(exc)
        summary["traceback"] = traceback.format_exc()
        summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _write_summary(summary, summary_paths)
        print("=== NATIVE COVER TEST FAILED ===", flush=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
