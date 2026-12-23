#!/usr/bin/env python3
"""ACE-Step v1.5 Diffusers single-pass inference script (CPU-safe for Intel macOS & Linux/GPU).

Runs Hugging Face Diffusers AceStepPipeline (default: ACE-Music/acestep-v15-xl-turbo-diffusers)
for one continuous text2music generation and writes an MP3 (default 192 kbps stereo, <50 MB for
Telegram) or WAV plus metadata JSON to a persistent local folder outside any git checkout
(default: ~/.a2179_monitor/music/<track_id>/).

Use --dry-run to validate the config and print the resolved plan without loading PyTorch or
downloading model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID = "ACE-Music/acestep-v15-xl-turbo-diffusers"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "tot_kto_ostalsya.json"
DEFAULT_OUTPUT_FORMAT = "mp3"
DEFAULT_BITRATE_KBPS = 192


def load_config(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a JSON object: {path}")
    if not str(data.get("prompt", "")).strip():
        raise ValueError(f"Config missing non-empty 'prompt': {path}")
    dur = float(data.get("audio_duration", 0))
    if dur <= 0:
        raise ValueError(f"Config must have audio_duration > 0: {path}")
    return data


def resolve_output_dir(raw: str | None, track_id: str) -> Path:
    if raw:
        return Path(os.path.expanduser(raw)).resolve()
    return (Path.home() / ".a2179_monitor" / "music" / track_id).resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate a single continuous music track with ACE-Step v1.5 (Diffusers).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to JSON track brief.")
    ap.add_argument("--output-dir", type=str, default=None, help="Persistent output directory (outside repo).")
    ap.add_argument("--summary-json", type=Path, default=None, help="Optional path to also write summary JSON.")
    ap.add_argument("--model", type=str, default=None, help="Override HF model repo id or local path.")
    ap.add_argument("--duration", type=float, default=None, help="Override audio duration in seconds.")
    ap.add_argument("--steps", type=int, default=None, help="Override num_inference_steps.")
    ap.add_argument("--seed", type=int, default=None, help="Override RNG seed.")
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda", "mps"))
    ap.add_argument("--dtype", type=str, default="auto", choices=("auto", "bfloat16", "float32"))
    ap.add_argument("--threads", type=int, default=None, help="CPU intra-op threads (default: cpu_count).")
    ap.add_argument("--format", dest="output_format", type=str, default=None, choices=("mp3", "wav"),
                    help="Output audio format (default from config or mp3).")
    ap.add_argument("--bitrate-kbps", type=int, default=None, help="MP3 bitrate in kbps (default from config or 192).")
    ap.add_argument("--dry-run", action="store_true", help="Validate config and print plan without loading torch/model.")
    return ap.parse_args(argv)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _audio_stats(samples_2d: Any, sample_rate: int) -> dict[str, Any]:
    import numpy as np

    arr = np.asarray(samples_2d, dtype=np.float32)
    if arr.ndim == 1:
        frames, channels = arr.shape[0], 1
    else:
        frames, channels = arr.shape[0], arr.shape[1]
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    return {
        "sample_rate": int(sample_rate),
        "channels": int(channels),
        "frames": int(frames),
        "duration_s": round(frames / float(sample_rate), 3) if sample_rate else 0.0,
        "peak_linear": round(peak, 6),
        "peak_dbfs": round(20.0 * math.log10(peak), 2) if peak > 1e-12 else -120.0,
        "rms_dbfs": round(20.0 * math.log10(rms), 2) if rms > 1e-12 else -120.0,
    }


def _ensure_torch_compat(torch_mod: Any) -> None:
    """Provide a no-op torch.xpu namespace on PyTorch <2.4 (e.g. Intel macOS torch==2.2.2)
    so diffusers==0.38.0's torch_utils import-time backend tables succeed."""
    if not hasattr(torch_mod, "xpu"):
        import types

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

    dist = getattr(torch_mod, "distributed", None)
    if dist is not None and not hasattr(dist, "device_mesh"):
        try:
            import importlib

            dist.device_mesh = importlib.import_module("torch.distributed.device_mesh")
        except Exception:
            import types

            class _StubDeviceMesh:  # pragma: no cover - only on torch builds without device_mesh
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    raise RuntimeError("torch.distributed.device_mesh is unavailable in this torch build")

            stub = types.ModuleType("torch.distributed.device_mesh")
            stub.DeviceMesh = _StubDeviceMesh
            stub.init_device_mesh = lambda *a, **k: _StubDeviceMesh()
            sys.modules.setdefault("torch.distributed.device_mesh", stub)
            dist.device_mesh = stub


def _ensure_weight_norm_default_dim(torch_mod: Any) -> None:
    """Restore dim=0 default for torch==2.2.2 aten._weight_norm_interface decomposition."""
    try:
        import torch._decomp as decomp_mod
        import torch._decomp.decompositions as decomps
    except Exception:  # pragma: no cover
        return
    seen: set[int] = set()
    candidates: list[Any] = [getattr(decomps, "_weight_norm_interface", None)]
    op = getattr(getattr(torch_mod.ops, "aten", None), "_weight_norm_interface", None)
    if op is not None:
        for table_name in ("decomposition_table", "meta_table"):
            table = getattr(decomp_mod, table_name, None) or {}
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


def _ensure_sdpa_enable_gqa(torch_mod: Any) -> None:
    """Shim enable_gqa and GQA head repetition for torch==2.2.2 scaled_dot_product_attention."""
    functional = getattr(getattr(torch_mod, "nn", None), "functional", None)
    sdpa = getattr(functional, "scaled_dot_product_attention", None)
    if sdpa is None or getattr(sdpa, "_a2179_gqa_compat", False):
        return
    try:
        import inspect

        if "enable_gqa" in inspect.signature(sdpa).parameters:
            return
    except (TypeError, ValueError):
        pass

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
        if not getattr(_sdpa_compat, "_a2179_logged", False):
            _sdpa_compat._a2179_logged = True  # type: ignore[attr-defined]
            mask = kwargs.get("attn_mask", args[0] if args else None)
            print(
                f"[ace-step] sdpa compat: enable_gqa={enable_gqa} q={tuple(query.shape)} "
                f"k={tuple(key.shape)} v={tuple(value.shape)} "
                f"mask={None if mask is None else tuple(mask.shape)}",
                file=sys.stderr,
                flush=True,
            )
        return sdpa(query, key, value, *args, **kwargs)

    _sdpa_compat._a2179_gqa_compat = True  # type: ignore[attr-defined]
    functional.scaled_dot_product_attention = _sdpa_compat


def _pick_device(requested: str, torch_mod: Any) -> str:
    if requested != "auto":
        return requested
    if torch_mod.cuda.is_available():
        return "cuda"
    mps = getattr(getattr(torch_mod, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _pick_dtype(requested: str, cfg_dtype: str, torch_mod: Any) -> tuple[str, Any]:
    choice = cfg_dtype if requested == "auto" else requested
    if choice == "float32":
        return "float32", torch_mod.float32
    return "bfloat16", torch_mod.bfloat16


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _normalize_timesignature(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if "/" in s:
        return s.split("/", 1)[0].strip() or None
    return s


def _load_pipeline(model_id: str, args: argparse.Namespace, cfg_dtype: str) -> tuple[Any, Any, str, str, int | None, float]:
    import torch

    _ensure_torch_compat(torch)
    _ensure_weight_norm_default_dim(torch)
    _ensure_sdpa_enable_gqa(torch)
    from diffusers import AceStepPipeline

    device = _pick_device(args.device, torch)
    if device == "cpu":
        threads = args.threads or int(os.environ.get("OMP_NUM_THREADS") or max(1, (os.cpu_count() or 2)))
        torch.set_num_threads(threads)
    else:
        threads = None

    dtype_name, torch_dtype = _pick_dtype(args.dtype, cfg_dtype, torch)
    print(
        f"[ace-step] loading {model_id} on device={device} dtype={dtype_name} "
        f"(torch={torch.__version__}, python={platform.python_version()}, arch={platform.machine()})",
        flush=True,
    )
    t0 = time.time()
    pipe = AceStepPipeline.from_pretrained(model_id, torch_dtype=torch_dtype)
    pipe = pipe.to(device)
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    load_s = round(time.time() - t0, 2)
    return pipe, torch, device, dtype_name, threads, load_s


def write_audio_artifact(
    audio_np: Any,
    sample_rate: int,
    out_path: Path,
    *,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
    bitrate_kbps: int = DEFAULT_BITRATE_KBPS,
    sf_mod: Any = None,
) -> dict[str, Any]:
    """Write generated audio atomically as MP3 (preferred) or WAV.

    For MP3, tries ffmpeg (libmp3lame) -> lame -> soundfile/libsndfile built-in MP3.
    If all MP3 encoders fail, falls back to saving WAV so a multi-hour render is never lost.
    """
    if sf_mod is None:
        import soundfile as sf_mod

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = _audio_stats(audio_np, sample_rate)
    fmt = output_format.lower().strip()

    if fmt == "wav":
        tmp_wav = out_path.with_suffix(out_path.suffix + ".tmp")
        sf_mod.write(str(tmp_wav), audio_np, sample_rate, subtype="PCM_16", format="WAV")
        os.replace(tmp_wav, out_path)
        return {
            "path": str(out_path),
            "format": "wav",
            "encoder": "soundfile_pcm16",
            "size_bytes": out_path.stat().st_size,
            "sha256": _sha256(out_path),
            **stats,
        }

    # MP3 path: stage PCM16 WAV first for CLI encoders and as a lossless safety net
    tmp_wav = out_path.with_suffix(".tmp.wav")
    tmp_mp3 = out_path.with_suffix(".tmp.mp3")
    sf_mod.write(str(tmp_wav), audio_np, sample_rate, subtype="PCM_16", format="WAV")

    attempts: list[dict[str, Any]] = []
    encoder_used: str | None = None

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-y", "-i", str(tmp_wav), "-vn", "-c:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k", str(tmp_mp3)]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
            ok = proc.returncode == 0 and tmp_mp3.is_file() and tmp_mp3.stat().st_size > 0
            attempts.append({"encoder": "ffmpeg_libmp3lame", "exit_code": proc.returncode, "ok": ok})
            if ok:
                encoder_used = "ffmpeg_libmp3lame"
        except Exception as exc:
            attempts.append({"encoder": "ffmpeg_libmp3lame", "error": f"{type(exc).__name__}: {exc}"})

    if encoder_used is None:
        lame = shutil.which("lame")
        if lame:
            cmd = [lame, "--silent", "-b", str(bitrate_kbps), str(tmp_wav), str(tmp_mp3)]
            try:
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
                ok = proc.returncode == 0 and tmp_mp3.is_file() and tmp_mp3.stat().st_size > 0
                attempts.append({"encoder": "lame", "exit_code": proc.returncode, "ok": ok})
                if ok:
                    encoder_used = "lame"
            except Exception as exc:
                attempts.append({"encoder": "lame", "error": f"{type(exc).__name__}: {exc}"})

    if encoder_used is None:
        try:
            sf_mod.write(str(tmp_mp3), audio_np, sample_rate, format="MP3", subtype="MPEG_LAYER_III")
            ok = tmp_mp3.is_file() and tmp_mp3.stat().st_size > 0
            attempts.append({"encoder": "soundfile_mp3", "ok": ok})
            if ok:
                encoder_used = "soundfile_mp3"
        except Exception as exc:
            attempts.append({"encoder": "soundfile_mp3", "error": f"{type(exc).__name__}: {exc}"})

    if encoder_used is not None:
        os.replace(tmp_mp3, out_path)
        try:
            tmp_wav.unlink()
        except OSError:
            pass
        return {
            "path": str(out_path),
            "format": "mp3",
            "encoder": encoder_used,
            "bitrate_kbps": int(bitrate_kbps),
            "encoder_attempts": attempts,
            "size_bytes": out_path.stat().st_size,
            "sha256": _sha256(out_path),
            **stats,
        }

    # Safety net: never discard a multi-hour render if MP3 encoding failed everywhere
    fallback_wav = out_path.with_suffix(".wav")
    os.replace(tmp_wav, fallback_wav)
    try:
        if tmp_mp3.exists():
            tmp_mp3.unlink()
    except OSError:
        pass
    return {
        "path": str(fallback_wav),
        "format": "wav",
        "encoder": "soundfile_pcm16_fallback",
        "mp3_fallback": True,
        "encoder_attempts": attempts,
        "size_bytes": fallback_wav.stat().st_size,
        "sha256": _sha256(fallback_wav),
        **stats,
    }


def _run_one_generation(
    pipe: Any,
    torch_mod: Any,
    device: str,
    dtype_name: str,
    spec: dict[str, Any],
    out_path: Path,
    *,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
    bitrate_kbps: int = DEFAULT_BITRATE_KBPS,
) -> tuple[dict[str, Any], float, str | None, str]:
    call_kwargs: dict[str, Any] = {
        "prompt": spec["prompt"],
        "lyrics": spec["lyrics"],
        "audio_duration": float(spec["audio_duration_s"]),
        "vocal_language": spec["vocal_language"],
        "num_inference_steps": int(spec["num_inference_steps"]),
        "guidance_scale": float(spec["guidance_scale"]),
        "shift": float(spec["shift"]),
        "task_type": spec["task_type"],
        "generator": torch_mod.Generator(device=device).manual_seed(int(spec["seed"])),
    }
    if spec.get("bpm") is not None:
        call_kwargs["bpm"] = int(spec["bpm"])
    if spec.get("keyscale"):
        call_kwargs["keyscale"] = str(spec["keyscale"])
    if spec.get("timesignature"):
        call_kwargs["timesignature"] = str(spec["timesignature"])

    t_gen0 = time.time()
    fallback_note = None
    try:
        with torch_mod.no_grad():
            output = pipe(**call_kwargs)
    except RuntimeError as exc:
        if device == "cpu" and dtype_name == "bfloat16":
            fallback_note = f"bfloat16 failed on CPU ({exc}); retried in float32"
            print(f"[ace-step] {fallback_note}", flush=True)
            dtype_name = "float32"
            pipe = pipe.to(dtype=torch_mod.float32)
            call_kwargs["generator"] = torch_mod.Generator(device=device).manual_seed(int(spec["seed"]))
            with torch_mod.no_grad():
                output = pipe(**call_kwargs)
        else:
            raise
    gen_s = round(time.time() - t_gen0, 2)

    audio_tensor = output.audios[0]
    audio_np = audio_tensor.detach().cpu().float().numpy()
    if audio_np.ndim == 2 and audio_np.shape[0] <= 2 and audio_np.shape[1] > audio_np.shape[0]:
        audio_np = audio_np.T

    sample_rate = int(getattr(pipe, "sample_rate", 48000))
    artifact = write_audio_artifact(
        audio_np,
        sample_rate,
        out_path,
        output_format=output_format,
        bitrate_kbps=bitrate_kbps,
    )
    return artifact, gen_s, fallback_note, dtype_name


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)

    track_id = str(cfg.get("id") or args.config.stem)
    model_id = str(args.model or cfg.get("model_id") or DEFAULT_MODEL_ID)
    duration = float(args.duration if args.duration is not None else cfg.get("audio_duration", 588.0))
    steps = int(args.steps if args.steps is not None else cfg.get("num_inference_steps", 8))
    guidance_scale = float(cfg.get("guidance_scale", 1.0))
    shift = float(cfg.get("shift", 3.0))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    output_format = str(args.output_format or cfg.get("output_format") or DEFAULT_OUTPUT_FORMAT).lower()
    bitrate_kbps = int(args.bitrate_kbps if args.bitrate_kbps is not None else cfg.get("bitrate_kbps", DEFAULT_BITRATE_KBPS))

    out_dir = resolve_output_dir(args.output_dir, track_id)
    default_name = f"{track_id}_seed{seed}.{output_format}"
    out_filename = str(cfg.get("output_filename") or default_name)
    out_path = out_dir / out_filename
    if out_path.suffix.lower() != f".{output_format}":
        out_path = out_path.with_suffix(f".{output_format}")

    resolved = {
        "mode": "single_continuous",
        "track_id": track_id,
        "title": cfg.get("title", track_id),
        "model_id": model_id,
        "config_path": str(args.config.resolve()),
        "output_dir": str(out_dir),
        "output_path": str(out_path),
        "output_format": output_format,
        "bitrate_kbps": bitrate_kbps if output_format == "mp3" else None,
        "audio_duration_s": duration,
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "shift": shift,
        "bpm": cfg.get("bpm"),
        "keyscale": cfg.get("keyscale"),
        "timesignature": _normalize_timesignature(cfg.get("timesignature")),
        "vocal_language": cfg.get("vocal_language", "en"),
        "seed": seed,
        "device_requested": args.device,
        "dtype_requested": args.dtype if args.dtype != "auto" else str(cfg.get("dtype", "bfloat16")),
    }

    if args.dry_run:
        print(json.dumps({"dry_run": True, "resolved": resolved}, ensure_ascii=False, indent=2))
        return 0

    t_start = time.time()
    pipe, torch_mod, device, dtype_name, threads, load_s = _load_pipeline(
        model_id, args, str(cfg.get("dtype", "bfloat16"))
    )
    print(
        f"[ace-step] model loaded in {load_s}s; generating single continuous track "
        f"{duration}s ({steps} steps, key={resolved['keyscale']}, bpm={resolved['bpm']}, "
        f"seed={seed}, format={output_format})",
        flush=True,
    )
    spec = {
        "prompt": str(cfg["prompt"]),
        "lyrics": str(cfg.get("lyrics", "[Instrumental]")),
        "audio_duration_s": duration,
        "vocal_language": str(cfg.get("vocal_language", "en")),
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "shift": shift,
        "task_type": str(cfg.get("task_type", "text2music")),
        "bpm": cfg.get("bpm"),
        "keyscale": cfg.get("keyscale"),
        "timesignature": _normalize_timesignature(cfg.get("timesignature")),
        "seed": seed,
    }
    art, gen_s, fallback_note, dtype_name = _run_one_generation(
        pipe,
        torch_mod,
        device,
        dtype_name,
        spec,
        out_path,
        output_format=output_format,
        bitrate_kbps=bitrate_kbps,
    )
    actual_path = Path(art["path"])
    latest_path = out_dir / f"latest{actual_path.suffix}"
    if latest_path != actual_path:
        shutil.copy2(actual_path, latest_path)
    art["latest_path"] = str(latest_path)

    summary = {
        "ok": True,
        "mode": "single_continuous",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch_mod.__version__,
            "device": device,
            "dtype": dtype_name,
            "cpu_threads": threads,
        },
        "track": resolved,
        "timing_s": {
            "load": load_s,
            "generate": gen_s,
            "total": round(time.time() - t_start, 2),
        },
        "fallback": fallback_note,
        "artifact": art,
    }
    _write_json(out_dir / "metadata.json", summary)
    if args.summary_json:
        _write_json(args.summary_json, summary)

    print(
        f"[ace-step] saved {actual_path} ({art['size_bytes']} bytes, {art['format']}, "
        f"encoder={art.get('encoder')}, {art['duration_s']}s @ {art['sample_rate']} Hz, "
        f"peak {art['peak_dbfs']} dBFS, gen={gen_s}s, total={summary['timing_s']['total']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
