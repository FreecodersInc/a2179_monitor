#!/usr/bin/env python3
"""ACE-Step v1.5 Diffusers inference script (CPU-safe for Intel macOS & Linux/GPU).

Loads a JSON track specification (such as music/tot_kto_ostalsya.json), runs
Hugging Face Diffusers AceStepPipeline (default: ACE-Music/acestep-v15-xl-turbo-diffusers),
and writes 48 kHz stereo WAV + metadata JSON to a persistent local folder outside any
git checkout (default: ~/.a2179_monitor/music/<track_id>/).

Use --dry-run to validate the config and resolved parameters without loading PyTorch
or downloading model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID = "ACE-Music/acestep-v15-xl-turbo-diffusers"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "tot_kto_ostalsya.json"


def load_config(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a JSON object: {path}")
    if not str(data.get("prompt", "")).strip():
        raise ValueError(f"Config missing non-empty 'prompt': {path}")
    return data


def resolve_output_dir(raw: str | None, track_id: str) -> Path:
    if raw:
        return Path(os.path.expanduser(raw)).resolve()
    return (Path.home() / ".a2179_monitor" / "music" / track_id).resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate a music track with ACE-Step v1.5 (Diffusers).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to JSON track brief.")
    ap.add_argument("--output-dir", type=str, default=None, help="Persistent output directory for WAV + metadata.")
    ap.add_argument("--summary-json", type=Path, default=None, help="Optional path to write CI summary JSON.")
    ap.add_argument("--model", type=str, default=None, help="Override Hugging Face model repo ID.")
    ap.add_argument("--duration", type=float, default=None, help="Override audio duration in seconds.")
    ap.add_argument("--steps", type=int, default=None, help="Override num_inference_steps (turbo default: 8).")
    ap.add_argument("--seed", type=int, default=None, help="Override random seed.")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Execution device.")
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float32"], default="auto", help="Weights dtype.")
    ap.add_argument("--threads", type=int, default=None, help="CPU thread count for torch.")
    ap.add_argument("--dry-run", action="store_true", help="Validate config and print resolved params only.")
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
        channels = 1
        num_samples = int(arr.shape[0])
    else:
        num_samples = int(arr.shape[0])
        channels = int(arr.shape[1])
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
    peak_dbfs = round(20.0 * math.log10(peak), 2) if peak > 1e-12 else -120.0
    rms_dbfs = round(20.0 * math.log10(rms), 2) if rms > 1e-12 else -120.0
    return {
        "sample_rate": int(sample_rate),
        "channels": channels,
        "num_samples": num_samples,
        "duration_s": round(num_samples / float(sample_rate), 3) if sample_rate else 0.0,
        "peak_linear": round(peak, 6),
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs,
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

    # diffusers 0.38.0 (ace_step / parallelism helpers) touches torch.distributed.device_mesh,
    # which torch 2.2.2 does not attach as an attribute until the submodule is imported
    # (and may lack entirely on builds without distributed support).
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
    """torch==2.2.2 registers the aten._weight_norm_interface decomposition as
    (x, y, dim) without the schema default dim=0. When diffusers builds the
    Oobleck VAE on the meta device (low_cpu_mem_usage), weight_norm(conv) with dim=0
    reaches that Python decomposition without dim and fails with
    "TypeError: _weight_norm_interface() missing 1 required positional argument: 'dim'".
    Restore the schema default (fixed upstream in later torch releases)."""
    try:
        import torch._decomp as decomp_mod
        import torch._decomp.decompositions as decomps
    except Exception:  # pragma: no cover - torch builds without _decomp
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
    """torch.nn.functional.scaled_dot_product_attention gained enable_gqa only in
    torch 2.5. diffusers 0.38.0 native attention (AceStep transformer) always passes
    it, so on torch==2.2.2 the call fails with
    "TypeError: scaled_dot_product_attention() got an unexpected keyword argument 'enable_gqa'".
    Wrap SDPA: drop the kwarg and, when enable_gqa is set and key/value have fewer
    heads than query, repeat them along the head dim (-3), which is what GQA means."""
    functional = getattr(getattr(torch_mod, "nn", None), "functional", None)
    sdpa = getattr(functional, "scaled_dot_product_attention", None)
    if sdpa is None or getattr(sdpa, "_a2179_gqa_compat", False):
        return
    try:
        import inspect

        if "enable_gqa" in inspect.signature(sdpa).parameters:
            return
    except (TypeError, ValueError):
        pass  # builtin without a signature (torch 2.2.2): wrap it

    def _sdpa_compat(query: Any, key: Any, value: Any, *args: Any, enable_gqa: bool = False, **kwargs: Any) -> Any:
        # Repeat K/V heads whenever the head counts differ (GQA), whether or not the
        # caller set enable_gqa: plain SDPA on torch 2.2.2 can never take mismatched heads.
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
    # Default to bfloat16: cuts 4.17B XL Turbo RAM footprint in half (~8.4 GB vs ~16.7 GB).
    return "bfloat16", torch_mod.bfloat16


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)

    track_id = str(cfg.get("id") or args.config.stem)
    model_id = str(args.model or cfg.get("model_id") or DEFAULT_MODEL_ID)
    duration = float(args.duration if args.duration is not None else cfg.get("audio_duration", 45.0))
    steps = int(args.steps if args.steps is not None else cfg.get("num_inference_steps", 8))
    guidance_scale = float(cfg.get("guidance_scale", 1.0))
    shift = float(cfg.get("shift", 3.0))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    out_dir = resolve_output_dir(args.output_dir, track_id)
    out_filename = str(cfg.get("output_filename") or f"{track_id}_seed{seed}.wav")
    out_wav = out_dir / out_filename

    resolved = {
        "track_id": track_id,
        "title": cfg.get("title", track_id),
        "model_id": model_id,
        "config_path": str(args.config.resolve()),
        "output_dir": str(out_dir),
        "output_wav": str(out_wav),
        "audio_duration_s": duration,
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "shift": shift,
        "bpm": cfg.get("bpm"),
        "keyscale": cfg.get("keyscale"),
        "timesignature": cfg.get("timesignature"),
        "vocal_language": cfg.get("vocal_language", "en"),
        "seed": seed,
        "device_requested": args.device,
        "dtype_requested": args.dtype if args.dtype != "auto" else str(cfg.get("dtype", "bfloat16")),
    }

    if args.dry_run:
        print(json.dumps({"dry_run": True, "resolved": resolved}, ensure_ascii=False, indent=2))
        return 0

    t_start = time.time()
    import soundfile as sf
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

    dtype_name, torch_dtype = _pick_dtype(args.dtype, str(cfg.get("dtype", "bfloat16")), torch)

    print(
        f"[ace-step] loading {model_id} on device={device} dtype={dtype_name} "
        f"(torch={torch.__version__}, python={platform.python_version()}, arch={platform.machine()})",
        flush=True,
    )
    t_load0 = time.time()
    pipe = AceStepPipeline.from_pretrained(model_id, torch_dtype=torch_dtype)
    pipe = pipe.to(device)
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    load_s = round(time.time() - t_load0, 2)
    print(f"[ace-step] model loaded in {load_s}s; generating {duration}s ({steps} steps, seed={seed})", flush=True)

    call_kwargs: dict[str, Any] = {
        "prompt": str(cfg["prompt"]),
        "lyrics": str(cfg.get("lyrics", "[Instrumental]")),
        "audio_duration": duration,
        "vocal_language": str(cfg.get("vocal_language", "en")),
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "shift": shift,
        "task_type": str(cfg.get("task_type", "text2music")),
        "generator": torch.Generator(device=device).manual_seed(seed),
    }
    if cfg.get("bpm") is not None:
        call_kwargs["bpm"] = int(cfg["bpm"])
    if cfg.get("keyscale"):
        call_kwargs["keyscale"] = str(cfg["keyscale"])
    if cfg.get("timesignature"):
        call_kwargs["timesignature"] = str(cfg["timesignature"])

    t_gen0 = time.time()
    fallback_note = None
    try:
        with torch.no_grad():
            output = pipe(**call_kwargs)
    except RuntimeError as exc:
        if device == "cpu" and dtype_name == "bfloat16":
            fallback_note = f"bfloat16 failed on CPU ({exc}); retried in float32"
            print(f"[ace-step] {fallback_note}", flush=True)
            dtype_name = "float32"
            pipe = pipe.to(dtype=torch.float32)
            call_kwargs["generator"] = torch.Generator(device=device).manual_seed(seed)
            with torch.no_grad():
                output = pipe(**call_kwargs)
        else:
            raise
    gen_s = round(time.time() - t_gen0, 2)

    audio_tensor = output.audios[0]
    audio_np = audio_tensor.detach().cpu().float().numpy()
    if audio_np.ndim == 2 and audio_np.shape[0] <= 2 and audio_np.shape[1] > audio_np.shape[0]:
        audio_np = audio_np.T  # (channels, samples) -> (samples, channels)

    sample_rate = int(getattr(pipe, "sample_rate", 48000))
    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio_np, sample_rate, subtype="PCM_16")
    latest_wav = out_dir / "latest.wav"
    if latest_wav != out_wav:
        shutil.copy2(out_wav, latest_wav)

    stats = _audio_stats(audio_np, sample_rate)
    summary = {
        "ok": True,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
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
        "artifact": {
            "path": str(out_wav),
            "latest_path": str(latest_wav),
            "size_bytes": out_wav.stat().st_size,
            "sha256": _sha256(out_wav),
            **stats,
        },
    }

    _write_json(out_dir / "metadata.json", summary)
    if args.summary_json:
        _write_json(args.summary_json, summary)

    print(
        f"[ace-step] saved {out_wav} ({summary['artifact']['size_bytes']} bytes, "
        f"{stats['duration_s']}s @ {sample_rate} Hz, peak {stats['peak_dbfs']} dBFS, "
        f"gen={gen_s}s, total={summary['timing_s']['total']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
