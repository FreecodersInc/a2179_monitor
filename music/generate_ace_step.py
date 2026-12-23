#!/usr/bin/env python3
"""ACE-Step v1.5 Diffusers inference script (CPU-safe for Intel macOS & Linux/GPU).

Supports both single-track configs and multi-part suite specifications (such as
music/tot_kto_ostalsya.json). Runs Hugging Face Diffusers AceStepPipeline
(default: ACE-Music/acestep-v15-xl-turbo-diffusers) and writes 48 kHz stereo WAV +
metadata JSON to a persistent local folder outside any git checkout
(default: ~/.a2179_monitor/music/<track_id>/).

For multi-part suites:
  - Each part is saved atomically under <output_dir>/parts/<part_id>.wav (+ .json).
  - Existing valid part WAVs are skipped automatically (resumable across CI runs)
    unless --force is passed.
  - Use --part <id> or --max-parts N to generate parts incrementally within CI
    time budgets, and --assemble-only to concatenate existing parts with smooth
    equal-power attacca crossfades into <output_dir>/<output_filename>.
  - Use --dry-run to validate the config and print the resolved plan without
    loading PyTorch or downloading model weights.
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
import sys
import time
import wave
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID = "ACE-Music/acestep-v15-xl-turbo-diffusers"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "tot_kto_ostalsya.json"
# Measured baseline on Intel MacBook Air A2179 (2 CPU threads, bfloat16, 8 steps, run 51209712585):
# 2117.62 s for 45.0 s audio = 47.06 s CPU per 1 s of audio.
AIR_CPU_SEC_PER_AUDIO_SEC = 47.06


def load_config(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a JSON object: {path}")
    parts = data.get("parts")
    if parts is not None:
        if not isinstance(parts, list) or not parts:
            raise ValueError(f"Config 'parts' must be a non-empty list: {path}")
        seen_ids: set[str] = set()
        for idx, part in enumerate(parts):
            if not isinstance(part, dict):
                raise ValueError(f"Config parts[{idx}] must be an object: {path}")
            pid = str(part.get("id", "")).strip()
            if not pid:
                raise ValueError(f"Config parts[{idx}] missing non-empty 'id': {path}")
            if pid in seen_ids:
                raise ValueError(f"Duplicate part id {pid!r} in {path}")
            seen_ids.add(pid)
            if not str(part.get("prompt", "")).strip():
                raise ValueError(f"Config part {pid!r} missing non-empty 'prompt': {path}")
            dur = float(part.get("audio_duration", 0))
            if dur <= 0:
                raise ValueError(f"Config part {pid!r} must have audio_duration > 0: {path}")
    elif not str(data.get("prompt", "")).strip():
        raise ValueError(f"Config missing non-empty 'prompt' or 'parts': {path}")
    return data


def is_suite_config(cfg: dict[str, Any]) -> bool:
    return isinstance(cfg.get("parts"), list) and len(cfg["parts"]) > 0


def resolve_output_dir(raw: str | None, track_id: str) -> Path:
    if raw:
        return Path(os.path.expanduser(raw)).resolve()
    return (Path.home() / ".a2179_monitor" / "music" / track_id).resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate a music track or multi-part suite with ACE-Step v1.5 (Diffusers).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to JSON track/suite brief.")
    ap.add_argument("--output-dir", type=str, default=None, help="Persistent output directory for WAV + metadata.")
    ap.add_argument("--summary-json", type=Path, default=None, help="Optional path to write CI summary JSON.")
    ap.add_argument("--model", type=str, default=None, help="Override Hugging Face model repo ID.")
    ap.add_argument("--duration", type=float, default=None, help="Override audio duration in seconds.")
    ap.add_argument("--steps", type=int, default=None, help="Override num_inference_steps (turbo default: 8).")
    ap.add_argument("--seed", type=int, default=None, help="Override random seed.")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Execution device.")
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float32"], default="auto", help="Weights dtype.")
    ap.add_argument("--threads", type=int, default=None, help="CPU thread count for torch.")
    ap.add_argument("--part", type=str, default=None, help="Suite mode: generate only this part id (or comma-separated ids).")
    ap.add_argument("--max-parts", type=int, default=None, help="Suite mode: generate at most N missing parts in this run.")
    ap.add_argument("--time-budget-s", type=float, default=None, help="Optional wall-clock budget in seconds; stops before starting a part unlikely to fit.")
    ap.add_argument("--force", action="store_true", help="Regenerate even if a part WAV already exists on disk.")
    ap.add_argument("--assemble-only", action="store_true", help="Suite mode: assemble existing part WAVs into the full suite without running inference.")
    ap.add_argument("--dry-run", action="store_true", help="Validate config and print resolved params/plan only.")
    return ap.parse_args(argv)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _wav_metadata(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.stat().st_size <= 44:
        return None
    try:
        with wave.open(str(path), "rb") as w:
            sr = int(w.getframerate())
            ch = int(w.getnchannels())
            nf = int(w.getnframes())
            sw = int(w.getsampwidth())
        if sr <= 0 or ch <= 0 or nf <= 0:
            return None
        return {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sample_rate": sr,
            "channels": ch,
            "sampwidth": sw,
            "num_samples": nf,
            "duration_s": round(nf / float(sr), 3),
            "sha256": _sha256(path),
        }
    except Exception:
        return None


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


def _read_pcm16_wav(path: Path) -> tuple[list[float], int, int]:
    """Read a PCM-16 WAV file into interleaved float32-range [-1, 1] list (stdlib-only fallback)."""
    with wave.open(str(path), "rb") as w:
        ch = int(w.getnchannels())
        sr = int(w.getframerate())
        sw = int(w.getsampwidth())
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"Unsupported sample width {sw} in {path}; expected 16-bit PCM WAV")
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    scale = 1.0 / 32768.0
    return [s * scale for s in samples], sr, ch


def _write_pcm16_wav_atomic(path: Path, samples_flat: list[float], sample_rate: int, channels: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pcm = array.array("h", (max(-32768, min(32767, int(round(x * 32767.0)))) for x in samples_flat))
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    os.replace(tmp, path)


def assemble_suite_wav(
    part_wavs: list[Path],
    out_wav: Path,
    crossfade_s: float = 1.5,
    target_peak_dbfs: float = -1.0,
) -> dict[str, Any]:
    """Concatenate ordered part WAVs with equal-power attacca crossfades and gentle peak normalization.

    Uses numpy/soundfile when available and falls back to pure stdlib wave+array so
    assembly and unit tests work in minimal Python environments too.
    """
    if not part_wavs:
        raise ValueError("No part WAVs provided for suite assembly")
    for p in part_wavs:
        if not p.is_file():
            raise FileNotFoundError(f"Missing part WAV for assembly: {p}")

    try:
        import numpy as np
        import soundfile as sf

        chunks: list[Any] = []
        sample_rate: int | None = None
        channels: int | None = None
        for p in part_wavs:
            data, sr = sf.read(str(p), dtype="float32", always_2d=True)
            if sample_rate is None:
                sample_rate = int(sr)
                channels = int(data.shape[1])
            elif int(sr) != sample_rate or int(data.shape[1]) != channels:
                raise ValueError(
                    f"Part format mismatch in {p}: got {sr}Hz/{data.shape[1]}ch, "
                    f"expected {sample_rate}Hz/{channels}ch"
                )
            chunks.append(data)

        assert sample_rate is not None and channels is not None
        xfade_frames = max(0, int(round(crossfade_s * sample_rate)))
        assembled = chunks[0]
        for nxt in chunks[1:]:
            cf = min(xfade_frames, assembled.shape[0] // 2, nxt.shape[0] // 2)
            if cf > 0:
                t = np.linspace(0.0, 0.5 * math.pi, cf, dtype=np.float32)[:, None]
                fade_out = np.cos(t)
                fade_in = np.sin(t)
                overlap = assembled[-cf:] * fade_out + nxt[:cf] * fade_in
                assembled = np.concatenate([assembled[:-cf], overlap, nxt[cf:]], axis=0)
            else:
                assembled = np.concatenate([assembled, nxt], axis=0)

        peak = float(np.max(np.abs(assembled))) if assembled.size else 0.0
        target_linear = 10.0 ** (target_peak_dbfs / 20.0)
        if peak > target_linear and peak > 1e-12:
            assembled = assembled * (target_linear / peak)
        assembled = np.clip(assembled, -1.0, 1.0)

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_wav.with_suffix(out_wav.suffix + ".tmp")
        sf.write(str(tmp), assembled, sample_rate, subtype="PCM_16", format="WAV")
        os.replace(tmp, out_wav)
        stats = _audio_stats(assembled, sample_rate)
    except ImportError:
        sample_rate = None
        channels = None
        assembled_list: list[float] = []
        for idx, p in enumerate(part_wavs):
            data_flat, sr, ch = _read_pcm16_wav(p)
            if sample_rate is None:
                sample_rate = sr
                channels = ch
                assembled_list = data_flat
                continue
            if sr != sample_rate or ch != channels:
                raise ValueError(
                    f"Part format mismatch in {p}: got {sr}Hz/{ch}ch, expected {sample_rate}Hz/{channels}ch"
                )
            xfade_frames = max(0, int(round(crossfade_s * sample_rate)))
            prev_frames = len(assembled_list) // channels
            next_frames = len(data_flat) // channels
            cf = min(xfade_frames, prev_frames // 2, next_frames // 2)
            if cf > 0:
                cf_samples = cf * channels
                tail_start = len(assembled_list) - cf_samples
                for f in range(cf):
                    angle = (0.5 * math.pi * f) / max(1, cf - 1) if cf > 1 else 0.0
                    fo = math.cos(angle)
                    fi = math.sin(angle)
                    for c in range(channels):
                        assembled_list[tail_start + f * channels + c] = (
                            assembled_list[tail_start + f * channels + c] * fo
                            + data_flat[f * channels + c] * fi
                        )
                assembled_list.extend(data_flat[cf_samples:])
            else:
                assembled_list.extend(data_flat)

        assert sample_rate is not None and channels is not None
        peak = max((abs(x) for x in assembled_list), default=0.0)
        target_linear = 10.0 ** (target_peak_dbfs / 20.0)
        if peak > target_linear and peak > 1e-12:
            gain = target_linear / peak
            assembled_list = [max(-1.0, min(1.0, x * gain)) for x in assembled_list]
        _write_pcm16_wav_atomic(out_wav, assembled_list, sample_rate, channels)
        num_samples = len(assembled_list) // channels
        peak_after = max((abs(x) for x in assembled_list), default=0.0)
        rms = math.sqrt(sum(x * x for x in assembled_list) / max(1, len(assembled_list))) if assembled_list else 0.0
        stats = {
            "sample_rate": sample_rate,
            "channels": channels,
            "num_samples": num_samples,
            "duration_s": round(num_samples / float(sample_rate), 3) if sample_rate else 0.0,
            "peak_linear": round(peak_after, 6),
            "peak_dbfs": round(20.0 * math.log10(peak_after), 2) if peak_after > 1e-12 else -120.0,
            "rms_dbfs": round(20.0 * math.log10(rms), 2) if rms > 1e-12 else -120.0,
        }

    latest_wav = out_wav.parent / "latest.wav"
    if latest_wav != out_wav:
        shutil.copy2(out_wav, latest_wav)

    return {
        "path": str(out_wav),
        "latest_path": str(latest_wav),
        "size_bytes": out_wav.stat().st_size,
        "sha256": _sha256(out_wav),
        "parts_count": len(part_wavs),
        "crossfade_s": crossfade_s,
        **stats,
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
        return s.split("/", 1)[0].strip() or s
    return s


def _resolve_part_spec(cfg: dict[str, Any], part: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    duration = float(args.duration if args.duration is not None else part.get("audio_duration", cfg.get("audio_duration", 60.0)))
    steps = int(args.steps if args.steps is not None else part.get("num_inference_steps", cfg.get("num_inference_steps", 8)))
    seed = int(args.seed if args.seed is not None else part.get("seed", cfg.get("seed", 42)))
    return {
        "id": str(part["id"]),
        "chapter": part.get("chapter"),
        "title": str(part.get("title") or part["id"]),
        "midi_reference": part.get("midi_reference"),
        "prompt": str(part["prompt"]),
        "lyrics": str(part.get("lyrics", cfg.get("lyrics", "[Instrumental]"))),
        "vocal_language": str(part.get("vocal_language", cfg.get("vocal_language", "en"))),
        "task_type": str(part.get("task_type", cfg.get("task_type", "text2music"))),
        "bpm": part.get("bpm", cfg.get("bpm")),
        "keyscale": part.get("keyscale", cfg.get("keyscale")),
        "timesignature": _normalize_timesignature(part.get("timesignature", cfg.get("timesignature"))),
        "audio_duration_s": duration,
        "num_inference_steps": steps,
        "guidance_scale": float(part.get("guidance_scale", cfg.get("guidance_scale", 1.0))),
        "shift": float(part.get("shift", cfg.get("shift", 3.0))),
        "seed": seed,
        "est_air_cpu_s": round(duration * AIR_CPU_SEC_PER_AUDIO_SEC, 1),
    }


def _select_part_ids(all_parts: list[dict[str, Any]], part_arg: str | None) -> list[str]:
    all_ids = [str(p["id"]) for p in all_parts]
    if not part_arg:
        return all_ids
    requested = [x.strip() for x in part_arg.split(",") if x.strip()]
    unknown = [x for x in requested if x not in all_ids]
    if unknown:
        raise ValueError(f"Unknown --part id(s): {unknown}. Available: {all_ids}")
    return requested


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


def _run_one_generation(
    pipe: Any,
    torch_mod: Any,
    device: str,
    dtype_name: str,
    spec: dict[str, Any],
    out_wav: Path,
) -> tuple[dict[str, Any], float, str | None, str]:
    import soundfile as sf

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
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_wav.with_suffix(out_wav.suffix + ".tmp")
    sf.write(str(tmp_wav), audio_np, sample_rate, subtype="PCM_16", format="WAV")
    os.replace(tmp_wav, out_wav)

    stats = _audio_stats(audio_np, sample_rate)
    artifact = {
        "path": str(out_wav),
        "size_bytes": out_wav.stat().st_size,
        "sha256": _sha256(out_wav),
        **stats,
    }
    return artifact, gen_s, fallback_note, dtype_name


def _run_suite(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    track_id = str(cfg.get("id") or args.config.stem)
    model_id = str(args.model or cfg.get("model_id") or DEFAULT_MODEL_ID)
    out_dir = resolve_output_dir(args.output_dir, track_id)
    parts_dir = out_dir / "parts"
    crossfade_s = float(cfg.get("crossfade_s", 1.5))
    suite_filename = str(cfg.get("output_filename") or f"{track_id}_suite_ace_step_v15.wav")
    suite_wav = out_dir / suite_filename

    all_specs = [_resolve_part_spec(cfg, p, args) for p in cfg["parts"]]
    selected_ids = _select_part_ids(all_specs, args.part)

    part_status: list[dict[str, Any]] = []
    for sp in all_specs:
        pw = parts_dir / f"{sp['id']}.wav"
        meta = _wav_metadata(pw)
        part_status.append({
            "id": sp["id"],
            "chapter": sp["chapter"],
            "title": sp["title"],
            "keyscale": sp["keyscale"],
            "bpm": sp["bpm"],
            "timesignature": sp["timesignature"],
            "audio_duration_s": sp["audio_duration_s"],
            "est_air_cpu_s": sp["est_air_cpu_s"],
            "wav_path": str(pw),
            "exists": meta is not None,
            "selected": sp["id"] in selected_ids,
        })

    total_audio_s = round(sum(sp["audio_duration_s"] for sp in all_specs), 2)
    est_assembled_s = round(max(0.0, total_audio_s - max(0, len(all_specs) - 1) * crossfade_s), 2)

    if args.dry_run:
        to_generate = [
            p["id"] for p in part_status if p["selected"] and (args.force or not p["exists"])
        ]
        if args.max_parts is not None:
            to_generate = to_generate[: max(0, args.max_parts)]
        payload = {
            "dry_run": True,
            "mode": "suite",
            "track_id": track_id,
            "title": cfg.get("title", track_id),
            "model_id": model_id,
            "config_path": str(args.config.resolve()),
            "output_dir": str(out_dir),
            "parts_dir": str(parts_dir),
            "suite_wav": str(suite_wav),
            "crossfade_s": crossfade_s,
            "parts_total": len(all_specs),
            "total_raw_audio_s": total_audio_s,
            "est_assembled_audio_s": est_assembled_s,
            "est_total_air_cpu_s": round(total_audio_s * AIR_CPU_SEC_PER_AUDIO_SEC, 1),
            "to_generate": to_generate,
            "parts": part_status,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    t_start = time.time()
    generated_now: list[dict[str, Any]] = []
    skipped_existing: list[str] = []
    stopped_by_budget = False
    host_info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    load_s = 0.0

    if not args.assemble_only:
        pending_specs: list[dict[str, Any]] = []
        for sp in all_specs:
            if sp["id"] not in selected_ids:
                continue
            pw = parts_dir / f"{sp['id']}.wav"
            if not args.force and _wav_metadata(pw) is not None:
                skipped_existing.append(sp["id"])
                continue
            pending_specs.append(sp)

        if args.max_parts is not None:
            pending_specs = pending_specs[: max(0, args.max_parts)]

        if pending_specs:
            pipe, torch_mod, device, dtype_name, threads, load_s = _load_pipeline(
                model_id, args, str(cfg.get("dtype", "bfloat16"))
            )
            host_info.update({
                "torch": torch_mod.__version__,
                "device": device,
                "dtype": dtype_name,
                "cpu_threads": threads,
            })

            for sp in pending_specs:
                if args.time_budget_s is not None and generated_now:
                    elapsed = time.time() - t_start
                    remaining = args.time_budget_s - elapsed
                    if remaining < sp["est_air_cpu_s"] * 0.85:
                        print(
                            f"[ace-step] stopping before {sp['id']} (remaining budget {remaining:.0f}s "
                            f"< est {sp['est_air_cpu_s']:.0f}s)",
                            flush=True,
                        )
                        stopped_by_budget = True
                        break

                pw = parts_dir / f"{sp['id']}.wav"
                print(
                    f"[ace-step] generating part {sp['id']} ({sp['keyscale']}, {sp['bpm']} BPM, "
                    f"{sp['audio_duration_s']}s, seed={sp['seed']})",
                    flush=True,
                )
                art, gen_s, fallback_note, dtype_name = _run_one_generation(
                    pipe, torch_mod, device, dtype_name, sp, pw
                )
                part_meta = {
                    "ok": True,
                    "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "host": host_info,
                    "part": sp,
                    "timing_s": {"generate": gen_s},
                    "fallback": fallback_note,
                    "artifact": art,
                }
                _write_json(parts_dir / f"{sp['id']}.json", part_meta)
                generated_now.append({
                    "id": sp["id"],
                    "title": sp["title"],
                    "keyscale": sp["keyscale"],
                    "generate_s": gen_s,
                    "artifact": art,
                    "fallback": fallback_note,
                })
                print(
                    f"[ace-step] saved part {pw} ({art['size_bytes']} bytes, "
                    f"{art['duration_s']}s, gen={gen_s}s)",
                    flush=True,
                )

    existing_parts: list[str] = []
    missing_parts: list[str] = []
    part_wavs_ordered: list[Path] = []
    for sp in all_specs:
        pw = parts_dir / f"{sp['id']}.wav"
        if _wav_metadata(pw) is not None:
            existing_parts.append(sp["id"])
            part_wavs_ordered.append(pw)
        else:
            missing_parts.append(sp["id"])

    suite_artifact = None
    if not missing_parts:
        print(
            f"[ace-step] all {len(all_specs)} parts present; assembling full suite -> {suite_wav} "
            f"(crossfade={crossfade_s}s)",
            flush=True,
        )
        suite_artifact = assemble_suite_wav(part_wavs_ordered, suite_wav, crossfade_s=crossfade_s)
    elif args.assemble_only:
        raise FileNotFoundError(f"Cannot assemble suite; missing parts: {missing_parts}")

    summary = {
        "ok": True,
        "mode": "suite",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": host_info,
        "suite": {
            "track_id": track_id,
            "title": cfg.get("title", track_id),
            "model_id": model_id,
            "config_path": str(args.config.resolve()),
            "output_dir": str(out_dir),
            "parts_dir": str(parts_dir),
            "suite_wav": str(suite_wav),
            "parts_total": len(all_specs),
            "parts_done": existing_parts,
            "parts_remaining": missing_parts,
            "suite_complete": len(missing_parts) == 0,
            "stopped_by_budget": stopped_by_budget,
        },
        "timing_s": {
            "load": load_s,
            "generate": round(sum(g["generate_s"] for g in generated_now), 2),
            "total": round(time.time() - t_start, 2),
        },
        "generated_now": generated_now,
        "skipped_existing": skipped_existing,
        "artifact": suite_artifact,
    }

    _write_json(out_dir / "metadata.json", summary)
    if args.summary_json:
        _write_json(args.summary_json, summary)

    print(
        f"[ace-step] suite progress: {len(existing_parts)}/{len(all_specs)} parts ready "
        f"(generated_now={len(generated_now)}, remaining={len(missing_parts)}, "
        f"complete={len(missing_parts) == 0})",
        flush=True,
    )
    return 0


def _run_single(cfg: dict[str, Any], args: argparse.Namespace) -> int:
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
    print(f"[ace-step] model loaded in {load_s}s; generating {duration}s ({steps} steps, seed={seed})", flush=True)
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
    art, gen_s, fallback_note, dtype_name = _run_one_generation(pipe, torch_mod, device, dtype_name, spec, out_wav)
    latest_wav = out_dir / "latest.wav"
    if latest_wav != out_wav:
        shutil.copy2(out_wav, latest_wav)
    art["latest_path"] = str(latest_wav)

    summary = {
        "ok": True,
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
        f"[ace-step] saved {out_wav} ({art['size_bytes']} bytes, "
        f"{art['duration_s']}s @ {art['sample_rate']} Hz, peak {art['peak_dbfs']} dBFS, "
        f"gen={gen_s}s, total={summary['timing_s']['total']}s)",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if is_suite_config(cfg):
        return _run_suite(cfg, args)
    return _run_single(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
