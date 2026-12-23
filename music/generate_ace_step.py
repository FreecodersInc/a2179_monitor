#!/usr/bin/env python3
"""Generate instrumental music with ACE-Step v1.5 (Diffusers) on CPU or GPU.

Supports both single-track configs and multi-part suite configs (e.g. the 7-segment
"Тот, кто остался" suite in music/tot_kto_ostalsya.json). In suite mode:
  - each part is normalized to uniform format & loudness (48 kHz stereo, -18 dBFS RMS,
    -1 dBFS peak ceiling) and saved losslessly as PCM-16 WAV under <out_dir>/parts/,
  - a 192 kbps stereo MP3 copy is encoded alongside each part WAV for instant Telegram
    delivery (ffmpeg -> lame -> soundfile/libsndfile),
  - once all parts are present, the ordered lossless WAVs are assembled with 1.5 s
    equal-power (cos/sin) attacca crossfades into the full suite WAV + MP3.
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
import wave
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID = "ACE-Music/acestep-v15-xl-turbo-diffusers"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "tot_kto_ostalsya.json"
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_CHANNELS = 2
DEFAULT_TARGET_RMS_DBFS = -18.0
DEFAULT_TARGET_PEAK_DBFS = -1.0
DEFAULT_CROSSFADE_S = 1.5
DEFAULT_BITRATE_KBPS = 192
DEFAULT_INSTRUMENTAL_LYRICS = "[Instrumental]"
DEFAULT_INSTRUMENTAL_LANGUAGE = "unknown"


def load_config(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a JSON object: {path}")
    if "parts" in data:
        parts = data["parts"]
        if not isinstance(parts, list) or not parts:
            raise ValueError(f"Config 'parts' must be a non-empty list: {path}")
        seen: set[str] = set()
        for idx, part in enumerate(parts):
            if not isinstance(part, dict):
                raise ValueError(f"Part #{idx} must be a JSON object: {path}")
            pid = str(part.get("id", "")).strip()
            if not pid:
                raise ValueError(f"Part #{idx} missing 'id': {path}")
            if pid in seen:
                raise ValueError(f"Duplicate part id '{pid}': {path}")
            seen.add(pid)
            if not str(part.get("prompt", "")).strip():
                raise ValueError(f"Part '{pid}' missing 'prompt': {path}")
    elif not str(data.get("prompt", "")).strip():
        raise ValueError(f"Config missing 'prompt' (or 'parts'): {path}")
    return data


def is_suite_config(cfg: dict[str, Any]) -> bool:
    return isinstance(cfg.get("parts"), list) and len(cfg["parts"]) > 0


def resolve_output_dir(raw: str | None, track_id: str) -> Path:
    if raw:
        return Path(os.path.expanduser(raw)).resolve()
    return (Path.home() / ".a2179_monitor" / "music" / track_id).resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate music with ACE-Step v1.5 Diffusers pipeline.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to JSON track/suite spec.")
    ap.add_argument("--output-dir", type=str, default=None, help="Directory for WAV/MP3 + metadata.json.")
    ap.add_argument("--summary-json", type=Path, default=None, help="Optional path for compact CI summary JSON.")
    ap.add_argument("--model", type=str, default=None, help="Override HuggingFace model id.")
    ap.add_argument("--duration", type=float, default=None, help="Override audio_duration (seconds).")
    ap.add_argument("--steps", type=int, default=None, help="Override num_inference_steps.")
    ap.add_argument("--seed", type=int, default=None, help="Override RNG seed.")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"], help="Compute device.")
    ap.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float32", "float16"], help="Torch dtype.")
    ap.add_argument("--part", type=str, default=None, help="Suite mode: generate only this part id (or comma-separated ids).")
    ap.add_argument("--force", action="store_true", help="Suite mode: regenerate selected part(s) even if WAV already exists.")
    ap.add_argument("--assemble-only", action="store_true", help="Suite mode: skip generation and assemble existing part WAVs.")
    ap.add_argument("--crossfade-s", type=float, default=None, help="Suite mode: equal-power crossfade seconds between parts.")
    ap.add_argument("--bitrate-kbps", type=int, default=None, help="MP3 bitrate in kbps for part/suite MP3 copies (default 192).")
    ap.add_argument(
        "--time-budget-s",
        type=float,
        default=None,
        help="Optional wall-clock budget in seconds; stops cleanly before starting another part when exceeded.",
    )
    ap.add_argument("--dry-run", action="store_true", help="Validate config and print plan without loading the model.")
    return ap.parse_args(argv)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _wav_metadata(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with wave.open(str(path), "rb") as w:
            frames = int(w.getnframes())
            sr = int(w.getframerate())
            ch = int(w.getnchannels())
        if frames <= 0 or sr <= 0:
            return None
        return {
            "path": str(path),
            "format": "wav",
            "sample_rate": sr,
            "channels": ch,
            "frames": frames,
            "duration_s": round(frames / float(sr), 3),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
    except Exception:
        return None


def _audio_stats(samples_2d: Any, sample_rate: int) -> dict[str, Any]:
    """Compute basic sanity stats (duration, channels, peak, rms, dBFS) on [frames, channels] float array."""
    import numpy as np

    arr = np.asarray(samples_2d, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    frames, channels = int(arr.shape[0]), int(arr.shape[1])
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    rms_dbfs = round(20.0 * math.log10(max(rms, 1e-12)), 2)
    peak_dbfs = round(20.0 * math.log10(max(peak, 1e-12)), 2)
    return {
        "sample_rate": int(sample_rate),
        "channels": channels,
        "frames": frames,
        "duration_s": round(frames / float(sample_rate), 3) if sample_rate > 0 else 0.0,
        "peak": round(peak, 6),
        "peak_dbfs": peak_dbfs,
        "rms": round(rms, 6),
        "rms_dbfs": rms_dbfs,
        "is_silent": peak < 1e-4,
    }


def normalize_audio_array(
    samples_2d: Any,
    sample_rate: int,
    *,
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
    target_channels: int = DEFAULT_CHANNELS,
    target_rms_dbfs: float = DEFAULT_TARGET_RMS_DBFS,
    target_peak_dbfs: float = DEFAULT_TARGET_PEAK_DBFS,
) -> tuple[Any, int, dict[str, Any]]:
    """Standardize channels, sample rate, RMS loudness, and peak ceiling for seamless part joining."""
    import numpy as np

    arr = np.asarray(samples_2d, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim > 2:
        arr = arr.reshape(-1, arr.shape[-1])

    # Match channel count (default stereo 2ch)
    cur_ch = int(arr.shape[1])
    if cur_ch != target_channels:
        if cur_ch == 1 and target_channels == 2:
            arr = np.repeat(arr, 2, axis=1)
        elif cur_ch > target_channels:
            arr = arr[:, :target_channels]
        else:
            pad = np.repeat(arr[:, -1:], target_channels - cur_ch, axis=1)
            arr = np.concatenate([arr, pad], axis=1)

    # Match sample rate (default 48000 Hz)
    sr = int(sample_rate)
    resampled = False
    if sr > 0 and target_sample_rate > 0 and sr != target_sample_rate and arr.shape[0] > 1:
        new_frames = max(1, int(round(arr.shape[0] * (target_sample_rate / float(sr)))))
        old_idx = np.linspace(0.0, arr.shape[0] - 1, num=arr.shape[0], dtype=np.float64)
        new_idx = np.linspace(0.0, arr.shape[0] - 1, num=new_frames, dtype=np.float64)
        out_cols = [np.interp(new_idx, old_idx, arr[:, c]).astype(np.float32) for c in range(arr.shape[1])]
        arr = np.stack(out_cols, axis=1)
        sr = int(target_sample_rate)
        resampled = True

    # Loudness matching: RMS target with safe gain clamp and peak ceiling
    raw_rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    raw_peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    gain = 1.0
    if raw_rms > 1e-6 and raw_peak > 1e-6:
        target_rms_lin = 10.0 ** (target_rms_dbfs / 20.0)
        target_peak_lin = 10.0 ** (target_peak_dbfs / 20.0)
        desired_gain = target_rms_lin / raw_rms
        max_peak_gain = target_peak_lin / raw_peak
        gain = min(max(desired_gain, 0.1), 10.0, max_peak_gain)
        arr = arr * float(gain)

    arr = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)
    norm_info = {
        "resampled": resampled,
        "target_sample_rate": int(target_sample_rate),
        "target_channels": int(target_channels),
        "target_rms_dbfs": float(target_rms_dbfs),
        "target_peak_dbfs": float(target_peak_dbfs),
        "applied_gain_db": round(20.0 * math.log10(max(gain, 1e-12)), 2),
    }
    return arr, sr, norm_info


def _normalize_pcm_flat(
    samples_flat: list[float],
    channels: int,
    *,
    target_rms_dbfs: float = DEFAULT_TARGET_RMS_DBFS,
    target_peak_dbfs: float = DEFAULT_TARGET_PEAK_DBFS,
) -> list[float]:
    """Pure-stdlib RMS + peak ceiling normalization matching normalize_audio_array."""
    if not samples_flat:
        return samples_flat
    sum_sq = sum(x * x for x in samples_flat)
    rms = math.sqrt(sum_sq / float(len(samples_flat)))
    peak = max(abs(x) for x in samples_flat)
    if rms <= 1e-6 or peak <= 1e-6:
        return samples_flat
    target_rms_lin = 10.0 ** (target_rms_dbfs / 20.0)
    target_peak_lin = 10.0 ** (target_peak_dbfs / 20.0)
    gain = min(max(target_rms_lin / rms, 0.1), 10.0, target_peak_lin / peak)
    if abs(gain - 1.0) < 1e-6:
        return samples_flat
    return [max(-1.0, min(1.0, x * gain)) for x in samples_flat]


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


def encode_wav_to_mp3(
    wav_path: Path,
    mp3_path: Path,
    *,
    bitrate_kbps: int = DEFAULT_BITRATE_KBPS,
    sf_mod: Any = None,
) -> dict[str, Any]:
    """Encode a lossless WAV file to a 192 kbps stereo MP3 copy, keeping the WAV intact.

    Tries ffmpeg (libmp3lame) -> lame -> soundfile/libsndfile built-in MP3.
    Never deletes or modifies wav_path.
    """
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = mp3_path.with_suffix(".tmp.mp3")
    attempts: list[dict[str, Any]] = []
    encoder_used: str | None = None

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-y", "-i", str(wav_path), "-vn", "-c:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k", str(tmp_mp3)]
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
            cmd = [lame, "--silent", "-b", str(bitrate_kbps), str(wav_path), str(tmp_mp3)]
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
            if sf_mod is None:
                import soundfile as sf_mod
            data, sr = sf_mod.read(str(wav_path), dtype="float32", always_2d=True)
            sf_mod.write(str(tmp_mp3), data, int(sr), format="MP3", subtype="MPEG_LAYER_III")
            ok = tmp_mp3.is_file() and tmp_mp3.stat().st_size > 0
            attempts.append({"encoder": "soundfile_mp3", "ok": ok})
            if ok:
                encoder_used = "soundfile_mp3"
        except Exception as exc:
            attempts.append({"encoder": "soundfile_mp3", "error": f"{type(exc).__name__}: {exc}"})

    if encoder_used is not None:
        os.replace(tmp_mp3, mp3_path)
        return {
            "ok": True,
            "path": str(mp3_path),
            "format": "mp3",
            "encoder": encoder_used,
            "bitrate_kbps": int(bitrate_kbps),
            "size_bytes": mp3_path.stat().st_size,
            "sha256": _sha256(mp3_path),
            "attempts": attempts,
        }

    try:
        if tmp_mp3.exists():
            tmp_mp3.unlink()
    except OSError:
        pass
    return {
        "ok": False,
        "path": str(mp3_path),
        "format": "mp3",
        "bitrate_kbps": int(bitrate_kbps),
        "attempts": attempts,
    }


def assemble_suite_wav(
    part_wavs: list[Path],
    out_wav: Path,
    crossfade_s: float = DEFAULT_CROSSFADE_S,
    target_rms_dbfs: float = DEFAULT_TARGET_RMS_DBFS,
    target_peak_dbfs: float = DEFAULT_TARGET_PEAK_DBFS,
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
    target_channels: int = DEFAULT_CHANNELS,
) -> dict[str, Any]:
    """Concatenate ordered part WAVs with per-part loudness matching and equal-power attacca crossfades.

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
            data, sr, _ = normalize_audio_array(
                data,
                int(sr),
                target_sample_rate=target_sample_rate,
                target_channels=target_channels,
                target_rms_dbfs=target_rms_dbfs,
                target_peak_dbfs=target_peak_dbfs,
            )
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
        flat_chunks: list[list[float]] = []
        for p in part_wavs:
            flat, sr, ch = _read_pcm16_wav(p)
            if sample_rate is None:
                sample_rate, channels = sr, ch
            elif sr != sample_rate or ch != channels:
                raise ValueError(f"Part format mismatch in {p}: got {sr}Hz/{ch}ch, expected {sample_rate}Hz/{channels}ch")
            flat = _normalize_pcm_flat(
                flat,
                ch,
                target_rms_dbfs=target_rms_dbfs,
                target_peak_dbfs=target_peak_dbfs,
            )
            flat_chunks.append(flat)

        assert sample_rate is not None and channels is not None
        xfade_frames = max(0, int(round(crossfade_s * sample_rate)))
        assembled_flat = list(flat_chunks[0])
        for nxt in flat_chunks[1:]:
            cur_frames = len(assembled_flat) // channels
            nxt_frames = len(nxt) // channels
            cf = min(xfade_frames, cur_frames // 2, nxt_frames // 2)
            if cf > 0:
                tail_start = (cur_frames - cf) * channels
                overlap: list[float] = []
                denom = float(max(cf - 1, 1))
                for i in range(cf):
                    angle = 0.5 * math.pi * (i / denom)
                    fo = math.cos(angle)
                    fi = math.sin(angle)
                    base_a = tail_start + i * channels
                    base_b = i * channels
                    for c in range(channels):
                        overlap.append(assembled_flat[base_a + c] * fo + nxt[base_b + c] * fi)
                assembled_flat = assembled_flat[:tail_start] + overlap + nxt[cf * channels :]
            else:
                assembled_flat.extend(nxt)

        peak = max((abs(x) for x in assembled_flat), default=0.0)
        target_linear = 10.0 ** (target_peak_dbfs / 20.0)
        if peak > target_linear and peak > 1e-12:
            scale = target_linear / peak
            assembled_flat = [max(-1.0, min(1.0, x * scale)) for x in assembled_flat]
        else:
            assembled_flat = [max(-1.0, min(1.0, x)) for x in assembled_flat]

        _write_pcm16_wav_atomic(out_wav, assembled_flat, sample_rate, channels)
        frames = len(assembled_flat) // channels
        sum_sq = sum(x * x for x in assembled_flat)
        rms = math.sqrt(sum_sq / float(max(len(assembled_flat), 1)))
        final_peak = max((abs(x) for x in assembled_flat), default=0.0)
        stats = {
            "sample_rate": sample_rate,
            "channels": channels,
            "frames": frames,
            "duration_s": round(frames / float(sample_rate), 3) if sample_rate > 0 else 0.0,
            "peak": round(final_peak, 6),
            "peak_dbfs": round(20.0 * math.log10(max(final_peak, 1e-12)), 2),
            "rms": round(rms, 6),
            "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
            "is_silent": final_peak < 1e-4,
        }

    return {
        "path": str(out_wav),
        "format": "wav",
        "parts_count": len(part_wavs),
        "crossfade_s": round(float(crossfade_s), 3),
        "target_rms_dbfs": float(target_rms_dbfs),
        "target_peak_dbfs": float(target_peak_dbfs),
        "size_bytes": out_wav.stat().st_size,
        "sha256": _sha256(out_wav),
        **stats,
    }


def _ensure_torch_compat(torch_mod: Any) -> None:
    """Shim torch>=2.4 attributes that diffusers>=0.38 expects on torch==2.2.2 (macOS x86_64)."""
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

    if hasattr(torch_mod, "backends") and not hasattr(torch_mod.backends, "xpu"):
        class _XPUBackendStub:
            @staticmethod
            def is_available() -> bool:
                return False

        torch_mod.backends.xpu = _XPUBackendStub()

    _ensure_distributed_device_mesh(torch_mod)
    _ensure_weight_norm_default_dim(torch_mod)
    _ensure_sdpa_enable_gqa(torch_mod)


def _ensure_distributed_device_mesh(torch_mod: Any) -> None:
    """Expose torch.distributed.device_mesh (DeviceMesh stub if missing) for diffusers on torch 2.2.2 macOS."""
    dist = getattr(torch_mod, "distributed", None)
    if dist is None or hasattr(dist, "device_mesh"):
        return
    try:
        import importlib

        dist.device_mesh = importlib.import_module("torch.distributed.device_mesh")
        if hasattr(dist.device_mesh, "DeviceMesh"):
            return
    except Exception:
        pass
    import types

    mod = types.ModuleType("torch.distributed.device_mesh")

    class DeviceMesh:  # noqa: D401 - placeholder, never instantiated on single-device runs
        """Stub DeviceMesh for torch builds without distributed support."""

    def init_device_mesh(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("torch.distributed.device_mesh is unavailable in this torch build")

    mod.DeviceMesh = DeviceMesh
    mod.init_device_mesh = init_device_mesh
    sys.modules["torch.distributed.device_mesh"] = mod
    dist.device_mesh = mod


def _ensure_weight_norm_default_dim(torch_mod: Any) -> None:
    """torch==2.2.2 registers the aten._weight_norm_interface decomposition as
    (x, y, dim) without the schema default dim=0. When diffusers builds the
    Oobleck VAE on the meta device (low_cpu_mem_usage), weight_norm(conv) with dim=0
    reaches that Python decomposition without dim and fails with
    "TypeError: _weight_norm_interface() missing 1 required positional argument: 'dim'".
    Restore the schema default in-place on all registered references (decomposition_table,
    meta_table, and decomps._weight_norm_interface) so already-bound Meta dispatchers see it."""
    try:
        import torch._decomp as decomp_mod
        import torch._decomp.decompositions as decomps
    except Exception:  # pragma: no cover - torch builds without _decomp
        return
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


def _ensure_sdpa_enable_gqa(torch_mod: Any) -> None:
    """torch.nn.functional.scaled_dot_product_attention gained enable_gqa only in
    torch 2.5. diffusers 0.38.0 native attention (AceStep transformer) passes it
    or calls SDPA with mismatched GQA head counts (q=16, k/v=8) on torch==2.2.2.
    Wrap SDPA: drop enable_gqa and repeat K/V heads whenever head counts differ."""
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
    if getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available():
        return "mps"
    return "cpu"


def _pick_dtype(requested: str, cfg_dtype: str, torch_mod: Any) -> tuple[str, Any]:
    name = requested if requested != "auto" else cfg_dtype
    if name not in ("bfloat16", "float32", "float16"):
        name = "bfloat16"
    return name, getattr(torch_mod, name)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _normalize_timesignature(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if "/" in text:
        text = text.split("/", 1)[0].strip()
    return text or None


def _resolve_part_spec(cfg: dict[str, Any], part: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    instrumental = bool(part.get("instrumental", cfg.get("instrumental", False)))
    if instrumental:
        lyrics = DEFAULT_INSTRUMENTAL_LYRICS
        vocal_language = DEFAULT_INSTRUMENTAL_LANGUAGE
    else:
        lyrics = str(part.get("lyrics", cfg.get("lyrics", DEFAULT_INSTRUMENTAL_LYRICS)))
        vocal_language = str(part.get("vocal_language", cfg.get("vocal_language", DEFAULT_INSTRUMENTAL_LANGUAGE)))
    return {
        "id": str(part["id"]).strip(),
        "chapter": part.get("chapter"),
        "title": str(part.get("title") or part["id"]),
        "midi_reference": part.get("midi_reference"),
        "join": part.get("join"),
        "instrumental": instrumental,
        "prompt": str(part["prompt"]).strip(),
        "lyrics": lyrics,
        "audio_duration_s": float(
            args.duration if args.duration is not None else part.get("audio_duration", cfg.get("audio_duration", 60.0))
        ),
        "bpm": part.get("bpm", cfg.get("bpm")),
        "keyscale": part.get("keyscale", cfg.get("keyscale")),
        "timesignature": _normalize_timesignature(part.get("timesignature", cfg.get("timesignature"))),
        "vocal_language": vocal_language,
        "num_inference_steps": int(
            args.steps if args.steps is not None else part.get("num_inference_steps", cfg.get("num_inference_steps", 8))
        ),
        "guidance_scale": float(part.get("guidance_scale", cfg.get("guidance_scale", 1.0))),
        "shift": float(part.get("shift", cfg.get("shift", 3.0))),
        "task_type": str(part.get("task_type", cfg.get("task_type", "text2music"))),
        "seed": int(args.seed if args.seed is not None else part.get("seed", cfg.get("seed", 42))),
    }


def _select_part_ids(all_parts: list[dict[str, Any]], part_arg: str | None) -> list[str]:
    all_ids = [str(p["id"]).strip() for p in all_parts]
    if not part_arg:
        return all_ids
    requested = [x.strip() for x in part_arg.split(",") if x.strip()]
    unknown = [x for x in requested if x not in all_ids]
    if unknown:
        raise ValueError(f"Unknown --part id(s): {unknown}. Available: {all_ids}")
    return [pid for pid in all_ids if pid in requested]


def _load_pipeline(model_id: str, args: argparse.Namespace, cfg_dtype: str) -> tuple[Any, Any, str, str, int | None, float]:
    import torch

    _ensure_torch_compat(torch)
    from diffusers import AceStepPipeline

    device = _pick_device(args.device, torch)
    dtype_name, torch_dtype = _pick_dtype(args.dtype, cfg_dtype, torch)
    t_load0 = time.time()
    print(f"[ace-step] loading {model_id} on device={device} dtype={dtype_name}...", flush=True)
    pipe = AceStepPipeline.from_pretrained(model_id, torch_dtype=torch_dtype)
    pipe = pipe.to(device)
    load_s = round(time.time() - t_load0, 2)
    sample_rate = getattr(getattr(pipe, "config", None), "sample_rate", None)
    if sample_rate is None:
        sample_rate = getattr(pipe, "sample_rate", None)
    print(f"[ace-step] pipeline loaded in {load_s}s", flush=True)
    return pipe, torch, device, dtype_name, (int(sample_rate) if sample_rate else None), load_s


def _run_one_generation(
    pipe: Any,
    torch_mod: Any,
    device: str,
    dtype_name: str,
    spec: dict[str, Any],
    out_wav: Path,
    *,
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
    target_channels: int = DEFAULT_CHANNELS,
    target_rms_dbfs: float = DEFAULT_TARGET_RMS_DBFS,
    target_peak_dbfs: float = DEFAULT_TARGET_PEAK_DBFS,
    mp3_path: Path | None = None,
    bitrate_kbps: int = DEFAULT_BITRATE_KBPS,
) -> tuple[dict[str, Any], dict[str, Any] | None, float, str | None, str]:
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
            fallback_note = f"bfloat16 on cpu failed ({exc}); retried in float32"
            print(f"[ace-step] {fallback_note}", flush=True)
            pipe = pipe.to(dtype=torch_mod.float32)
            dtype_name = "float32"
            call_kwargs["generator"] = torch_mod.Generator(device=device).manual_seed(int(spec["seed"]))
            with torch_mod.no_grad():
                output = pipe(**call_kwargs)
        else:
            raise
    gen_s = round(time.time() - t_gen0, 2)

    audio = output.audios[0]
    if hasattr(audio, "detach"):
        audio_np = audio.detach().cpu().float().numpy()
    else:
        import numpy as np

        audio_np = np.asarray(audio, dtype=np.float32)

    if audio_np.ndim == 2 and audio_np.shape[0] <= 4 and audio_np.shape[1] > audio_np.shape[0]:
        audio_np = audio_np.T

    sample_rate = getattr(output, "sample_rate", None)
    if sample_rate is None:
        sample_rate = getattr(getattr(pipe, "config", None), "sample_rate", None)
    if sample_rate is None:
        sample_rate = getattr(pipe, "sample_rate", None)
    if sample_rate is None:
        sample_rate = target_sample_rate
    sample_rate = int(sample_rate)

    audio_np, sample_rate, norm_info = normalize_audio_array(
        audio_np,
        sample_rate,
        target_sample_rate=target_sample_rate,
        target_channels=target_channels,
        target_rms_dbfs=target_rms_dbfs,
        target_peak_dbfs=target_peak_dbfs,
    )

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_wav.with_suffix(out_wav.suffix + ".tmp")
    sf.write(str(tmp_wav), audio_np, sample_rate, subtype="PCM_16", format="WAV")
    os.replace(tmp_wav, out_wav)

    stats = _audio_stats(audio_np, sample_rate)
    wav_artifact = {
        "path": str(out_wav),
        "format": "wav",
        "size_bytes": out_wav.stat().st_size,
        "sha256": _sha256(out_wav),
        "normalization": norm_info,
        **stats,
    }

    mp3_artifact: dict[str, Any] | None = None
    if mp3_path is not None:
        mp3_artifact = encode_wav_to_mp3(out_wav, mp3_path, bitrate_kbps=bitrate_kbps, sf_mod=sf)

    return wav_artifact, mp3_artifact, gen_s, fallback_note, dtype_name


def _run_suite(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    track_id = str(cfg.get("id") or args.config.stem)
    model_id = str(args.model or cfg.get("model_id") or DEFAULT_MODEL_ID)
    out_dir = resolve_output_dir(args.output_dir, track_id)
    parts_dir = out_dir / "parts"
    suite_wav = out_dir / str(cfg.get("output_filename") or f"{track_id}_suite_ace_step_v15.wav")
    suite_mp3 = suite_wav.with_suffix(".mp3")
    crossfade_s = float(args.crossfade_s if args.crossfade_s is not None else cfg.get("crossfade_s", DEFAULT_CROSSFADE_S))
    target_sample_rate = int(cfg.get("target_sample_rate", DEFAULT_SAMPLE_RATE))
    target_channels = int(cfg.get("target_channels", DEFAULT_CHANNELS))
    target_rms_dbfs = float(cfg.get("target_rms_dbfs", DEFAULT_TARGET_RMS_DBFS))
    target_peak_dbfs = float(cfg.get("target_peak_dbfs", DEFAULT_TARGET_PEAK_DBFS))
    bitrate_kbps = int(args.bitrate_kbps if args.bitrate_kbps is not None else cfg.get("part_mp3_bitrate_kbps", DEFAULT_BITRATE_KBPS))

    all_specs = [_resolve_part_spec(cfg, p, args) for p in cfg["parts"]]
    selected_ids = _select_part_ids(cfg["parts"], args.part)
    total_duration_s = round(sum(s["audio_duration_s"] for s in all_specs), 2)

    plan = {
        "mode": "suite",
        "track_id": track_id,
        "title": cfg.get("title", track_id),
        "model_id": model_id,
        "config_path": str(args.config.resolve()),
        "output_dir": str(out_dir),
        "parts_dir": str(parts_dir),
        "suite_wav": str(suite_wav),
        "suite_mp3": str(suite_mp3),
        "crossfade_s": crossfade_s,
        "target_sample_rate": target_sample_rate,
        "target_channels": target_channels,
        "target_rms_dbfs": target_rms_dbfs,
        "target_peak_dbfs": target_peak_dbfs,
        "bitrate_kbps": bitrate_kbps,
        "total_parts": len(all_specs),
        "total_duration_s": total_duration_s,
        "selected_parts": selected_ids,
        "assemble_only": bool(args.assemble_only),
        "force": bool(args.force),
        "time_budget_s": args.time_budget_s,
        "parts": [
            {
                "id": s["id"],
                "chapter": s["chapter"],
                "title": s["title"],
                "keyscale": s["keyscale"],
                "bpm": s["bpm"],
                "timesignature": s["timesignature"],
                "audio_duration_s": s["audio_duration_s"],
                "instrumental": s["instrumental"],
                "lyrics": s["lyrics"],
                "vocal_language": s["vocal_language"],
                "seed": s["seed"],
                "join": s["join"],
                "wav_path": str(parts_dir / f"{s['id']}.wav"),
                "mp3_path": str(parts_dir / f"{s['id']}.mp3"),
                "exists": (parts_dir / f"{s['id']}.wav").is_file(),
            }
            for s in all_specs
        ],
    }

    if args.dry_run:
        print(json.dumps({"ok": True, "dry_run": True, "plan": plan}, ensure_ascii=False, indent=2))
        if args.summary_json:
            _write_json(args.summary_json, {"ok": True, "dry_run": True, "plan": plan})
        return 0

    t_start = time.time()
    parts_dir.mkdir(parents=True, exist_ok=True)

    host_info = {
        "hostname": platform.node(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }

    to_generate: list[dict[str, Any]] = []
    skipped_existing: list[dict[str, Any]] = []
    if not args.assemble_only:
        for spec in all_specs:
            if spec["id"] not in selected_ids:
                continue
            part_wav = parts_dir / f"{spec['id']}.wav"
            part_mp3 = parts_dir / f"{spec['id']}.mp3"
            meta = None if args.force else _wav_metadata(part_wav)
            if meta is not None:
                mp3_info: dict[str, Any] | None = None
                if not part_mp3.is_file():
                    mp3_info = encode_wav_to_mp3(part_wav, part_mp3, bitrate_kbps=bitrate_kbps)
                else:
                    mp3_info = {
                        "ok": True,
                        "path": str(part_mp3),
                        "format": "mp3",
                        "bitrate_kbps": bitrate_kbps,
                        "size_bytes": part_mp3.stat().st_size,
                        "sha256": _sha256(part_mp3),
                        "reused": True,
                    }
                skipped_existing.append({"id": spec["id"], "artifact": meta, "mp3": mp3_info})
            else:
                to_generate.append(spec)

    generated_now: list[dict[str, Any]] = []
    stopped_by_budget = False
    load_s = 0.0

    if to_generate:
        pipe, torch_mod, device, dtype_name, _, load_s = _load_pipeline(
            model_id, args, str(cfg.get("dtype", "bfloat16"))
        )
        host_info["torch"] = getattr(torch_mod, "__version__", "unknown")
        host_info["device"] = device

        for idx, spec in enumerate(to_generate):
            elapsed = time.time() - t_start
            if args.time_budget_s is not None and args.time_budget_s > 0 and idx > 0 and elapsed >= args.time_budget_s:
                stopped_by_budget = True
                print(
                    f"[ace-step] time budget {args.time_budget_s}s reached after {round(elapsed, 1)}s; "
                    f"deferring remaining {len(to_generate) - idx} part(s) to next run.",
                    flush=True,
                )
                break

            part_wav = parts_dir / f"{spec['id']}.wav"
            part_mp3 = parts_dir / f"{spec['id']}.mp3"
            print(
                f"[ace-step] generating part {spec['id']} ({spec['title']}): "
                f"duration={spec['audio_duration_s']}s key={spec['keyscale']} bpm={spec['bpm']} "
                f"steps={spec['num_inference_steps']} seed={spec['seed']}...",
                flush=True,
            )
            wav_artifact, mp3_artifact, gen_s, fallback_note, dtype_name = _run_one_generation(
                pipe,
                torch_mod,
                device,
                dtype_name,
                spec,
                part_wav,
                target_sample_rate=target_sample_rate,
                target_channels=target_channels,
                target_rms_dbfs=target_rms_dbfs,
                target_peak_dbfs=target_peak_dbfs,
                mp3_path=part_mp3,
                bitrate_kbps=bitrate_kbps,
            )
            part_record = {
                "id": spec["id"],
                "chapter": spec["chapter"],
                "title": spec["title"],
                "keyscale": spec["keyscale"],
                "bpm": spec["bpm"],
                "timesignature": spec["timesignature"],
                "seed": spec["seed"],
                "dtype_used": dtype_name,
                "fallback_note": fallback_note,
                "generate_s": gen_s,
                "artifact": wav_artifact,
                "mp3": mp3_artifact,
            }
            _write_json(parts_dir / f"{spec['id']}.json", part_record)
            generated_now.append(part_record)
            print(
                f"[ace-step] part {spec['id']} done in {gen_s}s -> "
                f"wav={wav_artifact['path']} ({wav_artifact['duration_s']}s, rms={wav_artifact['rms_dbfs']} dBFS, "
                f"peak={wav_artifact['peak_dbfs']} dBFS, {wav_artifact['size_bytes']} B) "
                f"mp3_ok={bool(mp3_artifact and mp3_artifact.get('ok'))}",
                flush=True,
            )

    existing_parts: list[str] = []
    missing_parts: list[str] = []
    part_wavs_ordered: list[Path] = []
    for spec in all_specs:
        pw = parts_dir / f"{spec['id']}.wav"
        if _wav_metadata(pw) is not None:
            existing_parts.append(spec["id"])
            part_wavs_ordered.append(pw)
        else:
            missing_parts.append(spec["id"])

    suite_artifact: dict[str, Any] | None = None
    suite_mp3_artifact: dict[str, Any] | None = None
    if not missing_parts:
        print(
            f"[ace-step] all {len(all_specs)} parts ready; assembling {suite_wav} "
            f"(crossfade={crossfade_s}s, rms={target_rms_dbfs} dBFS, peak={target_peak_dbfs} dBFS)...",
            flush=True,
        )
        suite_artifact = assemble_suite_wav(
            part_wavs_ordered,
            suite_wav,
            crossfade_s=crossfade_s,
            target_rms_dbfs=target_rms_dbfs,
            target_peak_dbfs=target_peak_dbfs,
            target_sample_rate=target_sample_rate,
            target_channels=target_channels,
        )
        suite_mp3_artifact = encode_wav_to_mp3(suite_wav, suite_mp3, bitrate_kbps=bitrate_kbps)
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
            "suite_mp3": str(suite_mp3),
            "target_sample_rate": target_sample_rate,
            "target_channels": target_channels,
            "target_rms_dbfs": target_rms_dbfs,
            "target_peak_dbfs": target_peak_dbfs,
            "crossfade_s": crossfade_s,
            "bitrate_kbps": bitrate_kbps,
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
        "suite_mp3_artifact": suite_mp3_artifact,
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
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    bitrate_kbps = int(args.bitrate_kbps if args.bitrate_kbps is not None else cfg.get("bitrate_kbps", DEFAULT_BITRATE_KBPS))
    out_dir = resolve_output_dir(args.output_dir, track_id)
    out_wav = out_dir / str(cfg.get("output_filename") or f"{track_id}_ace_step_v15.wav")
    if out_wav.suffix.lower() != ".wav":
        out_wav = out_wav.with_suffix(".wav")
    out_mp3 = out_wav.with_suffix(".mp3")

    instrumental = bool(cfg.get("instrumental", False))
    single_lyrics = DEFAULT_INSTRUMENTAL_LYRICS if instrumental else str(cfg.get("lyrics", DEFAULT_INSTRUMENTAL_LYRICS))
    single_lang = DEFAULT_INSTRUMENTAL_LANGUAGE if instrumental else str(cfg.get("vocal_language", DEFAULT_INSTRUMENTAL_LANGUAGE))
    spec = {
        "id": track_id,
        "instrumental": instrumental,
        "prompt": str(cfg["prompt"]).strip(),
        "lyrics": single_lyrics,
        "audio_duration_s": duration,
        "bpm": cfg.get("bpm"),
        "keyscale": cfg.get("keyscale"),
        "timesignature": _normalize_timesignature(cfg.get("timesignature")),
        "vocal_language": single_lang,
        "num_inference_steps": steps,
        "guidance_scale": float(cfg.get("guidance_scale", 1.0)),
        "shift": float(cfg.get("shift", 3.0)),
        "task_type": str(cfg.get("task_type", "text2music")),
        "seed": seed,
    }

    plan = {
        "mode": "single",
        "track_id": track_id,
        "title": cfg.get("title", track_id),
        "model_id": model_id,
        "config_path": str(args.config.resolve()),
        "output_dir": str(out_dir),
        "output_wav": str(out_wav),
        "output_mp3": str(out_mp3),
        "bitrate_kbps": bitrate_kbps,
        **{k: v for k, v in spec.items() if k != "id"},
        "device_requested": args.device,
        "dtype_requested": args.dtype,
    }

    if args.dry_run:
        print(json.dumps({"ok": True, "dry_run": True, "plan": plan}, ensure_ascii=False, indent=2))
        if args.summary_json:
            _write_json(args.summary_json, {"ok": True, "dry_run": True, "plan": plan})
        return 0

    t_start = time.time()
    pipe, torch_mod, device, dtype_name, _, load_s = _load_pipeline(model_id, args, str(cfg.get("dtype", "bfloat16")))
    wav_artifact, mp3_artifact, gen_s, fallback_note, dtype_name = _run_one_generation(
        pipe,
        torch_mod,
        device,
        dtype_name,
        spec,
        out_wav,
        target_sample_rate=int(cfg.get("target_sample_rate", DEFAULT_SAMPLE_RATE)),
        target_channels=int(cfg.get("target_channels", DEFAULT_CHANNELS)),
        target_rms_dbfs=float(cfg.get("target_rms_dbfs", DEFAULT_TARGET_RMS_DBFS)),
        target_peak_dbfs=float(cfg.get("target_peak_dbfs", DEFAULT_TARGET_PEAK_DBFS)),
        mp3_path=out_mp3,
        bitrate_kbps=bitrate_kbps,
    )
    total_s = round(time.time() - t_start, 2)

    summary = {
        "ok": True,
        "mode": "single",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "hostname": platform.node(),
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": getattr(torch_mod, "__version__", "unknown"),
            "device": device,
            "dtype": dtype_name,
        },
        "fallback_note": fallback_note,
        "plan": plan,
        "timing_s": {"load": load_s, "generate": gen_s, "total": total_s},
        "artifact": wav_artifact,
        "mp3": mp3_artifact,
    }
    _write_json(out_dir / "metadata.json", summary)
    if args.summary_json:
        _write_json(args.summary_json, summary)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if is_suite_config(cfg):
        return _run_suite(cfg, args)
    return _run_single(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
