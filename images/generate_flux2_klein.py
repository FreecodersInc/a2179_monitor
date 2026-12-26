#!/usr/bin/env python3
"""FLUX.2 [klein] 4B image generation (diffusers Flux2KleinPipeline).

Runs in the isolated images venv created by images/run_ci_images.sh
(torch==2.2.2 on Intel macOS, diffusers==0.38.0). Model weights are downloaded
by the runner on first use into the Hugging Face cache, never into the repo.
The PNG is written under ~/.a2179_monitor/images/<id>/, next to ~/.a2179_monitor/music/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "images" / "christmas_tree_pencil_sketch.json"


def resolve_output_dir(raw: str | None, image_id: str) -> Path:
    if raw:
        return Path(os.path.expanduser(raw)).resolve()
    return (Path.home() / ".a2179_monitor" / "images" / image_id).resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate an image with FLUX.2 klein 4B.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--output-dir", type=str, default=None, help="Directory for the PNG + metadata.json.")
    ap.add_argument("--summary-json", type=str, default=None, help="Where CI reads the step summary.")
    ap.add_argument("--force", action="store_true", help="Regenerate even if the PNG already exists.")
    ap.add_argument("--dry-run", action="store_true", help="Print the plan, do not import torch or download weights.")
    return ap.parse_args(argv)


def _ensure_torch_compat(torch_mod: Any) -> None:
    """Shims for torch==2.2.2 (Intel macOS) that diffusers 0.38.0 expects, same as music/generate_ace_step.py."""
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


    if not hasattr(torch_mod.nn, "RMSNorm"):
        class _RMSNorm(torch_mod.nn.Module):
            """torch.nn.RMSNorm exists only from torch 2.4. Same math for diffusers Flux2 QK norm."""

            def __init__(self, normalized_shape, eps=None, elementwise_affine=True, device=None, dtype=None):
                super().__init__()
                if isinstance(normalized_shape, int):
                    normalized_shape = (normalized_shape,)
                self.normalized_shape = tuple(normalized_shape)
                self.eps = eps
                self.elementwise_affine = elementwise_affine
                if elementwise_affine:
                    self.weight = torch_mod.nn.Parameter(
                        torch_mod.ones(self.normalized_shape, device=device, dtype=dtype)
                    )
                else:
                    self.register_parameter("weight", None)

            def forward(self, x):
                eps = self.eps if self.eps is not None else torch_mod.finfo(x.dtype).eps
                dims = tuple(range(-len(self.normalized_shape), 0))
                var = x.pow(2).mean(dim=dims, keepdim=True)
                y = x * torch_mod.rsqrt(var + eps)
                if self.weight is not None:
                    y = y * self.weight
                return y

        torch_mod.nn.RMSNorm = _RMSNorm

    _ensure_sdpa_enable_gqa(torch_mod)


def _ensure_sdpa_enable_gqa(torch_mod: Any) -> None:
    """diffusers 0.38.0 native attention calls scaled_dot_product_attention(enable_gqa=...),
    a keyword torch gained only in 2.5. On torch 2.2.2 drop it and repeat K/V heads if they differ."""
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
        return sdpa(query, key, value, *args, **kwargs)

    _sdpa_compat._a2179_gqa_compat = True  # type: ignore[attr-defined]
    functional.scaled_dot_product_attention = _sdpa_compat


def _pick_device(requested: str, torch_mod: Any) -> str:
    if requested and requested != "auto":
        return requested
    if getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available():
        return "cuda"
    mps = getattr(getattr(torch_mod, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    image_id = str(cfg.get("id") or "image")
    model_id = str(cfg.get("model_id") or "black-forest-labs/FLUX.2-klein-4B")
    prompt = str(cfg["prompt"])
    out_dir = resolve_output_dir(args.output_dir or cfg.get("output_dir"), image_id)
    filename = str(cfg.get("output_filename") or f"{image_id}.png")
    out_png = out_dir / filename
    width = int(cfg.get("width", 1024))
    height = int(cfg.get("height", 1024))
    steps = int(cfg.get("num_inference_steps", 4))
    guidance = float(cfg.get("guidance_scale", 1.0))
    seed = int(cfg.get("seed", 0))
    dtype_name = str(cfg.get("dtype", "bfloat16"))

    plan = {
        "id": image_id,
        "model_id": model_id,
        "pipeline": "Flux2KleinPipeline",
        "prompt": prompt,
        "width": width,
        "height": height,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "seed": seed,
        "dtype": dtype_name,
        "output": str(out_png),
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, **plan}, ensure_ascii=False, indent=2))
        return 0

    if out_png.is_file() and not args.force:
        summary = {"ok": True, "skipped": "output exists", **plan}
        if args.summary_json:
            _write_json(Path(os.path.expanduser(args.summary_json)), summary)
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import torch

    _ensure_torch_compat(torch)
    import diffusers
    from diffusers import Flux2KleinPipeline

    device = _pick_device(str(cfg.get("device", "auto")), torch)
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}[dtype_name]
    print(f"[images] loading {model_id} device={device} dtype={dtype_name} "
          f"torch={torch.__version__} diffusers={diffusers.__version__}", flush=True)
    t0 = time.monotonic()
    pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe = pipe.to(device)
    load_s = round(time.monotonic() - t0, 1)

    t1 = time.monotonic()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    image = pipe(
        prompt=prompt,
        height=height,
        width=width,
        guidance_scale=guidance,
        num_inference_steps=steps,
        generator=generator,
    ).images[0]
    gen_s = round(time.monotonic() - t1, 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_png = out_png.with_suffix(".png.tmp")
    image.save(tmp_png, format="PNG")
    tmp_png.replace(out_png)
    sha = hashlib.sha256(out_png.read_bytes()).hexdigest()
    summary = {
        "ok": True,
        **plan,
        "device": device,
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "load_s": load_s,
        "generate_s": gen_s,
        "size_bytes": out_png.stat().st_size,
        "sha256": sha,
    }
    _write_json(out_dir / "metadata.json", summary)
    if args.summary_json:
        _write_json(Path(os.path.expanduser(args.summary_json)), summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
