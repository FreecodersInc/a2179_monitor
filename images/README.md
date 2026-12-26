# Image generation (FLUX.2 klein 4B)

Isolated FLUX.2 [klein] 4B diffusers pipeline (`black-forest-labs/FLUX.2-klein-4B`, `Flux2KleinPipeline`, `diffusers==0.38.0`) in its own venv (`.venv-images`), separate from the job-monitor venv and from the music venvs.

## Request

`ci/requests/image_generation.json` is a one-shot request, like `ci/requests/music_generation.json`. CI runs `images/run_ci_images.sh`, which creates `.venv-images` from `images/requirements.txt` on first use and then runs `images/generate_flux2_klein.py`.

A push that changes only `images/` or `ci/requests/image_generation.json` selects images-only mode: only the image step runs, no tests, eval or report.

## Output

`~/.a2179_monitor/images/christmas_tree_pencil_sketch/christmas_tree_pencil_sketch.png` plus `metadata.json`, on the runner, next to `~/.a2179_monitor/music/`. The PNG is not committed.

`ci/requests/image_send.json` sends that PNG to the Telegram alert bot (`TG_BOT_TOKEN` / `TG_CHAT_ID` from the GitHub environment `experiment`) through `images/send_tg_image.py`.

## Intel Mac, torch 2.2.2

`diffusers==0.38.0` is the last release line that still allows torch 2.2.2 and already contains `Flux2KleinPipeline`. Importing it on torch 2.2.2 needs shims for `torch.xpu`, `torch.distributed.device_mesh`, the `enable_gqa` keyword of scaled dot product attention, and `torch.nn.RMSNorm` (added in torch 2.4). The script applies the same shims as `music/generate_ace_step.py`.

The diffusers weights are about 16 GB (transformer about 7.8 GB, Qwen3 text encoder about 8.0 GB, VAE about 0.2 GB). They are downloaded on the runner into the Hugging Face cache on the first run. bfloat16 keeps them near that size; float32 would roughly double it. CPU generation on the Intel Air can take a long time, so the request budget is 21600 s.

## Local usage

Run these from the repository root, by hand, without waiting for CI.

The runner script creates `.venv-images` on first use and reuses it later. It does not use the job-monitor venv or the music venvs.

1. Check the plan without importing torch or downloading weights:

```bash
python3 images/generate_flux2_klein.py --config images/christmas_tree_pencil_sketch.json --dry-run
```

2. Generate the picture:

```bash
bash images/run_ci_images.sh --config images/christmas_tree_pencil_sketch.json
```

3. Generate again even if the PNG is already there:

```bash
bash images/run_ci_images.sh --config images/christmas_tree_pencil_sketch.json --force
```

The PNG and `metadata.json` are written to `~/.a2179_monitor/images/christmas_tree_pencil_sketch/`. They are not committed.

Sending that PNG to the Telegram alert bot is a separate step, `images/send_tg_image.py`, and needs `TG_BOT_TOKEN` and `TG_CHAT_ID`. A local generation does not send anything.
