# music/ — ACE-Step v1.5 Inference

Isolated music-generation module for running Hugging Face **ACE-Step v1.5** locally or via the Air CI runner, without touching the main `a2179` job-monitor code or venv.

## Model choice

- **Model:** [`ACE-Music/acestep-v15-xl-turbo-diffusers`](https://huggingface.co/ACE-Music/acestep-v15-xl-turbo-diffusers) — official Diffusers-format checkpoint of ACE-Step v1.5 XL Turbo (guidance-distilled flow-matching DiT, 8 steps, `shift=3.0`, 48 kHz stereo `AutoencoderOobleck` VAE, `Qwen3-Embedding-0.6B` text encoder).
- **Why this release on Intel MacBook Air A2179 (`macOS x86_64`, Python 3.11, CPU-only):**
  - `ACE-Music/ACE-Music-V1-Flash` (Dec 2026) requires Python `>=3.12` + `torch>=2.14` (or Apple Silicon `arm64` MLX) and has no Intel macOS x86_64 builds.
  - PyTorch's last official Intel macOS x86_64 wheel is `torch==2.2.2`. `diffusers==0.38.0` includes `AceStepPipeline` while still supporting `torch>=1.4` (whereas `diffusers>=0.39.0` requires `torch>=2.6`), and pairs cleanly with `transformers==4.57.6`.

## Brief: «Тот, кто остался»

`music/tot_kto_ostalsya.json` is populated directly from `FreecodersInc/owl-keychain` (`story_tot_kto_ostalsya/music/`):
- **Instrumentation:** chamber ensemble (cello, viola, violins, middle-register piano, clarinet in A, celesta, motorless vibraphone, soft small bell) + subtle electroacoustic layer (glassy pad, low sine drone). Purely instrumental.
- **Tempo / Meter / Key:** 60 BPM, 4/4, Bb major.
- **Mood:** tenderness, quiet longing, subtle anxiety, gentle plagal acceptance.

## Local usage

```bash
python3.11 -m venv ~/.a2179_monitor/.venv-music
~/.a2179_monitor/.venv-music/bin/pip install -r music/requirements.txt
~/.a2179_monitor/.venv-music/bin/python music/generate_ace_step.py \
  --config music/tot_kto_ostalsya.json \
  --output-dir ~/.a2179_monitor/music/tot_kto_ostalsya
```

Output WAV and `metadata.json` are saved outside the git checkout (`~/.a2179_monitor/music/tot_kto_ostalsya/`) so CI `git clean -ffdx` never deletes generated tracks.

## CI trigger

`ci/requests/music_generation.json` queues one-shot generation on the Air runner via `ci/run_experiments.py` (`music_request` / `music_step`) using an isolated `.venv-music` environment. Once `results/*/reports/music/<id>/summary.json` is committed, the same request ID is never re-run.
