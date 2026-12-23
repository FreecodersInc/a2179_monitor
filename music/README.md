# Music Generation (ACE-Step v1.5)

Isolated ACE-Step v1.5 Diffusers pipeline (`ACE-Music/acestep-v15-xl-turbo-diffusers`, `diffusers==0.38.0`) running in its own venv (`.venv-music`), completely separate from the job-monitor venv.

## Spec (`music/tot_kto_ostalsya.json`)

Populated from `FreecodersInc/owl-keychain` (`story_tot_kto_ostalsya/music/` docs `00_koncepciya.md` .. `08_melodicheskoe_razvitie.md` and `midi/1..6_*.mid`):

- Single continuous `text2music` generation of the entire 6-chapter «Тот, кто остался» suite: **588 s** (~9 min 48 s), **60 BPM**, **4/4**, opening `keyscale="Bb major"`.
- All 6 chapters and their ascending-fifths arc (`Bb → F → C → G → D → A`) are encoded in the concise prompt (<256 tokens) and structured section cues in `lyrics` (<=2048 tokens). Note: `AceStepPipeline` takes a single `keyscale` metadata string per generation, so modulations are guided by prompt/lyrics cues rather than hard-enforced by `keyscale`.
- Output goes directly to **192 kbps stereo MP3** (`~/.a2179_monitor/music/tot_kto_ostalsya/tot_kto_ostalsya_suite_ace_step_v15.mp3`, ~14 MB, well under Telegram's 50 MB Bot API limit) via `ffmpeg` -> `lame` -> `soundfile/libsndfile` MP3, with an automatic WAV safety-net fallback if all MP3 encoders fail.
- No artificial Python step timeout (`time_budget_s: null` -> `timeout=None` in `ci/run_experiments.py`).

## Telegram Delivery (`music/send_tg_audio.py`)

At the end of the CI run, `ci/requests/music_send.json` triggers `music/send_tg_audio.py` to send the generated MP3 directly via `sendAudio` (with `audio/mpeg` and `duration=588`) to the alert bot (`TG_BOT_TOKEN` / `TG_CHAT_ID`). Files over 50 MB still auto-transcode via `ffmpeg` / `afconvert`.

## Local Usage

```bash
python3 music/generate_ace_step.py --config music/tot_kto_ostalsya.json --dry-run
bash music/run_ci_music.sh --config music/tot_kto_ostalsya.json
```
