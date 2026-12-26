# Music Generation (ACE-Step v1.5)

Isolated ACE-Step v1.5 Diffusers pipeline (`ACE-Music/acestep-v15-xl-turbo-diffusers`, `diffusers==0.38.0`) running in its own venv (`.venv-music`), completely separate from the job-monitor venv.

## Spec (`music/tot_kto_ostalsya.json`)

Populated from `FreecodersInc/owl-keychain` (`story_tot_kto_ostalsya/music/` docs `00_koncepciya.md` .. `08_melodicheskoe_razvitie.md` and `midi/1..6_*.mid`):

- **7-segment per-part architecture** (6 chapters, with Chapter 5 split into `05a` + `05b`), total **588 s** (~9 min 48 s), every segment comfortably inside the 180-minute workflow timeout:
  1. `01_devyat_vechera_Bb` — Ch. 1, `Bb major`, 127 s (~100 min CPU)
  2. `02_spravka_v_treh_ekzemplyarah_F` — Ch. 2, `F major`, 77 s
  3. `03_tyazhelyi_C` — Ch. 3, `C major`, 65 s
  4. `04_svodka_G` — Ch. 4, `G major`, 77 s
  5. `05a_toska_po_grafiku_D_sync` — Ch. 5a, `D major`, 76 s
  6. `05b_toska_po_grafiku_D_return` — Ch. 5b, `D major`, 105 s
  7. `06_pachka_v_levom_karmane_A` — Ch. 6, `A major`, 61 s
- **Seamless joining guarantees across all 7 parts:**
  1. Matching tempo (**60 BPM**), meter (**4/4**), sample rate (**48000 Hz stereo**), and per-part loudness normalization (**-18.0 dBFS RMS**, peak ceiling **-1.0 dBFS**) so there is no volume jump at joins.
  2. Explicit **attacca** tail/head harmonic handoff cues in every part's prompt, lyrics, and `join` metadata along the ascending-fifths arc (`Bb -> F -> C -> G -> D -> D -> A`).
  3. Persistent **lossless PCM-16 WAV** saved per part under `~/.a2179_monitor/music/tot_kto_ostalsya/parts/<part_id>.wav` for clean final assembly with **1.5 s equal-power (cos/sin) crossfades**, plus a **192 kbps stereo MP3** copy (`parts/<part_id>.mp3`) for instant Telegram delivery.

## Telegram Delivery (`music/send_tg_audio.py`)

At the end of each CI run, `ci/requests/music_send.json` triggers `music/send_tg_audio.py` to send the part's 192 kbps MP3 (falling back to its lossless WAV sibling if an MP3 encoder was unavailable) via `sendAudio` to the alert bot (`TG_BOT_TOKEN` / `TG_CHAT_ID`). Files over 50 MB still auto-transcode via `ffmpeg` / `afconvert`.

## Local Usage

Run these from the repository root, by hand, without waiting for CI.

The runner script creates the isolated music environment on first use and reuses it later. It does not use the job-monitor venv.

1. Check the plan without loading the model:

```bash
python3 music/generate_ace_step.py --config music/tot_kto_ostalsya.json --part 01_devyat_vechera_Bb --dry-run
```

2. Generate one part. Replace the part id with another id from the spec when you want a different chapter:

```bash
bash music/run_ci_music.sh --config music/tot_kto_ostalsya.json --part 01_devyat_vechera_Bb
```

3. Assemble already generated part WAVs into the suite, without generating again:

```bash
python3 music/generate_ace_step.py --config music/tot_kto_ostalsya.json --assemble-only
```

Output stays outside git, under `~/.a2179_monitor/music/tot_kto_ostalsya/`: per-part WAV and MP3 in `parts/`, and the assembled suite beside them.

A different config is passed the same way, for example `music/tot_kto_ostalsya_part1_new_prompt.json`.
