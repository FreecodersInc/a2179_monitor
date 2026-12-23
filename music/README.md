# music/ — ACE-Step v1.5 Inference (Resumable Multi-Part Suite)

Isolated music-generation module for running Hugging Face **ACE-Step v1.5** locally or via the Air CI runner, without touching the main `a2179` job-monitor code or venv.

## Spec & Suite Architecture (`music/tot_kto_ostalsya.json`)

Populated directly from `FreecodersInc/owl-keychain` (`story_tot_kto_ostalsya/music/` docs `00_koncepciya.md` .. `08_melodicheskoe_razvitie.md` and `midi/1..6_*.mid`):

- **Model:** `ACE-Music/acestep-v15-xl-turbo-diffusers` (`diffusers==0.38.0`, `task_type="text2music"`, `bfloat16`, 8 steps, `guidance_scale=1.0`, `shift=3.0`).
- **Note on MIDI / `src_audio`:** `ACE-Music/acestep-v15-xl-turbo-diffusers` ships without `audio_tokenizer` / `audio_token_detokenizer` in `model_index.json`, so `task_type="cover"` with `src_audio` is not supported by this checkpoint. Instead, each segment carries the exact key, 60 BPM tempo, `4` (4/4) meter, MIDI duration, harmonic progression, counterpoint, instrumentation, and structured instrumental section cues from `owl-keychain`.
- **6 chapters -> 7 resumable generation segments** (ascending pure fifths `Bb -> F -> C -> G -> D -> A`, total **588 s** raw / **~580.5 s** assembled with 1.5 s attacca equal-power crossfades; Part 5 is split cleanly at bar 20 into `05a` + `05b` so every segment stays within a single 180-minute Air CI run):
  1. `01_devyat_vechera_Bb` — Bb major, 127 s (~100 min Air CPU)
  2. `02_spravka_v_treh_ekzemplyarah_F` — F major, 77 s (~60 min Air CPU)
  3. `03_tyazhelyi_C` — C major, 65 s (~51 min Air CPU)
  4. `04_svodka_G` — G major, 77 s (~60 min Air CPU)
  5. `05a_toska_po_grafiku_D_sync` — D major (bars 1–19), 76 s (~60 min Air CPU)
  6. `05b_toska_po_grafiku_D_return` — D major (bars 20–45), 105 s (~82 min Air CPU)
  7. `06_pachka_v_levom_karmane_A` — A major, 61 s (~48 min Air CPU)

## Persistent Resumable Layout

Each part is saved atomically outside any git checkout under `~/.a2179_monitor/music/tot_kto_ostalsya/parts/<part_id>.wav` (+ `.json`). Existing valid parts are skipped automatically across CI runs unless `--force` is passed. Once all 7 segments exist, `generate_ace_step.py` assembles the full suite into `~/.a2179_monitor/music/tot_kto_ostalsya/tot_kto_ostalsya_suite_ace_step_v15.wav` (and `latest.wav`).

## Telegram Delivery (>50 MB handling)

`music/send_tg_audio.py` sends WAVs up to 50 MB directly via `sendAudio` (fallback `sendDocument`). For files over 50 MB (such as the ~111 MB full 10-minute 48 kHz stereo suite WAV), it automatically transcodes to 192 kbps MP3/OGG (`ffmpeg`) or M4A AAC (macOS built-in `afconvert`) so the upload stays under ~14 MB.

## Dry-Run & CLI Examples

```bash
python3 music/generate_ace_step.py --config music/tot_kto_ostalsya.json --dry-run
python3 music/generate_ace_step.py --config music/tot_kto_ostalsya.json --part 01_devyat_vechera_Bb
python3 music/generate_ace_step.py --config music/tot_kto_ostalsya.json --max-parts 1 --time-budget-s 9000
python3 music/generate_ace_step.py --config music/tot_kto_ostalsya.json --assemble-only
```
