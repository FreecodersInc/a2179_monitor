#!/usr/bin/env bash
# Isolated-venv runner for music/generate_ace_step.py on the Air CI runner.
# Keeps all music/ACE-Step dependencies completely separate from the main job-monitor .venv.
set -euo pipefail
cd "$(dirname "$0")/.."

# Dispatch isolated native cover-test configs to their own separate venv without touching .venv-music.
CFG_PATH=""
PREV=""
for arg in "$@"; do
  if [[ "$PREV" == "--config" ]]; then CFG_PATH="$arg"; break; fi
  PREV="$arg"
done
if [[ -n "$CFG_PATH" && -f "$CFG_PATH" ]]; then
  RUNNER_KIND="$(${A2179_MUSIC_PYTHON:-${A2179_CI_PYTHON:-python3}} -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("runner", ""))' "$CFG_PATH" 2>/dev/null || true)"
  if [[ "$RUNNER_KIND" == "native_cover_test" ]]; then
    exec bash music/run_ci_cover_test.sh "$@"
  fi
fi

UV="${A2179_CI_UV:-$(command -v uv || true)}"
SYS_PY="${A2179_MUSIC_PYTHON:-${A2179_CI_PYTHON:-python3.11}}"
MUSIC_VENV="${A2179_MUSIC_VENV:-${RUNNER_WORKSPACE:-$HOME/.a2179_monitor}/.venv-music}"

mkdir -p "$(dirname "$MUSIC_VENV")"
if [[ ! -x "$MUSIC_VENV/bin/python" ]]; then
  echo "[music-ci] creating isolated venv at $MUSIC_VENV"
  if [[ -n "$UV" ]]; then
    "$UV" venv --python "$SYS_PY" "$MUSIC_VENV"
  else
    "$SYS_PY" -m venv "$MUSIC_VENV"
  fi
fi

REQ_HASH="$("$MUSIC_VENV/bin/python" -c 'import hashlib, pathlib; print(hashlib.sha256(pathlib.Path("music/requirements.txt").read_bytes()).hexdigest())')"
STAMP="$MUSIC_VENV/.req.sha256"
if [[ ! -f "$STAMP" || "$(cat "$STAMP")" != "$REQ_HASH" ]]; then
  echo "[music-ci] installing music/requirements.txt into $MUSIC_VENV"
  if [[ -n "$UV" ]]; then
    "$UV" pip install --python "$MUSIC_VENV/bin/python" -r music/requirements.txt
  else
    "$MUSIC_VENV/bin/python" -m pip install --upgrade pip
    "$MUSIC_VENV/bin/python" -m pip install -r music/requirements.txt
  fi
  printf '%s
' "$REQ_HASH" > "$STAMP"
else
  echo "[music-ci] reusing cached music venv ($MUSIC_VENV)"
fi

export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export CUDA_VISIBLE_DEVICES=""
exec "$MUSIC_VENV/bin/python" music/generate_ace_step.py "$@"
