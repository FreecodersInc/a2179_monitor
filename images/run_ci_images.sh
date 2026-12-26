#!/usr/bin/env bash
# Isolated-venv runner for images/generate_flux2_klein.py on the Air CI runner.
# Own venv (.venv-images), separate from the job-monitor .venv, .venv-music and .venv-acestep-native.
set -euo pipefail
cd "$(dirname "$0")/.."

UV="${A2179_CI_UV:-$(command -v uv || true)}"
SYS_PY="${A2179_IMAGES_PYTHON:-${A2179_CI_PYTHON:-python3.11}}"
IMAGES_VENV="${A2179_IMAGES_VENV:-${RUNNER_WORKSPACE:-$HOME/.a2179_monitor}/.venv-images}"

mkdir -p "$(dirname "$IMAGES_VENV")"
if [[ ! -x "$IMAGES_VENV/bin/python" ]]; then
  echo "[images-ci] creating isolated venv at $IMAGES_VENV"
  if [[ -n "$UV" ]]; then
    "$UV" venv --python "$SYS_PY" "$IMAGES_VENV"
  else
    "$SYS_PY" -m venv "$IMAGES_VENV"
  fi
fi

REQ_HASH="$("$IMAGES_VENV/bin/python" -c 'import hashlib, pathlib; print(hashlib.sha256(pathlib.Path("images/requirements.txt").read_bytes()).hexdigest())')"
STAMP="$IMAGES_VENV/.req-images.sha256"
if [[ ! -f "$STAMP" || "$(cat "$STAMP")" != "$REQ_HASH" ]]; then
  echo "[images-ci] installing images/requirements.txt into $IMAGES_VENV"
  if [[ -n "$UV" ]]; then
    "$UV" pip install --python "$IMAGES_VENV/bin/python" -r images/requirements.txt
  else
    "$IMAGES_VENV/bin/python" -m pip install --upgrade pip
    "$IMAGES_VENV/bin/python" -m pip install -r images/requirements.txt
  fi
  printf '%s
' "$REQ_HASH" > "$STAMP"
else
  echo "[images-ci] reusing cached images venv ($IMAGES_VENV)"
fi

export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export CUDA_VISIBLE_DEVICES=""
exec "$IMAGES_VENV/bin/python" images/generate_flux2_klein.py "$@"
