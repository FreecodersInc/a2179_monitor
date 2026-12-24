#!/usr/bin/env bash
# Completely isolated venv runner for native ACE-Step 1.5 cover test on Intel Mac Air.
# Never touches .venv or .venv-music (the working diffusers text2music setup).
set -euo pipefail
cd "$(dirname "$0")/.."

UV="${A2179_CI_UV:-$(command -v uv || true)}"
SYS_PY="${A2179_MUSIC_PYTHON:-${A2179_CI_PYTHON:-python3.11}}"
NATIVE_VENV="${A2179_NATIVE_MUSIC_VENV:-${RUNNER_WORKSPACE:-$HOME/.a2179_monitor}/.venv-acestep-native}"
ACESTEP_URL="${A2179_ACESTEP_NATIVE_URL:-https://github.com/ace-step/ACE-Step-1.5/archive/refs/heads/main.tar.gz}"

SETUP_T0="$("$SYS_PY" -c "import time; print(f\"{time.monotonic():.6f}\")")"

mkdir -p "$(dirname "$NATIVE_VENV")"
if [[ ! -x "$NATIVE_VENV/bin/python" ]]; then
  echo "[acestep-native] creating isolated venv at $NATIVE_VENV"
  if [[ -n "$UV" ]]; then
    "$UV" venv --python "$SYS_PY" "$NATIVE_VENV"
  else
    "$SYS_PY" -m venv "$NATIVE_VENV"
  fi
fi

REQ_HASH="$("$NATIVE_VENV/bin/python" -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('music/requirements-native-cover.txt').read_bytes() + b'|v2|' + '$ACESTEP_URL'.encode()).hexdigest())")"
STAMP="$NATIVE_VENV/.req-native.sha256"
if [[ ! -f "$STAMP" || "$(cat "$STAMP")" != "$REQ_HASH" ]]; then
  echo "[acestep-native] installing music/requirements-native-cover.txt into $NATIVE_VENV"
  if [[ -n "$UV" ]]; then
    "$UV" pip install --python "$NATIVE_VENV/bin/python" -r music/requirements-native-cover.txt
    echo "[acestep-native] installing torch-einops-utils, vector-quantize-pytorch, and ace-step (--no-deps)"
    "$UV" pip install --python "$NATIVE_VENV/bin/python" --no-deps "torch-einops-utils>=0.1.42" "vector-quantize-pytorch>=1.27.15" "$ACESTEP_URL"
  else
    "$NATIVE_VENV/bin/python" -m pip install --upgrade pip
    "$NATIVE_VENV/bin/python" -m pip install -r music/requirements-native-cover.txt
    echo "[acestep-native] installing torch-einops-utils, vector-quantize-pytorch, and ace-step (--no-deps)"
    "$NATIVE_VENV/bin/python" -m pip install --no-deps "torch-einops-utils>=0.1.42" "vector-quantize-pytorch>=1.27.15" "$ACESTEP_URL"
  fi
  printf "%s\n" "$REQ_HASH" > "$STAMP"
else
  echo "[acestep-native] reusing cached native venv ($NATIVE_VENV)"
fi

SETUP_T1="$("$SYS_PY" -c "import time; print(f\"{time.monotonic():.6f}\")")"
SETUP_S="$("$SYS_PY" -c "print(f\"{float('$SETUP_T1') - float('$SETUP_T0'):.3f}\")")"
echo "[acestep-native] venv setup elapsed: ${SETUP_S}s"

export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export CUDA_VISIBLE_DEVICES=""
export A2179_COVER_SETUP_S="$SETUP_S"
# ACE-Step kills its own generation thread after ACESTEP_GENERATION_TIMEOUT (default 600 s).
# The full suite cover on the Intel CPU needs far longer, so allow 14 h unless overridden.
export ACESTEP_GENERATION_TIMEOUT="${ACESTEP_GENERATION_TIMEOUT:-50400}"
exec "$NATIVE_VENV/bin/python" music/ace_step_cover_test.py "$@"
