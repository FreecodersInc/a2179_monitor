#!/usr/bin/env bash
# Persistent venv for the self-hosted runner, outside the checkout so torch (GBs) is installed once.
# Installs requirements.txt only when it changed (sha256 stamp). torch only on opt in
# (A2179_CI_INSTALL_TORCH=cu126), requirements-embed.txt and the model cache only when torch is
# there. See docs/ci.md. No sudo, nothing outside $HOME and the runner _work dir. uv (A2179_CI_UV from ci/run.sh) builds the venv and installs when present.
set -euo pipefail
source "$(dirname "$0")/home_path.sh"
VENV="$(expand_home_path "${A2179_CI_VENV:-${A2179_VENV:-${RUNNER_WORKSPACE:-$PWD/..}/.venv}}")"
PY="$(expand_home_path "${A2179_CI_PYTHON:-python3}")"
UV="${A2179_CI_UV:-}"
# installs go through uv when ci/run.sh found it, else through the venv's pip
pipi() {
  if [[ -n "$UV" ]]; then "$UV" pip install --python "$VENV/bin/python" "$@"
  else "$VENV/bin/python" -m pip install "$@"; fi
}
# uv manages python 3.11 (and PY is that 3.11): a venv on any other python is rebuilt
if [[ -n "$UV" && -x "$VENV/bin/python" ]] && "$PY" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' 2>/dev/null \
   && ! "$VENV/bin/python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' 2>/dev/null; then
  echo "venv $VENV is not python 3.11 and uv manages it: recreating"
  rm -rf "$VENV"
fi
if [[ -x "$VENV/bin/python" ]] && ! "$VENV/bin/python" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null \
   && "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
  echo "venv $VENV has python < 3.10 and $PY is newer: recreating"
  rm -rf "$VENV"
fi
if [[ ! -x "$VENV/bin/python" ]]; then
  echo "creating venv $VENV with $("$PY" --version)"
  mkdir -p "$(dirname "$VENV")"
  if [[ -n "$UV" ]]; then
    "$UV" venv --python "$PY" "$VENV"
  else
    "$PY" -m venv "$VENV"
    "$VENV/bin/python" -m pip install --quiet --upgrade pip
  fi
fi
sha256() {  # Linux sha256sum, macOS shasum
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}
OS="$(uname -s)" ARCH="$(uname -m)"
stamp_install() {  # $1 requirements file
  local req="$1" stamp="$VENV/.stamp_$(basename "$1")" sum
  sum="$(sha256 "$req")"
  if [[ "$(cat "$stamp" 2>/dev/null || true)" != "$sum" ]]; then
    echo "pip install -r $req"
    pipi --quiet -r "$req"
    echo "$sum" > "$stamp"
  else
    echo "$req unchanged, skip pip"
  fi
}
has() { "$VENV/bin/python" -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('$1') else 1)"; }
stamp_install requirements.txt

# Optional, opt in: A2179_CI_INSTALL_TORCH=cu126 (or cu128, cpu, rocm6.2) installs that torch
# build into this venv once, when torch is missing. Never touches a torch that is already there.
TORCH="${A2179_CI_INSTALL_TORCH:-}"
if [[ -n "$TORCH" ]]; then
  if [[ ! "$TORCH" =~ ^(cu[0-9]{3}|cpu|rocm[0-9]+(\.[0-9]+)?)$ ]]; then
    echo "::error::A2179_CI_INSTALL_TORCH=$TORCH: expected cu126, cu128, cpu or rocm6.2"
    exit 3
  fi
  if has torch; then
    echo "torch already in $VENV, A2179_CI_INSTALL_TORCH ignored"
  else
    echo "installing torch ($TORCH build, $OS $ARCH) into $VENV, once"
    if [[ "$OS" == "Darwin" && "$ARCH" == "x86_64" ]]; then
      # last torch with Intel mac wheels, needs numpy 1.x, transformers 4.x, and python <= 3.12
      pipi --quiet "torch==2.2.2" "numpy<2" "transformers>=4.41,<5"
    elif [[ "$OS" == "Darwin" ]]; then
      pipi --quiet "torch>=2.2"   # Apple Silicon: PyPI wheel (CPU + MPS)
    else
      pipi --quiet torch --index-url "https://download.pytorch.org/whl/$TORCH"
    fi
  fi
fi
# PyTorch Geometric for the gnn runner step (A2179_CI_INSTALL_PYG=1, set by ci/run.sh when a gnn
# request is pending). Pure python wheel, no compiled extensions needed.
if [[ "${A2179_CI_INSTALL_PYG:-}" == "1" ]] && has torch && ! has torch_geometric; then
  echo "installing torch-geometric into $VENV, once"
  pipi --quiet "torch-geometric>=2.5"
fi
# Optional EXP-041 arms (setfit, lightgbm, catboost) when requested by ci/run.sh; preserve Intel macOS pins.
if [[ "${A2179_CI_INSTALL_EXP041_EXTRAS:-}" == "1" ]] && has torch; then
  EXTRA_PINS=()
  if [[ "$OS" == "Darwin" && "$ARCH" == "x86_64" ]]; then
    EXTRA_PINS=("torch==2.2.2" "numpy<2" "pyarrow>=16,<19" "datasets>=2.15,<4" "transformers>=4.41,<5" "sentence-transformers>=3.0,<6")
  fi
  for spec in "setfit:setfit>=1.1.0,<2" "lightgbm:lightgbm>=4.5,<5" "catboost:catboost>=1.2.7,<2"; do
    mod="${spec%%:*}"
    pkg="${spec#*:}"
    if ! has "$mod"; then
      echo "installing $pkg into $VENV, once"
      pipi --quiet "$pkg" "${EXTRA_PINS[@]}" || echo "::warning::failed to install $pkg (will be skipped in exp041)"
    fi
  done
fi
if has torch; then
  stamp_install requirements-embed.txt
  if [[ "$OS" == "Darwin" && "$ARCH" == "x86_64" ]]; then
    # transformers 5.x breaks on torch==2.2.2 (NameError: nn); enforce 4.x on existing Intel mac venvs too
    if "$VENV/bin/python" -c 'import importlib.metadata as m, sys; sys.exit(0 if int(m.version("transformers").split(".")[0]) >= 5 else 1)' 2>/dev/null; then
      echo "pinning transformers 4.x for Intel macOS torch==2.2.2"
      pipi --quiet "torch==2.2.2" "numpy<2" "transformers>=4.41,<5" "sentence-transformers>=3.0,<6"
    fi
    # pyarrow>=24 (pulled by datasets>=5) requires NumPy 2.0+ and breaks on Intel macOS numpy<2;
    # heal existing persistent venvs whenever pyarrow>=19, datasets>=4, or import pyarrow fails.
    if has pyarrow && ! "$VENV/bin/python" -c 'import importlib.metadata as m, pyarrow, sys
pa = int(m.version("pyarrow").split(".")[0])
try: ds = int(m.version("datasets").split(".")[0])
except m.PackageNotFoundError: ds = 0
sys.exit(0 if pa < 19 and ds < 4 else 1)' 2>/dev/null; then
      echo "pinning pyarrow>=16,<19 and datasets>=2.15,<4 for Intel macOS numpy<2"
      if has datasets; then
        pipi --quiet "torch==2.2.2" "numpy<2" "pyarrow>=16,<19" "datasets>=2.15,<4" "transformers>=4.41,<5" "sentence-transformers>=3.0,<6"
      else
        pipi --quiet "torch==2.2.2" "numpy<2" "pyarrow>=16,<19" "transformers>=4.41,<5" "sentence-transformers>=3.0,<6"
      fi
    fi
  fi
  # model into the HF cache (HF_HOME or ~/.cache/huggingface), the only download of the run
  # on by default: a no-op when the model is already in the cache, downloads it once otherwise
  case "${A2179_CI_CACHE_MODEL:-1}" in
    # a failed download never fails setup: dense then falls back like any missing model
    1|true|yes) HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$VENV/bin/python" ci/cache_model.py \
                  || echo "::warning::model cache step failed (exit $?), dense steps will fall back" ;;
    *) echo "model cache step off (A2179_CI_CACHE_MODEL=$A2179_CI_CACHE_MODEL)" ;;
  esac
else
  echo "no torch in $VENV: dense steps will be skipped (set repo variable A2179_CI_INSTALL_TORCH=cu126, see docs/ci.md)"
fi
"$VENV/bin/python" --version
