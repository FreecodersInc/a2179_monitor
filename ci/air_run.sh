#!/usr/bin/env bash
# Runner script for Leonid's self-hosted MacBook Air runner (runs-on: [self-hosted, air]).
# Task 1: collect fresh A2179 listings from KupujemProdajem (eval/enrich.py collect).
# Task 2: run PyTorch Geometric GNN vs embedder classification experiment (eval/gnn_experiment.py).
# Results are written to results/air/<UTC_DATE>_<SHORT_SHA>/ and committed back with [skip ci].
set -uo pipefail
cd "$(dirname "$0")/.."

export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
OS="$(uname -s)"
ARCH="$(uname -m)"
echo "=== Air Runner Environment: OS=$OS ARCH=$ARCH PWD=$PWD ==="

pick_python() {
  local cands=()
  if [[ "$OS" == "Darwin" && "$ARCH" == "x86_64" ]]; then
    cands=(python3.12 python3.11 python3.10 python3.9 python3)
  else
    cands=(python3.12 python3.11 python3.13 python3.10 python3)
  fi
  for c in "${cands[@]}"; do
    if command -v "$c" >/dev/null 2>&1; then
      command -v "$c"
      return 0
    fi
  done
  return 1
}

SYS_PY="$(pick_python || true)"
if [[ -z "$SYS_PY" ]]; then
  echo "::error::no python3 found on PATH"
  exit 2
fi
echo "Using Python: $SYS_PY ($("$SYS_PY" --version))"

VENV="${A2179_AIR_VENV:-$HOME/.cache/a2179-air/venv}"
if [[ ! -x "$VENV/bin/python" ]]; then
  echo "Creating venv at $VENV"
  mkdir -p "$(dirname "$VENV")"
  "$SYS_PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --quiet --upgrade pip
fi

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

REQ_STAMP="$VENV/.stamp_req_air"
REQ_SUM="$(sha256_file requirements.txt)_$ARCH"
if [[ "$(cat "$REQ_STAMP" 2>/dev/null || true)" != "$REQ_SUM" ]]; then
  echo "Installing base requirements..."
  if [[ "$OS" == "Darwin" && "$ARCH" == "x86_64" ]]; then
    "$VENV/bin/python" -m pip install --quiet "numpy<2" requests beautifulsoup4 lxml aiohttp matplotlib
  else
    "$VENV/bin/python" -m pip install --quiet -r requirements.txt
  fi
  echo "$REQ_SUM" > "$REQ_STAMP"
fi

has_mod() { "$VENV/bin/python" -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('$1') else 1)"; }

if ! has_mod torch; then
  echo "Installing torch for $OS/$ARCH..."
  if [[ "$OS" == "Darwin" && "$ARCH" == "x86_64" ]]; then
    "$VENV/bin/python" -m pip install --quiet "torch==2.2.2" "numpy<2"
  elif [[ "$OS" == "Darwin" ]]; then
    "$VENV/bin/python" -m pip install --quiet "torch>=2.2"
  else
    "$VENV/bin/python" -m pip install --quiet "torch>=2.2" --index-url https://download.pytorch.org/whl/cpu
  fi
fi

if ! has_mod torch_geometric; then
  echo "Installing torch-geometric..."
  "$VENV/bin/python" -m pip install --quiet "torch-geometric>=2.5"
fi

"$VENV/bin/python" -c "import torch, torch_geometric, numpy; print('torch:', torch.__version__, 'pyg:', torch_geometric.__version__, 'numpy:', numpy.__version__)"

UTC_DATE="$(date -u +%Y-%m-%d)"
SHORT_SHA="$(git rev-parse --short=7 HEAD)"
RUN_DIR="results/air/${UTC_DATE}_${SHORT_SHA}"
mkdir -p "$RUN_DIR/kp_listings" "$RUN_DIR/gnn"

echo "=== Task 1: Collecting fresh A2179 listings from KupujemProdajem ==="
kp_rc=0
"$VENV/bin/python" eval/enrich.py collect \
  --out "$RUN_DIR/kp_listings/candidates.jsonl" \
  --csv \
  --shops none \
  --max-pages 1 \
  --time-budget 300 \
  --queries ci/requests/kp_queries_daily.txt \
  --summary "$RUN_DIR/kp_listings/summary.json" \
  > >(tee "$RUN_DIR/kp_listings/collect.log") 2>&1 || kp_rc=$?
echo "Task 1 exit code: $kp_rc"
if [[ -f "$RUN_DIR/kp_listings/summary.json" ]]; then
  echo "--- KP Summary ---"
  cat "$RUN_DIR/kp_listings/summary.json"
  echo ""
fi

echo "=== Task 2: Running PyTorch Geometric GNN experiment ==="
gnn_rc=0
"$VENV/bin/python" eval/gnn_experiment.py \
  --out "$RUN_DIR/gnn" \
  --folds 5 \
  --repeats 3 \
  --k 8 \
  --epochs 150 \
  --device cpu \
  > >(tee "$RUN_DIR/gnn/gnn.log") 2>&1 || gnn_rc=$?
echo "Task 2 exit code: $gnn_rc"

if [[ -z "${A2179_CI_NO_PUSH:-}" ]]; then
  echo "=== Committing and pushing $RUN_DIR ==="
  git config user.name "a2179-air-ci"
  git config user.email "a2179-air-ci@users.noreply.github.com"
  git add "$RUN_DIR"
  if ! git diff --cached --quiet; then
    git commit -m "results(air): ${UTC_DATE}_${SHORT_SHA} [skip ci]"
    for attempt in 1 2 3; do
      if git push origin HEAD:main; then
        echo "Pushed results to main."
        break
      fi
      echo "Push attempt $attempt failed, rebasing..."
      git fetch origin main
      git rebase origin/main
    done
  else
    echo "No new result files to commit."
  fi
fi

if [[ $gnn_rc -ne 0 ]]; then
  exit "$gnn_rc"
fi
exit "$kp_rc"
