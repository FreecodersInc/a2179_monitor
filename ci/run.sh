#!/usr/bin/env bash
# Everything the experiments workflow does, after the thin YAML (ci/experiments.yml) has
# checked out the pushed commit. Changing CI = changing files in ci/, never the YAML.
#
# 1. repo variables A2179_CI_* from $A2179_CI_VARS (JSON of all repo variables) -> env,
#    secrets: names recorded present/absent, values masked and scrubbed (ci/redact.py)
# 2. Hugging Face offline unless A2179_CI_ALLOW_DOWNLOAD=true
# 3. ci/setup_venv.sh (persistent venv in the runner _work dir, uv when present, optional torch + model cache), log ci_out/setup.log
# 4. ci/run_experiments.py in that venv (tests, embedder check, eval, sweep)
# 5. ci/write_results.py with the ci python 3.11 (uv or python3.11, not the venv) (stdlib only, runs even if the venv broke):
#    results/latest/ (single fixed report, overwritten in place ONLY when explicitly requested), commit [skip ci], push
# Exit code: the first failure among setup, tests, results push (results are written anyway).
set -uo pipefail
cd "$(dirname "$0")/.."
source ci/home_path.sh
# macOS runners (MacPorts /opt/local, /usr/local) next to the usual Linux PATH
export PATH="$PATH:/opt/local/bin:/usr/local/bin"
# uv (https://docs.astral.sh/uv/) when present: it provides python 3.11 and builds the venv.
UV="$(command -v uv || true)"
for c in /opt/local/bin/uv "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
  [[ -z "$UV" && -x "$c" ]] && UV="$c"
done
export A2179_CI_UV="$UV"
# This is the runner's configured work directory, not the venv. Moving a live
# checkout would break Actions bookkeeping; leave it intact and diagnose it.
if [[ "$PWD" == *'/~/'* ]]; then
  echo '::warning::runner work directory contains a literal ~; use an absolute work directory when reconfiguring the runner (see docs/ci.md)'
fi
OUT="${A2179_CI_OUT:-ci_out}"
mkdir -p "$OUT"
# Python 3.10+ for every ci/*.py step (target 3.11). On macOS it comes from uv (MacPorts
# /opt/local/bin/uv): the system python3 of the mac (3.9) is never used.
py_ok() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; }
pick_python() {
  local c
  for c in python3.11 /opt/local/bin/python3.11 python3.12 python3.13 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && py_ok "$c"; then command -v "$c"; return 0; fi
  done
  return 1
}
SYS_PY=""
if [[ -n "$UV" ]]; then
  # uv managed python 3.11 for every ci/*.py step, installed by uv once when missing
  SYS_PY="$("$UV" python find 3.11 2>/dev/null || true)"
  if [[ -z "$SYS_PY" ]]; then
    echo "uv: installing python 3.11"
    "$UV" python install 3.11 || echo "::warning::uv python install 3.11 failed"
    SYS_PY="$("$UV" python find 3.11 2>/dev/null || true)"
  fi
  py_ok "$SYS_PY" || SYS_PY=""
fi
[[ -n "$SYS_PY" ]] || SYS_PY="$(pick_python || true)"   # no uv: python 3.10+ on PATH (Linux)
if [[ -z "$SYS_PY" && "$(uname -s)" == "Darwin" ]]; then
  echo "::error::no python 3.10+ on this mac: install uv (MacPorts: port install uv), ci/run.sh then gets python 3.11 through it"
fi
# last resort (Linux only): never the macOS system python3, it is < 3.10
if [[ -z "$SYS_PY" && "$(uname -s)" != "Darwin" ]]; then SYS_PY="$(command -v python3 || command -v python || true)"; fi
if [[ -z "$SYS_PY" ]]; then
  echo "::error::no python3 on the runner PATH (install python3 for the runner user)"
  exit 2
fi
echo "ci python: $SYS_PY ($("$SYS_PY" --version 2>&1))"

# 1. repo variables -> env (only A2179_CI_* and HF_* keys, values as given)
if [[ -n "${A2179_CI_VARS:-}" && "${A2179_CI_VARS}" != "null" ]]; then
  eval "$("$SYS_PY" ci/vars_env.py)"
fi

# 1b. which steps this push needs (ci/select_steps.py, ADR-0026): docs only -> done here, shared code
#     -> full regression, anything else -> lint + tests for the touched files + the touched experiment
eval "$("$SYS_PY" ci/select_steps.py)"
if [[ "${A2179_CI_SELECT_MODE:-full}" == "skip" ]]; then
  echo "docs only since ${A2179_CI_SELECT_BASE:-?}: nothing to run, no results commit"
  exit 0
fi
# secrets: TG_BOT_TOKEN / TG_CHAT_ID come by name from the workflow (environment experiment),
# more can ride in the one secret A2179_CI_SECRETS (JSON), masked and exported by ci/secrets_env.py.
# Only names and present/absent are ever recorded (ci_out/secrets.json), never values.
eval "$("$SYS_PY" ci/secrets_env.py)"
unset A2179_CI_SECRETS
"$SYS_PY" -c "import json,sys; sys.path.insert(0,'ci'); import redact; json.dump(redact.presence(), open(sys.argv[1],'w'))" "$OUT/secrets.json"

# 1c. music-only / images-only fast path: run ONLY that step (+ optional music_send), no venv setup / eval / report.
if [[ "${A2179_CI_SELECT_MODE:-full}" == "music" || "${A2179_CI_SELECT_MODE:-full}" == "images" || "${A2179_CI_SELECT_MODE:-full}" == "esp32" ]]; then
  exp_rc=0
  "$SYS_PY" ci/run_experiments.py --out "$OUT" || exp_rc=$?
  res_rc=0
  push_args=(--commit --push --branch main)
  [[ -n "${A2179_CI_NO_PUSH:-}" ]] && push_args=()
  "$SYS_PY" ci/write_results.py --ci-out "$OUT" --results-dir "${A2179_CI_RESULTS_DIR:-results}" "${push_args[@]}" || res_rc=$?
  [[ $exp_rc -ne 0 ]] && exit "$exp_rc"
  [[ $res_rc -ne 0 ]] && exit "$res_rc"
  exit 0
fi

# 2. model downloads only when allowed (the model cache step in setup_venv.sh opens it for itself)
if [[ "${A2179_CI_ALLOW_DOWNLOAD:-}" != "true" ]]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
export A2179_CI_DENSE="${A2179_CI_DENSE:-auto}" A2179_CI_STEP_TIMEOUT="${A2179_CI_STEP_TIMEOUT:-1800}"

# 3. venv (A2179_CI_VENV, e.g. your own .venv with torch, or the default one), python for a new
#    venv from A2179_CI_PYTHON (exported above from the repo variables, read by setup_venv.sh).
#    Hugging Face cache: HF_HOME if set, else the standard ~/.cache/huggingface of the runner
#    user, the same cache your own runs with that venv use.
VENV="$(expand_home_path "${A2179_CI_VENV:-${A2179_VENV:-${RUNNER_WORKSPACE:-$PWD/..}/.venv}}")"
# A venv or python path from repo variables that cannot live on this machine (e.g. a Linux
# /home/<user> path on macOS, where /home is autofs) falls back to the portable default in $HOME.
if ! mkdir -p "$(dirname "$VENV")" 2>/dev/null || [[ ! -w "$(dirname "$VENV")" ]]; then
  echo "::warning::A2179_CI_VENV=$VENV is not usable here, using ${RUNNER_WORKSPACE:-$PWD/..}/.venv"
  # a python inside that unusable venv (A2179_CI_PYTHON=<old venv>/bin/python3) goes with it
  if [[ -n "${A2179_CI_PYTHON:-}" && "$(expand_home_path "$A2179_CI_PYTHON")" == "$VENV/"* ]]; then
    echo "::warning::A2179_CI_PYTHON=$A2179_CI_PYTHON lives in that venv, using $SYS_PY"
    unset A2179_CI_PYTHON
  fi
  VENV="${RUNNER_WORKSPACE:-$PWD/..}/.venv"  # runner _work dir, survives checkouts
fi
export A2179_CI_VENV="$VENV"
if [[ -n "${A2179_CI_PYTHON:-}" ]]; then
  export A2179_CI_PYTHON="$(expand_home_path "$A2179_CI_PYTHON")"
  # an explicit python that exists but is older than 3.10 is replaced, a missing one fails setup loudly
  if command -v "$A2179_CI_PYTHON" >/dev/null 2>&1 && ! py_ok "$A2179_CI_PYTHON"; then
    echo "::warning::A2179_CI_PYTHON=$A2179_CI_PYTHON is older than 3.10, using $SYS_PY"
    export A2179_CI_PYTHON="$SYS_PY"
  fi
else
  export A2179_CI_PYTHON="$SYS_PY"
fi
# A pending EXP-030 request opts this run into the full registry, including heavy models.
if "$SYS_PY" -c 'from ci.run_experiments import runner_request; import sys; sys.exit("exp030" not in (runner_request() or {}).get("steps", []))'; then
  export A2179_CI_MODELS="all,cross-encoder/ms-marco-TinyBERT-L2-v2,cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
  export A2179_CI_EMBEDDERS=all A2179_CI_STEP_TIMEOUT=4500 A2179_CPU_FP32=1
fi
# A pending gnn request needs torch (CPU build, macOS gets the PyPI wheel) and PyTorch Geometric.
if "$SYS_PY" -c 'from ci.run_experiments import runner_request; import sys; steps = (runner_request() or {}).get("steps", []); sys.exit(0 if any(s in ("gnn", "hypothesis_queue", "exp033_stacking") or s.startswith("gnn_") for s in steps) else 1)'; then
  export A2179_CI_INSTALL_TORCH="${A2179_CI_INSTALL_TORCH:-cpu}" A2179_CI_INSTALL_PYG=1
fi
# A pending EXP-041 missing-arms request installs setfit, lightgbm, and catboost once into the runner venv.
if "$SYS_PY" -c 'from ci.run_experiments import runner_request; import sys; steps = (runner_request() or {}).get("steps", []); sys.exit(0 if any(s.startswith("exp041_air_") for s in steps) else 1)'; then
  export A2179_CI_INSTALL_TORCH="${A2179_CI_INSTALL_TORCH:-cpu}" A2179_CI_INSTALL_EXP041_EXTRAS=1
fi
export PYTHONFAULTHANDLER=1
t0=$(date +%s)
bash ci/setup_venv.sh > >(tee "$OUT/setup.log") 2>&1
setup_rc=$?
"$SYS_PY" - "$OUT" "$setup_rc" "$(( $(date +%s) - t0 ))" <<'PY'
import json, sys
sys.path.insert(0, "ci")
import redact
out, rc, dur = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
log = redact.scrub(open(f"{out}/setup.log", encoding="utf-8", errors="replace").read())
open(f"{out}/setup.log", "w", encoding="utf-8").write(log)
json.dump({"name": "setup_venv", "cmd": ["bash", "ci/setup_venv.sh"], "exit_code": rc, "ok": rc == 0,
           "duration_s": dur, "log_tail": log[-3000:]}, open(f"{out}/setup.json", "w"))
PY

# 4. experiments
exp_rc=0
if [[ $setup_rc -eq 0 ]]; then
  "$VENV/bin/python" ci/run_experiments.py --out "$OUT" || exp_rc=$?
else
  echo "::error::setup_venv failed (exit $setup_rc), see $OUT/setup.log; writing results without experiments"
fi

# 5. results (system python, the git auth header comes from the workflow env, never stored)
res_rc=0
push_args=(--commit --push --branch main)
[[ -n "${A2179_CI_NO_PUSH:-}" ]] && push_args=()   # local dry run: write files only
"$SYS_PY" ci/write_results.py --ci-out "$OUT" --results-dir "${A2179_CI_RESULTS_DIR:-results}" --attach-reports "${push_args[@]}" || res_rc=$?

for rc in $setup_rc $exp_rc $res_rc; do
  [[ $rc -ne 0 ]] && exit "$rc"
done
exit 0
