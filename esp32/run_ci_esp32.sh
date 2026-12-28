#!/usr/bin/env bash
# Isolated ESP-IDF + Espressif QEMU runner for esp32/ on the Air CI runner.
# Toolchain, ESP-IDF and QEMU live under ~/.a2179_monitor/esp32, not in the repo
# and not in the job-monitor, music or images venvs.
set -euo pipefail
# CI prints only the stderr tail of a failed step. Keep stdout and stderr together
# so the real idf.py / QEMU error is visible instead of a later CMake warning.
exec 2>&1
cd "$(dirname "$0")/.."

CONFIG="esp32/blink_hello.json"
OUTPUT_DIR=""
SUMMARY_JSON=""
DRY_RUN=0
BUILD_ONLY=0
TIME_BUDGET_S=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --summary-json) SUMMARY_JSON="$2"; shift 2 ;;
    --time-budget-s) TIME_BUDGET_S="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --build-only) BUILD_ONLY=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

expand_home() {
  local p="$1"
  if [[ "$p" == "~/"* ]]; then
    printf '%s\n' "$HOME/${p:2}"
  else
    printf '%s\n' "$p"
  fi
}

PY="${A2179_ESP32_PYTHON:-${A2179_CI_PYTHON:-}}"
if [[ -z "$PY" || ! -x "$PY" ]]; then
  if command -v python3.11 >/dev/null 2>&1; then PY="$(command -v python3.11)"
  elif command -v uv >/dev/null 2>&1; then PY="$(uv python find 3.11 2>/dev/null || true)"
  fi
fi
if [[ -z "${PY}" || ! -x "${PY}" ]]; then
  PY="$(command -v python3)"
fi

eval "$("$PY" - "$CONFIG" <<'PY'
import json, shlex, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
def emit(k, v):
    print(f"{k}={shlex.quote(str(v))}")
emit("CFG_ID", cfg.get("id", "esp32-blink-hello"))
emit("CFG_IDF", cfg.get("idf_version", "v5.5.7"))
emit("CFG_TARGET", cfg.get("target", "esp32"))
emit("CFG_OUT", cfg.get("output_dir", "~/.a2179_monitor/esp32/runs/esp32-blink-hello"))
emit("CFG_QEMU_SECONDS", cfg.get("qemu_seconds", 25))
emit("CFG_MIN_BLINK", cfg.get("min_blink_cycles", 1))
emit("CFG_REQUIRE_PERIPH", 1 if cfg.get("require_periph_check", False) else 0)
emit("CFG_RUN_SESSION", 1 if cfg.get("run_session_check", False) else 0)
PY
)"

if [[ -z "$OUTPUT_DIR" ]]; then OUTPUT_DIR="$CFG_OUT"; fi
OUTPUT_DIR="$(expand_home "$OUTPUT_DIR")"
ROOT_ENV="${A2179_ESP32_HOME:-$HOME/.a2179_monitor/esp32}"
IDF_DIR="$ROOT_ENV/esp-idf-${CFG_IDF}"
export IDF_TOOLS_PATH="${IDF_TOOLS_PATH:-$ROOT_ENV/tools}"

echo "[esp32-ci] python=$PY"
echo "[esp32-ci] idf=$CFG_IDF target=$CFG_TARGET"
echo "[esp32-ci] output=$OUTPUT_DIR"
echo "[esp32-ci] env=$ROOT_ENV"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[esp32-ci] dry run: would bootstrap ESP-IDF, build esp32/, run QEMU, collect traces"
  exit 0
fi

mkdir -p "$ROOT_ENV" "$IDF_TOOLS_PATH" "$OUTPUT_DIR"

# ESP-IDF install.sh calls `python`, which is absent on the Intel Mac runner.
mkdir -p "$ROOT_ENV/bin"
ln -sf "$PY" "$ROOT_ENV/bin/python"
ln -sf "$PY" "$ROOT_ENV/bin/python3"
export PATH="$ROOT_ENV/bin:$PATH:/opt/local/bin:/usr/local/bin"

need_cmd() { command -v "$1" >/dev/null 2>&1; }

find_uv() {
  local c
  if command -v uv >/dev/null 2>&1; then command -v uv; return 0; fi
  for c in /opt/local/bin/uv "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
    if [[ -x "$c" ]]; then printf '%s\n' "$c"; return 0; fi
  done
  return 1
}

cmake_major=""
if need_cmd cmake; then
  cmake_major="$(cmake --version | head -1 | awk '{print $3}' | cut -d. -f1)"
fi
if ! need_cmd cmake || ! need_cmd ninja || [[ "$cmake_major" == "4" ]]; then
  echo "[esp32-ci] installing cmake 3.x and ninja into the isolated esp32 tools dir"
  PYTOOLS="$ROOT_ENV/pytools"
  mkdir -p "$PYTOOLS"
  UV_BIN="$(find_uv || true)"
  if [[ -n "$UV_BIN" ]]; then
    "$UV_BIN" pip install --python "$PY" --target "$PYTOOLS" "cmake>=3.16,<4" ninja
  elif "$PY" -m pip --version >/dev/null 2>&1; then
    "$PY" -m pip install --target "$PYTOOLS" "cmake>=3.16,<4" ninja
  else
    echo "[esp32-ci] neither uv nor pip is available to install cmake and ninja" >&2
    exit 3
  fi
  export PATH="$PYTOOLS/bin:$PATH"
  export PYTHONPATH="$PYTOOLS${PYTHONPATH:+:$PYTHONPATH}"
fi
if ! need_cmd cmake || ! need_cmd ninja; then
  echo "[esp32-ci] cmake or ninja is still missing" >&2
  exit 3
fi

if [[ ! -f "$IDF_DIR/tools/idf.py" ]]; then
  echo "[esp32-ci] cloning ESP-IDF $CFG_IDF"
  rm -rf "$IDF_DIR"
  git clone --branch "$CFG_IDF" --depth 1 --recursive --shallow-submodules \
    https://github.com/espressif/esp-idf.git "$IDF_DIR"
fi

install_intel_mac_qemu() {
  # ESP-IDF v5.5.7 asks for qemu-xtensa esp_develop_9.2.2_20260417.
  # That release asset named x86_64-apple-darwin is an arm64 binary, so the Intel Mac
  # runner fails with "Bad CPU type in executable". The 20261109 x86_64 darwin build is real x86_64.
  local dest="$ROOT_ENV/qemu-xtensa-x86_64"
  local bin="$dest/qemu/bin/qemu-system-xtensa"
  if [[ -x "$bin" ]]; then
    export PATH="$dest/qemu/bin:$PATH"
    prepare_intel_mac_qemu_libs "$bin"
    return 0
  fi
  local url="https://github.com/espressif/qemu/releases/download/esp-develop-9.2.2-20261109/qemu-xtensa-softmmu-esp_develop_9.2.2_20261109-x86_64-apple-darwin.tar.xz"
  echo "[esp32-ci] installing Intel macOS qemu-xtensa from esp-develop-9.2.2-20261109"
  mkdir -p "$dest"
  curl -fsSL "$url" -o "$dest/qemu.tar.xz"
  tar -xJf "$dest/qemu.tar.xz" -C "$dest"
  export PATH="$dest/qemu/bin:$PATH"
  prepare_intel_mac_qemu_libs "$bin"
  [[ -x "$bin" ]]
}

prepare_intel_mac_qemu_libs() {
  local bin="$1"
  local libdir="$ROOT_ENV/qemu-libs"
  mkdir -p "$libdir"
  echo "[esp32-ci] qemu library probe"
  ls -l /usr/local/opt/pixman/lib/libpixman-1.0.dylib /opt/local/lib/libpixman-1.0.dylib /usr/local/lib/libpixman-1.0.dylib 2>&1 || true
  ls -l /usr/local/opt/libgcrypt/lib/libgcrypt.20.dylib /opt/local/lib/libgcrypt.20.dylib 2>&1 || true
  ls -l /usr/local/opt/sdl2-compat/lib/libSDL2-2.0.0.dylib /opt/local/lib/libSDL2-2.0.0.dylib 2>&1 || true
  command -v brew || true
  command -v port || true
  command -v cc || true
  command -v clang || true
  # If Homebrew Intel libs are absent, point the absolute load paths at copies we can provide.
  local pix gcrypt sdl
  pix="$(ls /usr/local/opt/pixman/lib/libpixman-1.0.dylib /opt/local/lib/libpixman-1.0.dylib /usr/local/lib/libpixman-1.0.dylib "$libdir/libpixman-1.0.dylib" 2>/dev/null | head -1 || true)"
  gcrypt="$(ls /usr/local/opt/libgcrypt/lib/libgcrypt.20.dylib /opt/local/lib/libgcrypt.20.dylib "$libdir/libgcrypt.20.dylib" 2>/dev/null | head -1 || true)"
  sdl="$(ls /usr/local/opt/sdl2-compat/lib/libSDL2-2.0.0.dylib /usr/local/opt/sdl2/lib/libSDL2-2.0.0.dylib /opt/local/lib/libSDL2-2.0.0.dylib "$libdir/libSDL2-2.0.0.dylib" 2>/dev/null | head -1 || true)"
  if [[ -z "$pix" || -z "$gcrypt" || -z "$sdl" ]]; then
    build_qemu_deps "$libdir" || true
    pix="$(ls "$libdir"/libpixman-1.0.dylib "$libdir"/libpixman-1*.dylib 2>/dev/null | head -1 || true)"
    gcrypt="$(ls "$libdir"/libgcrypt.20.dylib "$libdir"/libgcrypt*.dylib 2>/dev/null | head -1 || true)"
    sdl="$(ls "$libdir"/libSDL2-2.0.0.dylib "$libdir"/libSDL2*.dylib 2>/dev/null | head -1 || true)"
  fi
  # Absolute paths under ~/.a2179_monitor are longer than the Mach-O load-command
  # slot, so install_name_tool cannot point QEMU at qemu-libs directly.
  # Copy the dylibs beside the binary and use @executable_path, which fits.
  local qlib
  qlib="$(cd "$(dirname "$bin")/.." && pwd)/lib"
  mkdir -p "$qlib"
  copy_qemu_lib() {
    local src="$1"
    local name="$2"
    if [[ -n "$src" && -e "$src" ]]; then
      cp -f "$src" "$qlib/$name"
    fi
  }
  copy_qemu_lib "$pix" libpixman-1.0.dylib
  copy_qemu_lib "$gcrypt" libgcrypt.20.dylib
  copy_qemu_lib "$sdl" libSDL2-2.0.0.dylib
  # Prebuilt Intel macOS libraries from conda-forge tar.bz2 packages.
  # The runner has no Homebrew libgcrypt, and the local source build has not
  # produced libgcrypt.20.dylib. Python tarfile extracts bz2 without bzip2.
  fetch_conda_dylib() {
    local url="$1"
    local member="$2"
    local dest="$3"
    local archive="$4"
    if [[ -f "$dest" ]]; then
      return 0
    fi
    echo "[esp32-ci] fetching $(basename "$dest")"
    curl -fsSL "$url" -o "$archive"
    "$PY" - "$archive" "$member" "$dest" <<'PY'
import sys, tarfile
arc, member, dest = sys.argv[1:]
with tarfile.open(arc) as tf:
    data = tf.extractfile(member).read()
with open(dest, "wb") as fh:
    fh.write(data)
PY
  }
  mkdir -p "$libdir/conda"
  fetch_conda_dylib \
    "https://conda.anaconda.org/conda-forge/osx-64/libgcrypt-1.10.1-h5eb16cf_0.tar.bz2" \
    "lib/libgcrypt.20.dylib" "$qlib/libgcrypt.20.dylib" "$libdir/conda/libgcrypt.tar.bz2" || true
  fetch_conda_dylib \
    "https://conda.anaconda.org/conda-forge/osx-64/libgpg-error-1.45-h8d84a1d_0.tar.bz2" \
    "lib/libgpg-error.0.dylib" "$qlib/libgpg-error.0.dylib" "$libdir/conda/libgpg-error.tar.bz2" || true
  fetch_conda_dylib \
    "https://conda.anaconda.org/conda-forge/osx-64/gettext-0.19.8.1-haf92f58_1004.tar.bz2" \
    "lib/libintl.8.dylib" "$qlib/libintl.8.dylib" "$libdir/conda/gettext.tar.bz2" || true
  fetch_conda_dylib \
    "https://conda.anaconda.org/conda-forge/osx-64/libiconv-1.17-hac89ed1_0.tar.bz2" \
    "lib/libiconv.2.dylib" "$qlib/libiconv.2.dylib" "$libdir/conda/libiconv.tar.bz2" || true
  for dep in libgpg-error.0.dylib libintl.8.dylib libiconv.2.dylib; do
    if [[ -f "$libdir/$dep" ]]; then
      cp -f "$libdir/$dep" "$qlib/$dep"
    elif [[ -f "$libdir/prefix/lib/$dep" ]]; then
      cp -f "$libdir/prefix/lib/$dep" "$qlib/$dep"
    fi
  done
  if command -v install_name_tool >/dev/null 2>&1; then
    if [[ -f "$qlib/libpixman-1.0.dylib" ]]; then
      install_name_tool -change /usr/local/opt/pixman/lib/libpixman-1.0.dylib @executable_path/../lib/libpixman-1.0.dylib "$bin" || true
    fi
    if [[ -f "$qlib/libgcrypt.20.dylib" ]]; then
      install_name_tool -change /usr/local/opt/libgcrypt/lib/libgcrypt.20.dylib @executable_path/../lib/libgcrypt.20.dylib "$bin" || true
      install_name_tool -change "$libdir/libgcrypt.20.dylib" @executable_path/../lib/libgcrypt.20.dylib "$bin" || true
    fi
    if [[ -f "$qlib/libSDL2-2.0.0.dylib" ]]; then
      install_name_tool -change /usr/local/opt/sdl2-compat/lib/libSDL2-2.0.0.dylib @executable_path/../lib/libSDL2-2.0.0.dylib "$bin" || true
    fi
    if [[ -f "$qlib/libgcrypt.20.dylib" ]]; then
      install_name_tool -change "$libdir/prefix/lib/libgpg-error.0.dylib" @loader_path/libgpg-error.0.dylib "$qlib/libgcrypt.20.dylib" || true
      install_name_tool -change "$libdir/libgpg-error.0.dylib" @loader_path/libgpg-error.0.dylib "$qlib/libgcrypt.20.dylib" || true
    fi
    if [[ -f "$qlib/libgpg-error.0.dylib" ]]; then
      install_name_tool -change "$libdir/prefix/lib/libintl.8.dylib" @loader_path/libintl.8.dylib "$qlib/libgpg-error.0.dylib" || true
    fi
    codesign -s - -f "$bin" || true
    codesign -s - -f "$qlib"/*.dylib || true
  fi
  echo "[esp32-ci] qemu libs in $qlib"
  ls -l "$qlib" || true
  if command -v otool >/dev/null 2>&1; then
    otool -L "$bin" || true
  fi
  "$bin" --version || true
  echo "[esp32-ci] qemu libs dir:"
  ls -l "$libdir" || true
  otool -L "$bin" || true
}

build_qemu_deps() {
  local libdir="$1"
  local src="$ROOT_ENV/qemu-deps-src"
  mkdir -p "$src" "$libdir"
  local cc="$(command -v clang || command -v cc || true)"
  if [[ -z "$cc" ]]; then
    echo "[esp32-ci] no C compiler to build QEMU libraries"
    return 1
  fi
  if [[ ! -f "$libdir/libpixman-1.0.dylib" ]]; then
    echo "[esp32-ci] building pixman for QEMU"
    curl -fsSL -o "$src/pixman.tar.gz" https://cairographics.org/releases/pixman-0.42.2.tar.gz
    tar -xzf "$src/pixman.tar.gz" -C "$src"
    ( cd "$src/pixman-0.42.2" && ./configure --prefix="$libdir/prefix" --disable-static && make -j2 && make install )
    cp "$libdir/prefix/lib/libpixman-1.0.dylib" "$libdir/" || cp "$libdir/prefix/lib/"libpixman*.dylib "$libdir/" || true
  fi
  if [[ ! -f "$libdir/libgcrypt.20.dylib" ]]; then
    echo "[esp32-ci] building libgpg-error and libgcrypt for QEMU"
    curl -fsSL -o "$src/libgpg-error.tar.gz" https://gnupg.org/ftp/gcrypt/libgpg-error/libgpg-error-1.50.tar.gz
    tar -xzf "$src/libgpg-error.tar.gz" -C "$src"
    ( cd "$src/libgpg-error-1.50" && ./configure --prefix="$libdir/prefix" --disable-static && make -j2 && make install ) > "$libdir/libgpg-error-build.log" 2>&1 || { echo "[esp32-ci] libgpg-error build failed"; tail -40 "$libdir/libgpg-error-build.log"; }
    curl -fsSL -o "$src/libgcrypt.tar.gz" https://gnupg.org/ftp/gcrypt/libgcrypt/libgcrypt-1.10.3.tar.gz
    tar -xzf "$src/libgcrypt.tar.gz" -C "$src"
    ( cd "$src/libgcrypt-1.10.3" && ./configure --prefix="$libdir/prefix" --disable-static --with-libgpg-error-prefix="$libdir/prefix" && make -j2 && make install ) > "$libdir/libgcrypt-build.log" 2>&1 || { echo "[esp32-ci] libgcrypt build failed"; tail -60 "$libdir/libgcrypt-build.log"; }
    cp "$libdir/prefix/lib/libgcrypt.20.dylib" "$libdir/" || true
    cp "$libdir/prefix/lib/libgpg-error.0.dylib" "$libdir/" || true
    if [[ -f "$libdir/libgcrypt.20.dylib" ]] && command -v install_name_tool >/dev/null 2>&1; then
      install_name_tool -change "$libdir/prefix/lib/libgpg-error.0.dylib" "$libdir/libgpg-error.0.dylib" "$libdir/libgcrypt.20.dylib" || true
    fi
  fi
  if [[ ! -f "$libdir/libSDL2-2.0.0.dylib" ]]; then
    echo "[esp32-ci] building SDL2 for QEMU"
    curl -fsSL -o "$src/sdl2.tar.gz" https://github.com/libsdl-org/SDL/releases/download/release-2.30.11/SDL2-2.30.11.tar.gz
    tar -xzf "$src/sdl2.tar.gz" -C "$src"
    ( cd "$src/SDL2-2.30.11" && ./configure --prefix="$libdir/prefix" --disable-static && make -j2 && make install )
    cp "$libdir/prefix/lib/libSDL2-2.0.0.dylib" "$libdir/" || true
  fi
}

if [[ ! -f "$ROOT_ENV/.installed-${CFG_IDF}" ]]; then
  echo "[esp32-ci] installing ESP-IDF tools for $CFG_TARGET"
  (
    cd "$IDF_DIR"
    ./install.sh "$CFG_TARGET"
  )
  if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "x86_64" ]]; then
    install_intel_mac_qemu
  else
    ( cd "$IDF_DIR" && ./tools/idf_tools.py install qemu-xtensa )
  fi
  touch "$ROOT_ENV/.installed-${CFG_IDF}"
fi

if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "x86_64" ]]; then
  install_intel_mac_qemu
fi

# export.sh is not nounset-safe on every release
set +u
# shellcheck disable=SC1091
. "$IDF_DIR/export.sh"
set -u

BUILD_DIR="$OUTPUT_DIR/build"
mkdir -p "$BUILD_DIR"

echo "[esp32-ci] running Python hardware & tooling tests"
"$PY" esp32/tests/test_hardware.py
"$PY" esp32/tests/test_web_screen.py
"$PY" esp32/tests/test_native_prog.py
"$PY" esp32/tests/test_hosc.py

CC_BIN="$(command -v clang || command -v gcc || command -v cc || true)"
if [[ -n "$CC_BIN" ]]; then
  echo "[esp32-ci] running Handheld OS C unit tests with $CC_BIN"
  "$CC_BIN" -std=c11 -Wall -Wextra -Werror -Iesp32/main/include \
    esp32/tests/test_handheld_os.c \
    esp32/main/trace.c \
    esp32/main/bus.c \
    esp32/main/periph_drv.c \
    esp32/main/periph_check.c \
    esp32/main/ctrl_chan.c \
    esp32/main/sha256_util.c \
    esp32/main/periph_mgr.c \
    esp32/main/power_mgr.c \
    esp32/main/sensors.c \
    esp32/main/epd_ui.c \
    esp32/main/app_dl.c \
    esp32/main/ota_mgr.c \
    esp32/main/web_screen.c \
    esp32/main/native_prog.c \
    esp32/main/ext_fs.c \
    -lm -o "$OUTPUT_DIR/test_handheld_os"
  "$OUTPUT_DIR/test_handheld_os" > "$OUTPUT_DIR/c_tests.log"
  grep -v '^A2179TRACE ' "$OUTPUT_DIR/c_tests.log"
  echo "[esp32-ci] running peripheral bus communication check (host harness)"
  "$CC_BIN" -std=c11 -Wall -Wextra -Werror -Iesp32/main/include \
    esp32/tests/test_periph_bus.c \
    esp32/main/trace.c \
    esp32/main/bus.c \
    esp32/main/periph_drv.c \
    esp32/main/periph_check.c \
    esp32/main/sha256_util.c \
    esp32/main/periph_mgr.c \
    esp32/main/power_mgr.c \
    esp32/main/sensors.c \
    esp32/main/epd_ui.c \
    esp32/main/app_dl.c \
    esp32/main/ota_mgr.c \
    esp32/main/web_screen.c \
    esp32/main/native_prog.c \
    esp32/main/ext_fs.c \
    -lm -o "$OUTPUT_DIR/test_periph_bus"
  "$OUTPUT_DIR/test_periph_bus" > "$OUTPUT_DIR/periph_bus_host.log"
  grep -v '^A2179TRACE ' "$OUTPUT_DIR/periph_bus_host.log"
  echo "[esp32-ci] running native Xtensa loader C tests (host harness)"
  "$CC_BIN" -std=c11 -Wall -Wextra -Werror -Iesp32/main/include \
    esp32/tests/test_native_prog.c \
    esp32/main/native_prog.c \
    esp32/main/ext_fs.c \
    esp32/main/trace.c \
    esp32/main/bus.c \
    esp32/main/periph_drv.c \
    esp32/main/periph_check.c \
    esp32/main/ctrl_chan.c \
    esp32/main/sha256_util.c \
    esp32/main/periph_mgr.c \
    esp32/main/power_mgr.c \
    esp32/main/sensors.c \
    esp32/main/epd_ui.c \
    esp32/main/app_dl.c \
    esp32/main/ota_mgr.c \
    esp32/main/web_screen.c \
    -lm -o "$OUTPUT_DIR/test_native_prog"
  "$OUTPUT_DIR/test_native_prog" > "$OUTPUT_DIR/native_prog_host.log"
  grep -v '^A2179TRACE ' "$OUTPUT_DIR/native_prog_host.log"

  echo "[esp32-ci] running external control channel C tests (host harness)"
  "$CC_BIN" -std=c11 -Wall -Wextra -Werror -Iesp32/main/include \
    esp32/tests/test_ctrl_chan.c \
    esp32/main/trace.c \
    esp32/main/bus.c \
    esp32/main/periph_drv.c \
    esp32/main/periph_check.c \
    esp32/main/ctrl_chan.c \
    esp32/main/sha256_util.c \
    esp32/main/periph_mgr.c \
    esp32/main/power_mgr.c \
    esp32/main/sensors.c \
    esp32/main/epd_ui.c \
    esp32/main/app_dl.c \
    esp32/main/ota_mgr.c \
    esp32/main/web_screen.c \
    esp32/main/native_prog.c \
    esp32/main/ext_fs.c \
    -lm -o "$OUTPUT_DIR/test_ctrl_chan"
  "$OUTPUT_DIR/test_ctrl_chan" > "$OUTPUT_DIR/ctrl_chan_host.log"
  grep -v '^A2179TRACE ' "$OUTPUT_DIR/ctrl_chan_host.log"
else
  echo "[esp32-ci] warning: no host C compiler found, skipping host C unit tests"
fi

echo "[esp32-ci] building firmware"
rm -f esp32/sdkconfig
idf.py -C esp32 -B "$BUILD_DIR" -DIDF_TARGET="$CFG_TARGET" build

if [[ "$BUILD_ONLY" -eq 1 ]]; then
  echo "[esp32-ci] build only, skipping QEMU"
  exit 0
fi

FLASH_IMAGE="$OUTPUT_DIR/flash_image.bin"
echo "[esp32-ci] merging flash image"
idf.py -C esp32 -B "$BUILD_DIR" merge-bin -o "$FLASH_IMAGE" --fill-flash-size 4MB

QEMU_SECONDS="$CFG_QEMU_SECONDS"
if [[ -n "$TIME_BUDGET_S" && "$TIME_BUDGET_S" -gt 0 && "$QEMU_SECONDS" -gt "$TIME_BUDGET_S" ]]; then
  QEMU_SECONDS="$TIME_BUDGET_S"
fi

echo "[esp32-ci] starting QEMU for up to ${QEMU_SECONDS}s"
"$PY" esp32/tools/run_qemu.py --flash-image "$FLASH_IMAGE" --out-dir "$OUTPUT_DIR" --seconds "$QEMU_SECONDS"

echo "[esp32-ci] collecting traces"
set +e
COLLECT_ARGS=(--uart "$OUTPUT_DIR/uart.log" --out-dir "$OUTPUT_DIR" --min-blink-cycles "$CFG_MIN_BLINK")
if [[ "${CFG_REQUIRE_PERIPH:-0}" == "1" ]]; then
  COLLECT_ARGS+=(--require-periph-check)
fi
if [[ -n "$SUMMARY_JSON" ]]; then
  COLLECT_ARGS+=(--summary-json "$SUMMARY_JSON")
fi
"$PY" esp32/tools/trace_collect.py "${COLLECT_ARGS[@]}"
rc=$?
set -e

# Export rendered E-Ink framebuffer frames (PBM) from UART trace if present.
if [[ -f "$OUTPUT_DIR/uart.log" ]]; then
  "$PY" esp32/tools/epd_viewer.py --log "$OUTPUT_DIR/uart.log" --save-pbm "$OUTPUT_DIR/epd_frames" || true
fi

# Keep a copy of the firmware binaries where Wokwi expects them for a manual run.
mkdir -p esp32/build
for stem in handheld_os blink_hello; do
  if [[ -f "$BUILD_DIR/${stem}.bin" ]]; then
    cp "$BUILD_DIR/${stem}.bin" "esp32/build/${stem}.bin" || true
  fi
  if [[ -f "$BUILD_DIR/${stem}.elf" ]]; then
    cp "$BUILD_DIR/${stem}.elf" "esp32/build/${stem}.elf" || true
  fi
done

if [[ "$rc" -eq 0 && "${CFG_RUN_SESSION:-0}" == "1" ]]; then
  echo "[esp32-ci] running long-lived QEMU scripted scenario check"
  set +e
  "$PY" esp32/tools/scenario_check.py --flash-image "$FLASH_IMAGE" --out-dir "$OUTPUT_DIR"
  sc_rc=$?
  set -e
  if [[ "$sc_rc" -ne 0 ]]; then
    rc=$sc_rc
  fi
fi

exit "$rc"
