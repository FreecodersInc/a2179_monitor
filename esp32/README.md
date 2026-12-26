# ESP32 emulation and tracing

Classic ESP32 (`esp32`, Xtensa LX6) firmware experiments, next to `music/` and `images/`.

The first experiment builds a small ESP-IDF blink + hello world firmware, runs it in Espressif QEMU, and checks the UART output, including structured trace lines. Wokwi project files are included so the same firmware can be opened as a virtual board with an LED. A tracing layer records firmware events now and is the place later hardware and peripheral traces plug into.

Nothing here changes `music/`, `images/`, or `.github/workflows/`.

## Layout

| Path | Role |
| --- | --- |
| `esp32/README.md` | This document: setup, manual runs, tracing, CI card, troubleshooting. |
| `esp32/CMakeLists.txt` | ESP-IDF project file. |
| `esp32/sdkconfig.defaults` | Target `esp32`, 4 MB flash, UART console at 115200. |
| `esp32/main/` | C firmware: hello world, LED blink, trace hooks. |
| `esp32/main/trace.c`, `esp32/main/include/trace.h` | Firmware side of the tracing layer. |
| `esp32/wokwi.toml`, `esp32/diagram.json` | Wokwi project: classic ESP32 DevKit and an LED on GPIO 2. |
| `esp32/hardware/` | KiCad project foundation: schematic and PCB for the same LED circuit. |
| `esp32/blink_hello.json` | Experiment config used by the CI launcher. |
| `esp32/tools/trace_collect.py` | Trace collector and parser. Turns a UART log into `trace.jsonl` and a verdict. |
| `esp32/tools/run_qemu.py` | Starts `qemu-system-xtensa`, captures UART and the QEMU log, stops QEMU. |
| `esp32/run_ci_esp32.sh` | Isolated environment bootstrap, build, QEMU run, trace check. |
| `ci/requests/esp32_experiment.json` | One-shot CI request card. |

Generated files stay outside git:

- ESP-IDF checkout and tools: `~/.a2179_monitor/esp32/` (`esp-idf-v5.5.7`, `tools`, `venv`)
- Build and run output: `~/.a2179_monitor/esp32/runs/<request-id>/`

## Architecture

```
ci/requests/esp32_experiment.json
        |
        v
ci/run_experiments.py  -->  esp32/run_ci_esp32.sh
                                |
                                +--> isolated ESP-IDF v5.5.7 + qemu-xtensa under ~/.a2179_monitor/esp32
                                |
                                +--> idf.py build   (esp32/main)
                                |
                                +--> tools/run_qemu.py
                                |       qemu-system-xtensa -machine esp32
                                |       UART log + QEMU log
                                |
                                +--> tools/trace_collect.py
                                        trace.jsonl, summary.json
```

Two emulators, one firmware:

1. **Espressif QEMU** runs the firmware and the UART. The first CI check uses QEMU because it is headless and does not need a Wokwi token. QEMU does not light a physical LED, and the GPIO matrix is not fully emulated, so the blink is verified by the trace lines the firmware prints when it drives GPIO 2.
2. **Wokwi** shows the board, the wires and the LED. Use it by hand when you want to see the blink and later attach sensors. The same `A2179TRACE` lines appear on the Wokwi serial monitor.

The tracing layer has three parts:

1. **Firmware hooks.** `trace_event()` writes one line per event to UART0.
2. **Capture.** The QEMU runner saves the raw UART stream and a QEMU log (`-d guest_errors`, plus the monitor is not required for this first check).
3. **Collector.** `trace_collect.py` extracts `A2179TRACE` records, keeps ordinary UART text beside them, and decides whether hello world and the blink were seen.

## Trace line format

Every trace line is one UART line:

```
A2179TRACE {"v":1,"seq":3,"t_us":1500231,"src":"fw","event":"gpio","pin":2,"level":1}
```

| Field | Meaning |
| --- | --- |
| `v` | Format version. Current version is `1`. |
| `seq` | Monotonic sequence number from boot, starting at 1. |
| `t_us` | Microseconds since boot, from `esp_timer_get_time()`. |
| `src` | Producer. `fw` is firmware. Later producers can use `qemu`, `wokwi`, or `host`. |
| `event` | Event name: `boot`, `hello`, `gpio`, `blink`, and later peripheral events. |
| other keys | Event payload. GPIO events carry `pin` and `level` (`0` or `1`). |

Rules for later work:

- One JSON object per line, prefix `A2179TRACE ` followed by a space.
- Do not reuse `seq` values within one boot.
- Unknown keys are kept by the collector.
- Lines that are not trace lines stay in the UART log and are not treated as failures.
- A new event name does not need a collector change unless the verdict should depend on it.

The first firmware emits:

- `boot` once, with chip `esp32`
- `hello` once, with the text `hello world`
- `gpio` on every LED change, with `pin` and `level`
- `blink` after each full on/off cycle, with the cycle count

The plain text line `Hello world from a2179 esp32` is printed as well, so a UART reply is visible without the parser.

## ESP-IDF install

The launcher installs ESP-IDF itself. For a manual install, use the same versions.

Pinned version: **ESP-IDF v5.5.7**, target **esp32**.

Requirements: git, Python 3.10 or newer, CMake, Ninja. On the Intel Mac runner, Python 3.11 comes from uv, the same way `ci/run.sh` finds it.

### macOS (Intel Mac runner)

```bash
# Homebrew or MacPorts. The runner already has uv and Python 3.11 from earlier CI setup.
python3.11 -m pip install --user cmake ninja
mkdir -p ~/.a2179_monitor/esp32
git clone --branch v5.5.7 --depth 1 --recursive https://github.com/espressif/esp-idf.git \
  ~/.a2179_monitor/esp32/esp-idf-v5.5.7
cd ~/.a2179_monitor/esp32/esp-idf-v5.5.7
export IDF_TOOLS_PATH="$HOME/.a2179_monitor/esp32/tools"
./install.sh esp32
./tools/idf_tools.py install qemu-xtensa
. ./export.sh
```

`install.sh esp32` downloads the xtensa-esp32 toolchain. Keep `IDF_TOOLS_PATH` under `~/.a2179_monitor/esp32/tools` so this environment stays separate from anything else on the Mac.

### Linux

```bash
sudo apt-get update
sudo apt-get install -y git wget flex bison gperf python3 python3-pip python3-venv \
  cmake ninja-build ccache libffi-dev libssl-dev dfu-util libusb-1.0-0
mkdir -p ~/.a2179_monitor/esp32
git clone --branch v5.5.7 --depth 1 --recursive https://github.com/espressif/esp-idf.git \
  ~/.a2179_monitor/esp32/esp-idf-v5.5.7
cd ~/.a2179_monitor/esp32/esp-idf-v5.5.7
export IDF_TOOLS_PATH="$HOME/.a2179_monitor/esp32/tools"
./install.sh esp32
./tools/idf_tools.py install qemu-xtensa
. ./export.sh
```

Check:

```bash
idf.py --version
qemu-system-xtensa --version
```

## Manual local build

From the repository root, after `export.sh`:

```bash
cd esp32
idf.py set-target esp32
idf.py build
```

The build writes `esp32/build/blink_hello.bin`, `esp32/build/blink_hello.elf`, the bootloader and the partition table. `esp32/build/` is not committed.

Or let the launcher do the isolated setup and the build:

```bash
bash esp32/run_ci_esp32.sh --config esp32/blink_hello.json --build-only
```

## Manual launch on QEMU

Interactive, from `esp32/`, with ESP-IDF exported:

```bash
idf.py qemu
```

Quit with `Ctrl-A`, then `X`.

Headless, the same way CI does it, with a time limit and saved logs:

```bash
bash esp32/run_ci_esp32.sh --config esp32/blink_hello.json
```

Expected UART text includes:

```
Hello world from a2179 esp32
A2179TRACE {"v":1,... "event":"hello" ...}
A2179TRACE {"v":1,... "event":"gpio","pin":2,"level":1 ...}
A2179TRACE {"v":1,... "event":"gpio","pin":2,"level":0 ...}
```

Outputs of a run, under `~/.a2179_monitor/esp32/runs/<id>/`:

- `uart.log` raw serial output
- `qemu.log` QEMU log
- `trace.jsonl` parsed trace events
- `summary.json` verdict: build ok, hello seen, blink seen, trace counts

## Manual launch on Wokwi

Wokwi uses the firmware built by ESP-IDF.

1. Build once, so `esp32/build/blink_hello.bin` and `esp32/build/blink_hello.elf` exist.
2. Open the folder `esp32/` in VS Code with the Wokwi extension, or use `wokwi-cli`.
3. `esp32/wokwi.toml` points at those build outputs. `esp32/diagram.json` is a classic ESP32 DevKit with an LED and a 220 ohm resistor on GPIO 2.
4. Start the simulation. The LED on GPIO 2 blinks, and the serial monitor shows the hello line and the `A2179TRACE` lines.

VS Code:

```bash
cd esp32
idf.py build
# then: Wokwi: Start Simulator
```

Command line, if `wokwi-cli` is installed and `WOKWI_CLI_TOKEN` is set:

```bash
cd esp32
wokwi-cli --timeout 15000 --serial-log-file wokwi-serial.log .
python3 tools/trace_collect.py --uart wokwi-serial.log --out-dir wokwi-trace
```

The CLI token comes from wokwi.com. CI does not call Wokwi, so a missing token does not fail the first check.

## Tracing usage

Parse any saved UART log:

```bash
python3 esp32/tools/trace_collect.py \
  --uart ~/.a2179_monitor/esp32/runs/esp32-blink-hello-qemu-2026-12-26/uart.log \
  --out-dir ~/.a2179_monitor/esp32/runs/esp32-blink-hello-qemu-2026-12-26
```

The collector writes `trace.jsonl` and prints a small JSON verdict. Exit code 0 means the hello event and at least one LED on and one LED off were found. Exit code 1 means the UART log is missing those events.

To add a new firmware event later, call `trace_event()` from the firmware and document the event name here. To add a host-side or emulator-side source, write lines in the same format with a different `src`, then concatenate them before the collector, or pass the extra log with `--extra`.

## CI request card

`ci/requests/esp32_experiment.json` is a one-shot request, like `ci/requests/music_generation.json` and `ci/requests/image_generation.json`.

```json
{
  "id": "esp32-blink-hello-qemu-2026-12-26",
  "config": "esp32/blink_hello.json",
  "output_dir": "~/.a2179_monitor/esp32/runs/esp32-blink-hello-qemu-2026-12-26",
  "time_budget_s": 3600
}
```

CI runs `esp32/run_ci_esp32.sh`. The first run creates the isolated ESP-IDF environment on the runner. Later runs reuse it. The request is fulfilled when `results/latest/fulfilled.json` lists its id under `esp32`.

A push that changes `ci/run_experiments.py` is shared CI code, so the runner uses the full test pipeline and also runs a pending esp32 request. The workflow file is not changed.

The step summary is copied into the CI reports under `reports/esp32/<id>/summary.json`.

## Troubleshooting

### Intel Mac runner

- **`cmake` or `ninja` not found.** Install them into the user environment: `python3.11 -m pip install --user cmake ninja`. The launcher installs them itself with uv when uv is present, including on the runner venv that has no pip.
- **`python3` is 3.9.** Do not use the macOS system Python. Use the uv Python 3.11 that `ci/run.sh` already uses, or `python3.11`.
- **Toolchain download fails.** Check network access from the runner to GitHub and `dl.espressif.com`. Re-run `./install.sh esp32` inside the ESP-IDF checkout with `IDF_TOOLS_PATH=$HOME/.a2179_monitor/esp32/tools`.
- **`qemu-system-xtensa` missing after install.** Run `./tools/idf_tools.py install qemu-xtensa` and source `export.sh` again. The macOS Intel archive is `qemu-xtensa-softmmu-*-x86_64-apple-darwin.tar.xz`.
- **QEMU starts and prints nothing.** Confirm the merged flash image exists and that the machine is `esp32`, not `esp32s3`. Look at `qemu.log`.
- **Gatekeeper or quarantine on downloaded tools.** If macOS blocks a downloaded binary, the isolated tools directory may need `xattr -dr com.apple.quarantine` on that directory. Do this only for `~/.a2179_monitor/esp32/tools`.

### Linux

- **Missing packages.** Install the apt packages listed above. `idf_tools.py` reports the missing ones.
- **Permission errors under `~/.a2179_monitor`.** The runner user must be able to write its home directory. Do not install ESP-IDF into the repository.
- **QEMU exits immediately.** Read `uart.log` and `qemu.log`. A bad flash image usually means `idf.py build` failed earlier; the launcher stops before QEMU in that case.

### Both

- **Build directory from another target.** Run `idf.py fullclean` in `esp32/`, then `idf.py set-target esp32`.
- **No `A2179TRACE` lines.** The firmware did not reach `app_main`, or the UART log is from a different run. Check `uart.log` for a panic or a boot loop.
- **Wokwi says firmware not found.** Build first. The paths in `wokwi.toml` are relative to `esp32/`.
- **Wokwi CLI asks for a token.** Set `WOKWI_CLI_TOKEN`. The QEMU path does not need it.


## Schematic and PCB foundation

`esp32/hardware/` holds the KiCad project for the same blink circuit: classic ESP32, LED on GPIO 2, 220 ohm resistor.

1. `blink_hello.kicad_pro` is the project to open.
2. `blink_hello.kicad_sch` is the schematic foundation.
3. `blink_hello.kicad_pcb` is the board foundation, where routing starts after the schematic has the parts.

This is separate from the firmware trace lines. The trace lines record GPIO events on UART. The KiCad files are the schematic and the PCB.

```bash
kicad esp32/hardware/blink_hello.kicad_pro
```

See `esp32/hardware/README.md`.

## Local usage

```bash
python3 esp32/tools/trace_collect.py --help
bash esp32/run_ci_esp32.sh --config esp32/blink_hello.json --dry-run
bash esp32/run_ci_esp32.sh --config esp32/blink_hello.json
```
