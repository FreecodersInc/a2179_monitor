# ESP32 Handheld — Schematic, Simple OS, Emulation & Tests

Classic ESP32 (`ESP32-WROVER-E`, Xtensa LX6, 4 MB Flash + 8 MB integrated QSPI PSRAM) handheld device design, modular ESP-IDF OS, KiCad 8 schematic, Wokwi virtual board, local E-Ink screen emulator, and automated C + Python + QEMU test suite.

Nothing here changes `music/`, `images/`, or `.github/workflows/`.

> **Note on "nft" -> NFC:** In the hardware specification, `nft` appeared right next to the pressure, accelerometer, and magnetometer sensors. We interpreted this as **NFC** (13.56 MHz transceiver, `PN532` on I2C `0x24`).

## 1. Layout

| Path | Role |
| --- | --- |
| `esp32/hardware/handheld.kicad_*` | KiCad 8 project, schematic, and 4-layer PCB outline for the handheld board. |
| `esp32/hardware/pinout.json` | Machine-readable conflict-free GPIO, power-rail, and I2C address map. |
| `esp32/hardware/BOM.md` | Complete Bill of Materials (MCU, e-ink, power/INA219, sensors, NFC, flash, GPS, encoder, buttons). |
| `esp32/hardware/README.md` | Power architecture diagram, pinout table, and I2C address map. |
| `esp32/partitions.csv` | 4 MB A/B OTA partition table (`nvs`, `otadata`, `ota_0`, `ota_1`, `storage`). |
| `esp32/main/` | Modular ESP-IDF Handheld OS in C (`periph_mgr`, `power_mgr`, `sensors`, `epd_ui`, `app_dl`, `ota_mgr`, `sha256_util`, `trace`). |
| `esp32/diagram.json`, `esp32/wokwi.toml` | Wokwi virtual board (ESP32, OLED mirror, KY-040 rotary encoder, Back/Action buttons, MPU6050, status & power-rail LEDs). |
| `esp32/tools/epd_viewer.py` | **Local E-Ink Screen Emulator** (296×128 monochrome GUI window, terminal ASCII mode, or PBM export). |
| `esp32/tools/run_qemu.py` | Launches Espressif `qemu-system-xtensa` and captures UART + QEMU logs. |
| `esp32/tools/trace_collect.py` | Parses `A2179TRACE` JSONL events and verifies all OS subsystems. |
| `esp32/tests/test_handheld_os.c` | Native host C unit test suite (7 test groups covering every OS subsystem). |
| `esp32/tests/test_hardware.py` | Python test suite validating pinout conflicts, KiCad schematic, Wokwi diagram, OTA partitions, EPD viewer, and trace collector. |
| `esp32/run_ci_esp32.sh` | Isolated CI/local runner: runs tests, builds ESP-IDF firmware, boots QEMU, collects traces, exports EPD frames. |

## 2. OS Subsystems

1. **Peripheral Manager (`periph_mgr.c`)**: Registry of all 13 peripherals (`epd`, `pwr_mon`, `pressure`, `accel`, `mag`, `nfc`, `ext_flash`, `psram`, `gps`, `buttons`, `encoder`, `wifi`, `ble`) with runtime `enable`/`disable` and ref-counted high-side MOSFET rail gating (`GPIO 26` -> `3V3_SENS`, `GPIO 14` -> `3V3_AUX`).
2. **Power Manager (`power_mgr.c`)**: `ACTIVE`, `LOW_POWER` (disables Wi-Fi, BLE, GPS, NFC), and `DEEP_SLEEP` (gates off all non-essential rails, prepares RTC wakeup on `ENC_SW`/`BTN_BACK`) with battery voltage/current/power/SOC telemetry via INA219.
3. **Sensors, Storage & Inputs (`sensors.c`)**: BMP280 pressure/temp, LSM303AGR accel/mag/heading, PN532 NFC tag read, NEO-M8N GPS with real NMEA-0183 `$GPGGA` XOR-checksum parser, W25Q128JV 16 MB external SPI flash, 8 MB PSRAM self-test, 3-sample debounced buttons, and Gray-code quadrature infinite-rotation rotary encoder.
4. **E-Ink UI & Framebuffer (`epd_ui.c`)**: 296×128 1-bit monochrome framebuffer with 5 screens (`HOME`, `SENSORS`, `PERIPHERALS`, `APPS`, `OTA`) navigated by rotary encoder + buttons. Emits compact RLE `epd_frame` events over `A2179TRACE`.
5. **Wi-Fi / BLE App Download Manager (`app_dl.c`)**: Downloads and verifies program manifests + binary payloads with FIPS 180-4 SHA-256 into external SPI flash; refuses downloads when the corresponding radio or external flash is disabled.
6. **OS Self-Update / OTA (`ota_mgr.c`)**: A/B OTA state machine (`ota_0` <-> `ota_1`) with semver upgrade validation, SHA-256 verification, boot confirmation, and automatic rollback on failed health check.

## 3. Peripheral Bus Communication Check (emulation)

The OS peripheral drivers talk to devices only through the bus layer `esp32/main/bus.c` (`bus.h`): I2C, SPI, UART, GPIO, the SPI PSRAM protocol, and a virtual radio link. The drivers in `esp32/main/periph_drv.c` speak the real device protocols: INA219 registers, BMP280 chip id, calibration and compensation, LSM303AGR WHO_AM_I and output registers, PN532 framed commands with ACK and checksum, SSD1680 commands with D/C, RST and BUSY, W25Q128JV JEDEC, WREN, erase, program and read, NMEA over UART, and quadrature GPIO sampling.

The backend is chosen at `bus_init()`:

* `emu` (default on the host and in Espressif QEMU): virtual responder devices answer the transactions. QEMU emulates the ESP32 CPU, UART0 console, internal SPI flash and GPIO, but it has no models for the external I2C/SPI chips, the GPS, PSRAM or the Wi-Fi/BLE radios. So in QEMU the firmware runs on the emulated CPU and the driver transactions go to these virtual devices inside the firmware. Each peripheral emits an `A2179TRACE` event `periph_check` with `result` PASS or FAIL and the number of bus transactions `txns`, and the run ends with `periph_check_summary`.
* `hw` (compiled with `-DA2179_HW_BUS`, physical board only): the same driver calls go to the real ESP-IDF `i2c_master`, `spi_master`, `uart` and `gpio` drivers.

What is verified where:

| Peripheral | Bus / protocol exercised | Where it runs |
| --- | --- | --- |
| `epd` | SPI + D/C, RST, BUSY GPIO, SSD1680 init, RAM write 4736 bytes, refresh | QEMU CPU + virtual SSD1680, host harness |
| `pwr_mon` (battery V/I) | I2C 0x40, INA219 config, calibration, bus voltage, shunt, current | QEMU CPU + virtual INA219, host harness |
| `pressure` | I2C 0x76, BMP280 id, reset, calibration, ctrl_meas, raw data, compensation | QEMU CPU + virtual BMP280, host harness |
| `accel` | I2C 0x19, LSM303AGR WHO_AM_I_A, CTRL_REG1/4, OUT_X..Z | QEMU CPU + virtual LSM303AGR, host harness |
| `mag` | I2C 0x1E, LSM303AGR WHO_AM_I_M, CFG_REG_A/C, OUTX..Z | QEMU CPU + virtual LSM303AGR, host harness |
| `nfc` | I2C 0x24, PN532 GetFirmwareVersion, SAMConfiguration, InListPassiveTarget | QEMU CPU + virtual PN532, host harness |
| `ext_flash` | SPI CS GPIO15, W25Q128JV JEDEC, WREN, status, sector erase, page program across a page boundary, read | QEMU CPU + virtual W25Q128JV, host harness |
| `psram` | SPI PSRAM protocol 0x9F id, 0x02 write, 0x03 read, 64 KiB pattern | QEMU CPU + virtual SPI PSRAM (QEMU has no PSRAM chip, `psram_hw:false`) |
| `gps` | UART2 byte stream, NMEA-0183 GGA with XOR checksum | QEMU CPU + virtual NEO-M8N stream, host harness |
| `buttons` | GPIO 33/13/32 reads, active low, 3 sample debounce, bounce rejection | QEMU CPU + virtual pin levels, host harness |
| `encoder` | GPIO 36/39 quadrature reads, Gray code decoder | QEMU CPU + virtual pin levels, host harness |
| `wifi` | virtual link frames: association request/response, data frame/ACK | QEMU CPU + virtual AP (no RF in QEMU) |
| `ble` | virtual link frames: HCI reset, LE connection, GATT write response | QEMU CPU + virtual BLE peer (no RF in QEMU) |

Error paths are checked too: INA219 timeout injection, BMP280 access with the sensor rail off (NACK), PN532 absent (NACK), EPD access with the AUX rail off (NACK), W25Q128JV program without WREN (ignored), GPS sentence with a bad checksum (rejected), and button bounce (not counted).

### Run it locally (host harness, no ESP-IDF needed)

```bash
cc -std=c11 -Wall -Wextra -Werror -Iesp32/main/include \
  esp32/tests/test_periph_bus.c \
  esp32/main/trace.c esp32/main/bus.c esp32/main/periph_drv.c esp32/main/periph_check.c \
  esp32/main/sha256_util.c esp32/main/periph_mgr.c esp32/main/power_mgr.c \
  esp32/main/sensors.c esp32/main/epd_ui.c esp32/main/app_dl.c esp32/main/ota_mgr.c \
  -lm -o /tmp/test_periph_bus
/tmp/test_periph_bus | grep '^PERIPH'
echo "exit=$?"   # 0 when all 13 peripherals pass
```

### Run it in Espressif QEMU (ESP-IDF v5.5.7)

```bash
bash esp32/run_ci_esp32.sh --config esp32/periph_check.json
```

This runs the Python and C tests, the host harness, builds the firmware, boots it in QEMU and checks the UART trace. The output directory is `~/.a2179_monitor/esp32/runs/esp32-handheld-periph-bus-qemu-2026-12-27/`.

To print the matrix from any captured UART log:

```bash
python3 esp32/tools/trace_collect.py \
  --uart ~/.a2179_monitor/esp32/runs/esp32-handheld-periph-bus-qemu-2026-12-27/uart.log \
  --out-dir /tmp/periph-check --min-blink-cycles 2 --require-periph-check
```

### How to read the output

```
PERIPH_CHECK pwr_mon   i2c   PASS txns=9 "addr":"0x40","status":"ok","vbat_mv":3980,"current_ma":120,...
...
PERIPH_CHECK_SUMMARY backend=emu passed=13 failed=0 total=13 PASS
```

* One `PERIPH_CHECK` line per peripheral: name, bus, PASS/FAIL, `txns` (bus transactions the OS issued to that device) and key values.
* `txns` must be above 0: a PASS with no transactions would mean nothing was exchanged.
* `backend=emu` means the virtual responder devices; `backend=hw` means real ESP-IDF bus drivers on the board.
* `trace_collect.py --require-periph-check` exits 0 only when the legacy checks pass and all 13 peripherals report PASS. `summary.json` contains `periph_matrix`.
* The sensor readings in emulation come from the virtual devices through the drivers. For example BMP280 returns the datasheet example values (100653 Pa, 25.08 C), not a constant in the driver.

## 4. Quick Local Launch & Live E-Ink Screen Emulator (macOS / Linux)

### Option A: Fast local run + E-Ink Screen Emulator window (no ESP-IDF install required!)

Runs the full C OS unit test suite (which renders live 296×128 E-Ink frames) and immediately opens the interactive **E-Ink Screen Emulator** window:

```bash
# 1. Run Python hardware, KiCad, Wokwi, and tooling tests
python3 esp32/tests/test_hardware.py

# 2. Compile and run the C Handheld OS unit tests
cc -std=c11 -Wall -Wextra -Werror -Iesp32/main/include \
  esp32/tests/test_handheld_os.c \
  esp32/main/trace.c esp32/main/sha256_util.c esp32/main/periph_mgr.c \
  esp32/main/power_mgr.c esp32/main/sensors.c esp32/main/epd_ui.c \
  esp32/main/app_dl.c esp32/main/ota_mgr.c \
  -lm -o /tmp/test_handheld_os
/tmp/test_handheld_os > /tmp/handheld_uart.log

# 3. Open the live E-Ink Screen Emulator GUI window (Tkinter, stdlib only)
python3 esp32/tools/epd_viewer.py --log /tmp/handheld_uart.log --gui

# Or view directly in your terminal (ASCII mode, works over SSH):
python3 esp32/tools/epd_viewer.py --log /tmp/handheld_uart.log --ascii
```

### Option B: Full ESP-IDF Build + Espressif QEMU + E-Ink Screen Emulator

This builds the real Xtensa ESP32 firmware, boots it in Espressif QEMU, verifies all `A2179TRACE` events, exports PBM frames, and opens the screen emulator on the real QEMU UART output:

```bash
# 1. Build ESP-IDF firmware, run all tests, boot QEMU, and collect traces
bash esp32/run_ci_esp32.sh --config esp32/handheld_os.json

# 2. Open the E-Ink Screen Emulator on the QEMU UART output (Prev/Next frame buttons)
python3 esp32/tools/epd_viewer.py \
  --log ~/.a2179_monitor/esp32/runs/esp32-handheld-os-qemu-2026-12-26/uart.log \
  --gui
```

### Option C: Interactive Wokwi Virtual Board (Rotary Encoder, Buttons, Power-Rail LEDs)

1. Run Option B once (or `idf.py -C esp32 build`) so `esp32/build/handheld_os.bin` and `esp32/build/handheld_os.elf` exist.
2. **VS Code:** Install the *Wokwi Simulator* extension, open the `esp32/` folder, press `F1` -> `Wokwi: Start Simulator`. You can spin the KY-040 rotary encoder, press `BACK` / `ACTION`, watch the `3V3_SENS` and `3V3_AUX` power-rail LEDs toggle during power-saving transitions, and view `A2179TRACE` in the serial monitor.
3. **CLI (`wokwi-cli`):**
   ```bash
   wokwi-cli esp32 --timeout 30000 --serial-log-file /tmp/wokwi_uart.log
   python3 esp32/tools/epd_viewer.py --log /tmp/wokwi_uart.log --gui
   ```

### Opening the Schematic in KiCad 8

Open `esp32/hardware/handheld.kicad_pro` in KiCad 8 to inspect `handheld.kicad_sch` and `handheld.kicad_pcb`.

## 5. Earlier manual setup, QEMU, Wokwi and tracing

The sections below are the earlier manual notes. The firmware project is now handheld_os, so a current build writes esp32/build/handheld_os.bin and esp32/build/handheld_os.elf. The older blink request esp32/blink_hello.json is still in the folder.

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

## Long-Lived QEMU Session, Control Channel & Live GUI Window

After boot and self-check (`blink done`), the Handheld OS enters an interactive UART0 control loop (`session_ready`) and stays up until closed. Short CI checks (`esp32/periph_check.json`) stay one-shot as before, stopping QEMU as soon as `blink done` appears.

All **17 peripherals** are wired through `bus.h` and controllable/observable over the same line-oriented protocol:
- Original 13: `epd`, `pwr_mon`, `pressure`, `accel`, `mag`, `nfc`, `ext_flash`, `psram`, `gps`, `buttons`, `encoder`, `wifi`, `ble`
- Added 4 (all on existing I2C0 SDA 21 / SCL 22, zero extra GPIOs, GPIO 12 MTDI strapping pin untouched):
  - `gyro`: ST LSM6DSO 3-axis gyroscope (`0x6A`, `3V3_SENS`)
  - `rtc`: DS3231 precision RTC with CR1220 VBAT backup battery (`0x68`, `3V3_SYS`)
  - `humidity`: Sensirion SHT40 humidity & temperature sensor with CRC-8 (`0x44`, `3V3_SENS`)
  - `haptic`: TI DRV2605L I2C haptic vibration driver (`0x5A`, `3V3_AUX`)

### 1. Build firmware + run one-shot CI check + long-lived scripted scenario check

```bash
bash esp32/run_ci_esp32.sh --config esp32/session_check.json
```

### 2. Run scripted scenario check directly on a built flash image

```bash
python3 esp32/tools/scenario_check.py \
  --flash-image ~/.a2179_monitor/esp32/runs/esp32-handheld-session-and-periphs-2026-12-27/flash_image.bin \
  --out-dir ~/.a2179_monitor/esp32/runs/local-scenario
```

Pass `--scenario my_long_scenario.json` to run custom multi-step scenarios on the same long-lived session.

### 3. Run the live interactive desktop GUI window locally

```bash
python3 esp32/tools/handheld_gui.py \
  --flash-image ~/.a2179_monitor/esp32/runs/esp32-handheld-session-and-periphs-2026-12-27/flash_image.bin
```

Or start a standalone background QEMU session with a TCP control bridge and attach the GUI or scripts to it:

```bash
python3 esp32/tools/qemu_session.py \
  --flash-image ~/.a2179_monitor/esp32/runs/esp32-handheld-session-and-periphs-2026-12-27/flash_image.bin \
  --listen 127.0.0.1:9179

# In another terminal:
python3 esp32/tools/handheld_gui.py --connect 127.0.0.1:9179
```

Control channel commands (shared by scripts and GUI): `ping`, `btn back|action|enc_sw`, `enc <delta>`, `pressure <pa> [temp_cc]`, `accel <x> <y> <z>`, `mag <x> <y> <z>`, `gyro <x> <y> <z>`, `rtc <YYYY-MM-DD> <HH:MM:SS> [vbat_ok]`, `humidity <rh_cc> [temp_cc]`, `vibrate [effect_id]`, `battery <mv> [ma] [charging]`, `gps fix <lat> <lon> <alt_m> <sats>` / `gps nofix` / `gps $GPGGA...`, `nfc <hex_uid>` / `nfc none`, `periph <name> <on|off>`, `power <active|low|sleep>`, `state`, `render`, `quit`.
