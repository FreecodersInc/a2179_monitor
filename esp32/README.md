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

## 3. Quick Local Launch & Live E-Ink Screen Emulator (macOS / Linux)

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
