# Hardware — Classic ESP32 Handheld (Rev 1)

KiCad 8 project files for the handheld board live here alongside the original v0 blink foundation (`blink_hello.kicad_*`):

- `handheld.kicad_pro` — KiCad 8 project settings
- `handheld.kicad_sch` — Full schematic with MCU, power/charging, power-gating FETs, e-ink display, external SPI flash, sensors, NFC, GPS, buttons, and infinite-rotation rotary encoder
- `handheld.kicad_pcb` — 4-layer 95×58 mm board outline
- `pinout.json` — Machine-readable pinout, power rail, and I2C address map (validated by `esp32/tests/test_hardware.py`)
- `BOM.md` — Full Bill of Materials

> **Note on "nft" -> NFC:** The request listed `nft` right next to pressure, accelerometer, and magnetometer sensors. We interpreted this as **NFC** (13.56 MHz transceiver, `PN532` on I2C `0x24`).

## Power Architecture

```
USB-C 5V -> MCP73831 Charger -> LiPo 3.7V (BT1)
                                   |
                            [0.1 ohm shunt] <-- INA219 (I2C 0x40, V/I tracking)
                                   |
                             TPS63020 3.3V Buck-Boost -> 3V3_SYS (always on: MCU, W25Q128, INA219, DS3231 RTC + CR1220 VBAT)
                                   |--- Q1 AO3401A (GPIO 26) -> 3V3_SENS (BMP280, LSM303AGR, LSM6DSO, SHT40, PN532)
                                   |--- Q2 AO3401A (GPIO 14) -> 3V3_AUX  (NEO-M8N GPS, 2.9" E-Ink, DRV2605L haptic)
```

## Conflict-Free Classic ESP32 Pinout (`ESP32-WROVER-E`)

- **Reserved (untouched):** `GPIO 6–11` (internal flash), `GPIO 16–17` (integrated 8 MB QSPI PSRAM), `GPIO 12` (avoided for MTDI boot-voltage safety).
- **Input-only (`34, 35, 36, 39`):** Used strictly as inputs (`GPS_RX`, `EPD_BUSY`, `ENC_A`, `ENC_B`).

| GPIO | Net | Dir | Subsystem | Notes |
| --- | --- | --- | --- | --- |
| 1 | `UART0_TX` | out | Console | USB-UART & `A2179TRACE` |
| 2 | `LED_STATUS` | out | Status LED | 220 ohm to GND |
| 3 | `UART0_RX` | in | Console | USB-UART RX |
| 4 | `EPD_DC` | out | E-Ink | Data/Command |
| 5 | `EPD_CS` | out | E-Ink | SPI CS (10k pull-up) |
| 13 | `BTN_ACTION` | in | Buttons | Action/Confirm (active-low, RTC) |
| 14 | `PWR_EN_GPS_EPD` | out | Power Gate | Enables `3V3_AUX` rail |
| 15 | `EXT_FLASH_CS` | out | Ext Flash | W25Q128JV CS (10k pull-up) |
| 18 | `SPI_SCK` | out | VSPI | Shared EPD + W25Q128JV |
| 19 | `SPI_MISO` | in | VSPI | W25Q128JV MISO |
| 21 | `I2C_SDA` | io | I2C0 | 4.7k pull-up |
| 22 | `I2C_SCL` | io | I2C0 | 4.7k pull-up |
| 23 | `SPI_MOSI` | out | VSPI | Shared EPD + W25Q128JV |
| 25 | `GPS_TX` | out | GPS | UART2 TX -> NEO-M8N RX |
| 26 | `PWR_EN_SENS_NFC` | out | Power Gate | Enables `3V3_SENS` rail |
| 27 | `EPD_RST` | out | E-Ink | Reset (active-low) |
| 32 | `ENC_SW` | in | Encoder | Push switch (active-low, RTC wakeup) |
| 33 | `BTN_BACK` | in | Buttons | Back/Menu (active-low, RTC wakeup) |
| 34 | `GPS_RX` | in | GPS | UART2 RX <- NEO-M8N TX (input-only) |
| 35 | `EPD_BUSY` | in | E-Ink | BUSY (input-only) |
| 36 | `ENC_A` | in | Encoder | Quadrature A (input-only, ext 10k pull-up) |
| 39 | `ENC_B` | in | Encoder | Quadrature B (input-only, ext 10k pull-up) |

## I2C0 Address Map

| Address | Device | Subsystem | Rail |
| --- | --- | --- | --- |
| `0x19` | LSM303AGR (Accel) | 3-axis accelerometer | `3V3_SENS` |
| `0x1E` | LSM303AGR (Mag) | 3-axis magnetometer | `3V3_SENS` |
| `0x24` | PN532 | NFC 13.56 MHz | `3V3_SENS` |
| `0x40` | INA219 | Battery V/I monitor | `3V3_SYS` |
| `0x44` | SHT40 | Humidity & temp (CRC-8) | `3V3_SENS` |
| `0x5A` | DRV2605L | Vibration / haptic driver (LRA/ERM; keeps GPIO 12 unused) | `3V3_AUX` |
| `0x68` | DS3231 | RTC + CR1220 backup battery | `3V3_SYS` |
| `0x6A` | LSM6DSO | 3-axis gyroscope | `3V3_SENS` |
| `0x76` | BMP280 | Pressure & temp | `3V3_SENS` |

## Rev 1.1 Deliverables (PCB, Manufacturing, Enclosure, Render)

- **Schematic (`handheld.kicad_sch`)**: Complete 87-component KiCad 8/9 schematic (ERC: **0 errors**) with ESP32-WROVER-E, 2.9" EPD, W25Q128JV, INA219 + 0.1 Ω shunt, BMP280, LSM303AGR, PN532, NEO-M8N, LSM6DSO (`0x6A`), DS3231 (`0x68`) + CR1220, SHT40 (`0x44`), DRV2605L (`0x5A`) + motor, USB-C with 5.1 kΩ CC1/CC2 pull-downs, CP2102N with dual-NPN auto-reset on EN/GPIO0, MCP73831 (500 mA PROG), TPS63020 buck-boost (1.5 µH + bulk caps), AO3401A/2N7002 `3V3_SENS` & `3V3_AUX` power gates with gate pull-ups, 100 nF decoupling per IC, I2C 4.7 kΩ pull-ups on `3V3_SENS`, EN RC circuit, CS/button/encoder pull-ups, and status LED resistor.
- **4-Layer PCB (`handheld.kicad_pcb`)**: 95 × 58 mm, 4-layer stackup (`F.Cu`, `In1.Cu` GND plane, `In2.Cu` `3V3_SYS` plane, `B.Cu`), ESP32-WROVER-E antenna at left edge with 4-layer copper keepout zone, USB-C at bottom edge, 960 routed segments, 224 vias (KiCad 9 DRC: **0 errors, 0 unconnected pads**).
- **Manufacturing Package (`fab/`)**:
  - `fab/gerbers/` — 11-layer Gerber X2 set (`F_Cu`, `In1_Cu`, `In2_Cu`, `B_Cu`, masks, paste, silkscreen, `Edge_Cuts`, `.gbrjob`) + Excellon drill (`handheld.drl` + map)
  - `fab/BOM.csv` — Grouped Bill of Materials (44 unique lines, 87 total parts with MPN & LCSC)
  - `fab/CPL.csv` — Component placement / pick-and-place CSV (top & bottom)
- **3D-Printable Enclosure (`enclosure/`)**:
  - `enclosure/enclosure.scad` — Parametric OpenSCAD source matching exact 95 × 58 mm PCB & mounting holes
  - `enclosure/top_shell.stl` — Front shell (101 × 64 × 7.5 mm, watertight) with 2.9" display window, 2 button holes, EC11 encoder cutout, LED pinhole, and M2.5 bosses
  - `enclosure/bottom_shell.stl` — Rear shell (101 × 64 × 14.9 mm, watertight) with 4× M2.5 standoffs, 54 × 38 mm LiPo battery pocket, and USB-C cutout
  - `enclosure/encoder_knob.stl` — Knurled 6 mm D-shaft rotary encoder knob (watertight)
- **Prototype Render (`render/handheld_prototype.png`)**: Assembled 3D handheld, exploded assembly, and actual 4-layer routed PCB showcase.
- **Reproducible Generators (`scripts/`)**: `gen_schematic.py`, `gen_pcb.py`, `gen_render.py`.
