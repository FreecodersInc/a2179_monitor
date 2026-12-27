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
