# Bill of Materials — Classic ESP32 Handheld (Rev 1)

> **Note on "nft" -> NFC:** In the hardware request, "nft" appeared immediately next to pressure, accelerometer, and magnetometer sensors. We interpreted this as **NFC** (13.56 MHz transceiver, `PN532` on I2C `0x24`).

| Ref | Part | Role | Bus / Pins | Rail |
| --- | --- | --- | --- | --- |
| U1 | ESP32-WROVER-E (4MB Flash + 8MB PSRAM) | Classic ESP32 MCU + Wi-Fi/BLE + integrated 8MB QSPI PSRAM | SPI, I2C, UART, GPIO | `3V3_SYS` |
| U2 | Waveshare 2.9" Monochrome E-Ink (296x128, SSD1680) | E-ink display | VSPI (SCK 18, MOSI 23, CS 5, DC 4, RST 27, BUSY 35) | `3V3_AUX` |
| U3 | Winbond W25Q128JV (16MB) | External SPI Flash for downloaded apps & assets | VSPI (SCK 18, MOSI 23, MISO 19, CS 15) | `3V3_SYS` |
| U4 | TI INA219AIDR + 0.1 ohm 1% 1W shunt (R_SHUNT) | Battery voltage & current tracking | I2C0 `0x40` (SDA 21, SCL 22) | `3V3_SYS` / `VBAT` |
| U5 | Bosch BMP280 | Barometric pressure & temperature sensor | I2C0 `0x76` | `3V3_SENS` |
| U6 | ST LSM303AGR | 3-axis accelerometer (`0x19`) + 3-axis magnetometer (`0x1E`) | I2C0 `0x19`, `0x1E` | `3V3_SENS` |
| U7 | NXP PN532 | NFC 13.56 MHz reader/writer ("nft" -> NFC) | I2C0 `0x24` | `3V3_SENS` |
| U10 | ST LSM6DSO | 3-axis gyroscope | I2C0 `0x6A` | `3V3_SENS` |
| U11 | Analog Devices DS3231SN + CR1220 holder (BT2) | Precision RTC with backup coin cell | I2C0 `0x68` | `3V3_SYS` / `VBAT_RTC` |
| U12 | Sensirion SHT40-AD1B | Humidity & temperature sensor (CRC-8) | I2C0 `0x44` | `3V3_SENS` |
| U13 | TI DRV2605L + LRA/ERM vibration motor (M1) | I2C haptic vibration feedback (avoids GPIO 12 strapping pin) | I2C0 `0x5A` | `3V3_AUX` |
| U8 | u-blox NEO-M8N | GPS/GNSS receiver | UART2 (TX 25, RX 34) | `3V3_AUX` |
| U9 | Microchip MCP73831 + TI TPS63020 | 1S LiPo charger (500 mA) + high-efficiency 3.3V buck-boost | USB-C 5V -> VBAT -> 3V3_SYS | `VBAT` |
| Q1, Q2 | AO3401A P-MOSFET + 2N7002 N-MOSFET driver (x2) | High-side power-gating switches for `3V3_SENS` (GPIO 26) and `3V3_AUX` (GPIO 14) | GPIO 26, GPIO 14 | `3V3_SYS` |
| SW1 | Alps EC11 infinite-rotation rotary encoder + push switch | Infinite quadrature rotation (A/B) + select push | GPIO 36 (A), 39 (B), 32 (SW) | `3V3_SYS` |
| SW2, SW3 | Tactile pushbuttons (Back, Action) | Control buttons (RTC wakeup capable) | GPIO 33 (Back), GPIO 13 (Action) | `3V3_SYS` |
| D1 | Status LED + 220 ohm resistor | Boot/activity blink indicator | GPIO 2 | `3V3_SYS` |
| BT1 | 1S LiPo 3.7V 2000 mAh (JST-PH 2-pin) | Main battery | `VBAT` | `VBAT` |
| J1 | USB-C 2.0 receptacle + CP2102N USB-UART bridge | Charging + flashing + UART0 console | GPIO 1 (TX0), GPIO 3 (RX0) | `VBUS_5V` |
| R1–R10, C1–C4 | 4.7k I2C pull-ups, 10k input/CS pull-ups, 100nF debounce/decoupling | Signal integrity & hardware debounce | — | `3V3_SYS` |
