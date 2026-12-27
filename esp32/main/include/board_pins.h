#pragma once

/* Classic ESP32 (ESP32-WROVER-E) conflict-free pinout.
 * Keep in sync with esp32/hardware/pinout.json.
 * Reserved: GPIO 6-11 (internal flash), GPIO 16-17 (8MB WROVER PSRAM), GPIO 12 (MTDI avoided).
 */

#define PIN_UART0_TX        1
#define PIN_LED_STATUS      2
#define PIN_UART0_RX        3

#define PIN_EPD_DC          4
#define PIN_EPD_CS          5
#define PIN_EPD_RST         27
#define PIN_EPD_BUSY        35 /* input-only */

#define PIN_SPI_SCK         18
#define PIN_SPI_MISO        19
#define PIN_SPI_MOSI        23
#define PIN_EXT_FLASH_CS    15

#define PIN_I2C_SDA         21
#define PIN_I2C_SCL         22

#define PIN_GPS_TX          25
#define PIN_GPS_RX          34 /* input-only */

#define PIN_PWR_EN_SENS_NFC 26 /* gates 3V3_SENS (BMP280, LSM303AGR, PN532) */
#define PIN_PWR_EN_GPS_EPD  14 /* gates 3V3_AUX  (NEO-M8N GPS, EPD) */

#define PIN_ENC_A           36 /* input-only, ext 10k pull-up */
#define PIN_ENC_B           39 /* input-only, ext 10k pull-up */
#define PIN_ENC_SW          32 /* RTC wakeup */
#define PIN_BTN_BACK        33 /* RTC wakeup */
#define PIN_BTN_ACTION      13 /* RTC */

/* I2C0 7-bit addresses */
#define I2C_ADDR_LSM303_ACC 0x19
#define I2C_ADDR_LSM303_MAG 0x1E
#define I2C_ADDR_PN532_NFC  0x24
#define I2C_ADDR_INA219     0x40
#define I2C_ADDR_SHT40_HUM  0x44
#define I2C_ADDR_DRV2605L   0x5A
#define I2C_ADDR_DS3231_RTC 0x68
#define I2C_ADDR_LSM6DSO_GYRO 0x6A
#define I2C_ADDR_BMP280     0x76
