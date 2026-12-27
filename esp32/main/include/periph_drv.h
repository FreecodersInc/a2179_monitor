#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "bus.h"

/* OS peripheral drivers. Each one speaks the real device protocol over bus.h. */

typedef struct {
    bool pass;
    uint32_t txns;        /* bus transactions issued during the check */
    char detail[160];     /* key=value metrics, JSON-safe */
} periph_check_result_t;

/* INA219 power monitor */
bus_status_t ina219_init(void);
bus_status_t ina219_read(uint16_t *bus_mv, int16_t *current_ma, int16_t *shunt_uv_x10);

/* BMP280 pressure */
bus_status_t bmp280_init(uint8_t *chip_id);
bus_status_t bmp280_read(int32_t *pressure_pa, int32_t *temp_centi_c);

/* LSM303AGR accelerometer and magnetometer */
bus_status_t lsm303_accel_init(uint8_t *who);
bus_status_t lsm303_accel_read(int16_t *x_mg, int16_t *y_mg, int16_t *z_mg);
bus_status_t lsm303_mag_init(uint8_t *who);
bus_status_t lsm303_mag_read(int16_t *x_mgauss, int16_t *y_mgauss, int16_t *z_mgauss);

/* PN532 NFC */
bus_status_t pn532_get_firmware(uint8_t *ic, uint8_t *ver);
bus_status_t pn532_sam_config(void);
bus_status_t pn532_list_passive_target(uint8_t *uid, uint8_t *uid_len);

/* SSD1680-class e-paper controller */
bus_status_t epd_hw_init(void);
bus_status_t epd_hw_display(const uint8_t *fb, size_t len, uint32_t *busy_polls);

/* W25Q128JV SPI NOR */
bus_status_t w25q_read_jedec(uint8_t id[3]);
bus_status_t w25q_read_status(uint8_t *sr);
bus_status_t w25q_erase_sector(uint32_t addr);
bus_status_t w25q_program(uint32_t addr, const uint8_t *data, size_t len);
bus_status_t w25q_read(uint32_t addr, uint8_t *out, size_t len);

/* NEO-M8N GPS over UART */
void gps_uart_start(void);
/* Reads pending UART bytes, splits NMEA lines, returns true when a valid GGA was decoded.
 * bad_checksums counts rejected sentences. */
bool gps_uart_poll(void *gps_out, uint32_t *lines, uint32_t *bad_checksums);

/* Buttons and encoder through GPIO reads */
void inputs_gpio_init(void);
int inputs_read_button(int idx);          /* 1 = pressed (active low pin) */
uint8_t inputs_read_encoder_ab(void);

/* PSRAM */
bool psram_bus_pattern_test(size_t bytes, bool *hw, size_t *psram_size, uint32_t *errors);

/* Wi-Fi / BLE link exchange over the virtual radio link */
bus_status_t wifi_link_exchange(const uint8_t *payload, size_t len, uint32_t *frames);
bus_status_t ble_link_exchange(const uint8_t *payload, size_t len, uint32_t *frames);

/* LSM6DSO 3-axis gyroscope (I2C 0x6A) */
bus_status_t lsm6dso_gyro_init(uint8_t *who);
bus_status_t lsm6dso_gyro_read(int16_t *gx_dps, int16_t *gy_dps, int16_t *gz_dps);

/* DS3231 RTC with VBAT backup battery (I2C 0x68) */
bus_status_t ds3231_init(bool *vbat_ok);
bus_status_t ds3231_read_time(uint16_t *year, uint8_t *month, uint8_t *day,
                              uint8_t *hour, uint8_t *min, uint8_t *sec, bool *vbat_ok);
bus_status_t ds3231_set_time(uint16_t year, uint8_t month, uint8_t day,
                             uint8_t hour, uint8_t min, uint8_t sec);

/* SHT40 humidity & temperature sensor (I2C 0x44, CRC-8 verified) */
bus_status_t sht40_read_serial(uint32_t *serial);
bus_status_t sht40_read(int32_t *temp_centi_c, uint16_t *rh_centi_pct);

/* DRV2605L haptic / vibration driver (I2C 0x5A) */
bus_status_t drv2605_init(uint8_t *status);
bus_status_t drv2605_play_effect(uint8_t effect_id);

/* Full verification suite: checks all 17 peripherals and emits A2179TRACE
 * periph_check events plus one periph_check_summary. Returns number of failures. */
int periph_check_run(void);
