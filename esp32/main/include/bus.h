#pragma once

/* Peripheral bus layer for the Handheld OS.
 *
 * Every OS peripheral driver talks to its device only through these calls
 * (I2C, SPI, UART, GPIO, PSRAM window, virtual radio link). The backend is
 * chosen at bus_init():
 *   BUS_BACKEND_EMU  virtual responder devices (INA219, BMP280, LSM303AGR,
 *                    PN532, SSD1680 e-ink, W25Q128JV, NEO-M8N, buttons,
 *                    encoder, Wi-Fi AP, BLE peer). Used on the host and in
 *                    QEMU, which has no models for these external chips.
 *   BUS_BACKEND_HW   real ESP-IDF drivers (i2c_master, spi_master, uart,
 *                    gpio). Used on the physical board.
 * Both backends count every transaction, so the verification suite can prove
 * that the OS really exchanged bytes with each device.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
    BUS_OK = 0,
    BUS_NACK,      /* no device acknowledged the address / chip select */
    BUS_TIMEOUT,   /* device did not answer in time */
    BUS_ERR,       /* bad argument, bus not initialised, device powered off */
} bus_status_t;

typedef enum {
    BUS_BACKEND_EMU = 0,
    BUS_BACKEND_HW,
} bus_backend_t;

typedef enum {
    BUS_DEV_EPD = 0,
    BUS_DEV_PWR_MON,
    BUS_DEV_PRESSURE,
    BUS_DEV_ACCEL,
    BUS_DEV_MAG,
    BUS_DEV_NFC,
    BUS_DEV_EXT_FLASH,
    BUS_DEV_PSRAM,
    BUS_DEV_GPS,
    BUS_DEV_BUTTONS,
    BUS_DEV_ENCODER,
    BUS_DEV_WIFI,
    BUS_DEV_BLE,
    BUS_DEV_GYRO,
    BUS_DEV_RTC,
    BUS_DEV_HUMIDITY,
    BUS_DEV_HAPTIC,
    BUS_DEV_COUNT
} bus_dev_t;

const char *bus_status_name(bus_status_t st);

/* backend < 0: auto (EMU unless A2179_HW_BUS is compiled in). */
void bus_init(int backend);
bus_backend_t bus_backend(void);
const char *bus_backend_name(void);

/* Transactions issued by the OS on behalf of one device since bus_init/reset. */
uint32_t bus_txn_count(bus_dev_t dev);
uint32_t bus_bytes_count(bus_dev_t dev);
void bus_counters_reset(void);

/* I2C master. write_read = write then repeated START then read. */
bus_status_t bus_i2c_write(uint8_t addr7, const uint8_t *data, size_t len);
bus_status_t bus_i2c_read(uint8_t addr7, uint8_t *data, size_t len);
bus_status_t bus_i2c_write_read(uint8_t addr7, const uint8_t *wr, size_t wr_len,
                                uint8_t *rd, size_t rd_len);

/* SPI master, one chip-select assertion per call. dc is the EPD D/C line level
 * (-1 when the device has no D/C line). rx may be NULL. */
bus_status_t bus_spi_transfer(int cs_pin, int dc, const uint8_t *tx, uint8_t *rx, size_t len);

/* GPIO */
bus_status_t bus_gpio_config_output(int pin);
bus_status_t bus_gpio_config_input(int pin, bool pullup);
void bus_gpio_write(int pin, int level);
int bus_gpio_read(int pin);

/* UART (GPS on UART2). Returns bytes read (0 when nothing arrived). */
bus_status_t bus_uart_init(int uart_num, int tx_pin, int rx_pin, int baud);
size_t bus_uart_read(int uart_num, uint8_t *buf, size_t max);
bus_status_t bus_uart_write(int uart_num, const uint8_t *buf, size_t len);

/* PSRAM window (memory mapped SPI RAM). */
bool bus_psram_available(void);
size_t bus_psram_size(void);
void *bus_psram_alloc(size_t bytes);
void bus_psram_free(void *p);
/* SPI PSRAM protocol (ESP-PSRAM64: 0x9F read ID, 0x02 write, 0x03 read, 24-bit
 * address). On the HW backend, when real PSRAM is mapped, the transfer is a
 * memory-mapped access to that PSRAM; otherwise it goes to the virtual PSRAM
 * device model. rx may be NULL. */
bus_status_t bus_psram_spi(const uint8_t *tx, uint8_t *rx, size_t len);
bool bus_psram_via_spi_model(void);

/* Virtual radio link used in emulation: the OS sends a link-layer frame and
 * receives the peer response. kind 0 = Wi-Fi, 1 = BLE. On HW this returns
 * BUS_ERR (real radio traffic needs the RF stack and an actual peer). */
bus_status_t bus_radio_xfer(int kind, const uint8_t *tx, size_t tx_len,
                            uint8_t *rx, size_t rx_max, size_t *rx_len);

/* ---- Emulation controls (no-ops on the HW backend) ---- */
void bus_emu_set_i2c_fault(uint8_t addr7, bus_status_t fault); /* BUS_OK clears */
void bus_emu_set_device_powered(bus_dev_t dev, bool powered);
void bus_emu_set_pin(int pin, int level);          /* drive an input pin */
void bus_emu_gps_feed(const char *bytes);          /* queue bytes on GPS RX */
void bus_emu_gps_clear(void);
const uint8_t *bus_emu_epd_ram(size_t *len);       /* controller RAM as received */
uint32_t bus_emu_epd_refreshes(void);
bool bus_emu_flash_wel(void);
void bus_emu_set_ina219(uint16_t bus_mv, int16_t current_ma);
void bus_emu_set_bmp280(int32_t pressure_pa, int32_t temp_centi_c);
void bus_emu_set_accel(int16_t x_mg, int16_t y_mg, int16_t z_mg);
void bus_emu_set_mag(int16_t x_mgauss, int16_t y_mgauss, int16_t z_mgauss);
void bus_emu_set_nfc(bool present, const uint8_t *uid, uint8_t uid_len);
void bus_emu_set_gyro(int16_t gx_dps, int16_t gy_dps, int16_t gz_dps);
void bus_emu_set_rtc(uint16_t year, uint8_t month, uint8_t day, uint8_t hour, uint8_t min, uint8_t sec, bool vbat_ok);
void bus_emu_set_sht40(int32_t temp_centi_c, uint16_t rh_centi_pct);
uint32_t bus_emu_haptic_triggers(void);
uint8_t bus_emu_haptic_last_effect(void);
