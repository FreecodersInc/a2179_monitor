#include "bus.h"
#include "board_pins.h"

#include <stdlib.h>
#include <string.h>

#if defined(ESP_PLATFORM) && CONFIG_SPIRAM
#include "esp_heap_caps.h"
#include "sdkconfig.h"
#if CONFIG_SPIRAM
#include "esp_psram.h"
#endif
#ifdef A2179_HW_BUS
#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "driver/spi_master.h"
#include "driver/uart.h"
#endif
#endif

/* ------------------------------------------------------------------ */
/* Common state                                                        */
/* ------------------------------------------------------------------ */

static bus_backend_t s_backend = BUS_BACKEND_EMU;
static bool s_inited = false;
static uint32_t s_txn[BUS_DEV_COUNT];
static uint32_t s_bytes[BUS_DEV_COUNT];

const char *bus_status_name(bus_status_t st)
{
    switch (st) {
        case BUS_OK:      return "ok";
        case BUS_NACK:    return "nack";
        case BUS_TIMEOUT: return "timeout";
        default:          return "err";
    }
}

static void count(bus_dev_t d, size_t n)
{
    if (d >= 0 && d < BUS_DEV_COUNT) {
        s_txn[d]++;
        s_bytes[d] += (uint32_t)n;
    }
}

uint32_t bus_txn_count(bus_dev_t dev)
{
    return (dev >= 0 && dev < BUS_DEV_COUNT) ? s_txn[dev] : 0;
}

uint32_t bus_bytes_count(bus_dev_t dev)
{
    return (dev >= 0 && dev < BUS_DEV_COUNT) ? s_bytes[dev] : 0;
}

void bus_counters_reset(void)
{
    memset(s_txn, 0, sizeof(s_txn));
    memset(s_bytes, 0, sizeof(s_bytes));
}

bus_backend_t bus_backend(void) { return s_backend; }

const char *bus_backend_name(void)
{
    return s_backend == BUS_BACKEND_HW ? "hw" : "emu";
}

/* ------------------------------------------------------------------ */
/* Emulated devices                                                    */
/* ------------------------------------------------------------------ */

#define EMU_FLASH_SECTORS EXT_FLASH_EMU_SECTORS
/* 80 x 4KB = 320KB window (lazily allocated per sector): 0..15 apps, 16..47 native programs, 48..79 ext_fs. */
#define EXT_FLASH_EMU_SECTORS 80
#define EMU_FLASH_SIZE (4096u * EMU_FLASH_SECTORS)
#define EPD_RAM_SIZE 4736u

typedef struct {
    uint8_t regs[8][2];
    uint8_t ptr;
} ina219_t;

typedef struct {
    uint8_t regs[256];
    uint8_t ptr;
    bool ptr_valid;
} bmp280_t;

typedef struct {
    uint8_t regs[256];
    uint8_t ptr;
} lsm_t;

typedef struct {
    uint8_t resp[64];
    size_t resp_len;
    bool ack_pending;
    bool resp_pending;
    bool tag_present;
    uint8_t uid[7];
    uint8_t uid_len;
} pn532_t;

typedef struct {
    uint8_t ram[EPD_RAM_SIZE];
    size_t ram_pos;
    uint8_t cmd;
    bool in_reset;
    int busy_polls;
    uint32_t refreshes;
    bool sleep;
} epd_t;

typedef struct {
    uint8_t *mem;
    bool wel;
    uint8_t cmd;
} w25q_t;

static ina219_t s_ina;
static bmp280_t s_bmp;
static lsm_t s_acc;
static lsm_t s_mag;
typedef struct {
    uint8_t regs[128];
    uint8_t ptr;
} lsm6_t;

typedef struct {
    uint8_t regs[32];
    uint8_t ptr;
} ds3231_t;

typedef struct {
    int32_t temp_centi_c;
    uint16_t rh_centi_pct;
    uint8_t resp[6];
    size_t resp_len;
} sht40_t;

typedef struct {
    uint8_t regs[32];
    uint8_t ptr;
    uint32_t triggers;
    uint8_t last_effect;
} drv2605_t;

static pn532_t s_nfc;
static lsm6_t s_gyro;
static ds3231_t s_rtc;
static sht40_t s_sht;
static drv2605_t s_hap;
static epd_t s_epd;
static w25q_t s_flash;
/* Sector backed: one 128KB heap block does not fit the largest free DRAM chunk
 * on ESP32 without PSRAM, so each 4KB sector is allocated on its own. */
static uint8_t *s_flash_sectors[EMU_FLASH_SECTORS];
static int s_pins[40];
static uint8_t s_gps_rx[1024];
static size_t s_gps_head, s_gps_len;
static bus_status_t s_i2c_fault[128];
static bool s_powered[BUS_DEV_COUNT];
static int s_radio_wifi_state;
static int s_radio_ble_state;

static void put_le16(uint8_t *p, int16_t v)
{
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)((v >> 8) & 0xFF);
}

static uint8_t sht40_crc8(const uint8_t *d, size_t n)
{
    uint8_t crc = 0xFF;
    for (size_t i = 0; i < n; ++i) {
        crc ^= d[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x80) ? (uint8_t)((crc << 1) ^ 0x31) : (uint8_t)(crc << 1);
        }
    }
    return crc;
}

static uint8_t to_bcd(uint8_t v) { return (uint8_t)(((v / 10u) << 4) | (v % 10u)); }


static uint8_t *emu_flash_byte(uint32_t addr, bool alloc)
{
    if (addr >= EMU_FLASH_SIZE) return NULL;
    uint32_t sec = addr / 4096u;
    if (!s_flash_sectors[sec]) {
        if (!alloc) return NULL;
        s_flash_sectors[sec] = (uint8_t *)malloc(4096u);
        if (!s_flash_sectors[sec]) return NULL;
        memset(s_flash_sectors[sec], 0xFF, 4096u);
    }
    return &s_flash_sectors[sec][addr % 4096u];
}

static void emu_reset_devices(void)
{
    memset(&s_ina, 0, sizeof(s_ina));
    /* INA219: config 0x399F, calibration 0, bus 3980 mV (LSB 4 mV, bits 15..3),
     * shunt 12.00 mV (LSB 10 uV) = 120 mA over 0.1 ohm, CNVR set. */
    s_ina.regs[0][0] = 0x39; s_ina.regs[0][1] = 0x9F;
    {
        uint16_t bus = (uint16_t)(((3980 / 4) << 3) | 0x0002);
        s_ina.regs[2][0] = (uint8_t)(bus >> 8); s_ina.regs[2][1] = (uint8_t)(bus & 0xFF);
        uint16_t shunt = 1200;
        s_ina.regs[1][0] = (uint8_t)(shunt >> 8); s_ina.regs[1][1] = (uint8_t)(shunt & 0xFF);
        uint16_t cur = 1200; /* with cal 4096, current LSB = 0.1 mA -> 120.0 mA */
        s_ina.regs[4][0] = (uint8_t)(cur >> 8); s_ina.regs[4][1] = (uint8_t)(cur & 0xFF);
    }

    memset(&s_bmp, 0, sizeof(s_bmp));
    s_bmp.regs[0xD0] = 0x58; /* BMP280 chip id */
    s_bmp.regs[0xF3] = 0x00;
    /* Bosch datasheet example calibration and raw values: T 25.08 C, P 100653 Pa */
    {
        static const uint8_t calib[24] = {
            0x70, 0x6B, 0x43, 0x67, 0x18, 0xFC, /* T1..T3 */
            0x7D, 0x8E, 0x43, 0xD6, 0xD0, 0x0B, /* P1..P3 */
            0x27, 0x0B, 0x8C, 0x00, 0xF9, 0xFF, /* P4..P6 */
            0x8C, 0x3C, 0xF8, 0xC6, 0x70, 0x17  /* P7..P9 */
        };
        memcpy(&s_bmp.regs[0x88], calib, sizeof(calib));
        /* adc_P = 415148 = 0x655AC, adc_T = 519888 = 0x7EED0 */
        s_bmp.regs[0xF7] = 0x65; s_bmp.regs[0xF8] = 0x5A; s_bmp.regs[0xF9] = 0xC0;
        s_bmp.regs[0xFA] = 0x7E; s_bmp.regs[0xFB] = 0xED; s_bmp.regs[0xFC] = 0x00;
    }

    memset(&s_acc, 0, sizeof(s_acc));
    s_acc.regs[0x0F] = 0x33; /* LSM303AGR WHO_AM_I_A */
    /* normal mode, 10 bit left justified, 4 mg/LSB: 12, -8, 1000 mg */
    put_le16(&s_acc.regs[0x28], (int16_t)(3 << 6));
    put_le16(&s_acc.regs[0x2A], (int16_t)(-2 * 64));
    put_le16(&s_acc.regs[0x2C], (int16_t)(250 << 6));
    s_acc.regs[0x27] = 0x0F; /* STATUS: ZYXDA + XYZDA */

    memset(&s_mag, 0, sizeof(s_mag));
    s_mag.regs[0x4F] = 0x40; /* LSM303AGR WHO_AM_I_M */
    /* 1.5 mgauss/LSB: 210, 120, -420 mgauss */
    put_le16(&s_mag.regs[0x68], 140);
    put_le16(&s_mag.regs[0x6A], 80);
    put_le16(&s_mag.regs[0x6C], -280);
    s_mag.regs[0x67] = 0x0F;

    memset(&s_nfc, 0, sizeof(s_nfc));
    s_nfc.tag_present = true;
    s_nfc.uid[0] = 0x04; s_nfc.uid[1] = 0xA2; s_nfc.uid[2] = 0x17; s_nfc.uid[3] = 0x9F;
    s_nfc.uid_len = 4;

    memset(&s_gyro, 0, sizeof(s_gyro));
    s_gyro.regs[0x0F] = 0x6C; /* LSM6DSO WHO_AM_I */
    /* 70 mdps/LSB (+/-2000 dps): default (15, -10, 5) dps */
    put_le16(&s_gyro.regs[0x22], (int16_t)((15 * 1000) / 70));
    put_le16(&s_gyro.regs[0x24], (int16_t)((-10 * 1000) / 70));
    put_le16(&s_gyro.regs[0x26], (int16_t)((5 * 1000) / 70));

    memset(&s_rtc, 0, sizeof(s_rtc));
    /* DS3231 default: 2026-12-27 12:00:00, OSF=0 (CR1220 backup battery OK) */
    s_rtc.regs[0x00] = to_bcd(0);
    s_rtc.regs[0x01] = to_bcd(0);
    s_rtc.regs[0x02] = to_bcd(12);
    s_rtc.regs[0x03] = 7;
    s_rtc.regs[0x04] = to_bcd(27);
    s_rtc.regs[0x05] = to_bcd(12);
    s_rtc.regs[0x06] = to_bcd(26);
    s_rtc.regs[0x0E] = 0x1C;
    s_rtc.regs[0x0F] = 0x00;
    s_rtc.regs[0x11] = 23; s_rtc.regs[0x12] = 0x40; /* 23.25 C */

    memset(&s_sht, 0, sizeof(s_sht));
    s_sht.temp_centi_c = 2250;
    s_sht.rh_centi_pct = 4820;

    memset(&s_hap, 0, sizeof(s_hap));
    s_hap.regs[0x00] = 0xE0; /* DRV2605L DEVICE_ID=7 */
    s_hap.regs[0x01] = 0x40; /* standby until init */

    memset(&s_epd, 0, sizeof(s_epd));
    memset(s_epd.ram, 0xFF, sizeof(s_epd.ram));

    for (uint32_t i = 0; i < EMU_FLASH_SECTORS; ++i) {
        if (s_flash_sectors[i]) {
            free(s_flash_sectors[i]);
            s_flash_sectors[i] = NULL;
        }
    }
    s_flash.mem = NULL;
    s_flash.wel = false;

    for (int i = 0; i < 40; ++i) s_pins[i] = 0;
    /* buttons and encoder rest high through external pull-ups */
    s_pins[PIN_BTN_BACK] = 1;
    s_pins[PIN_BTN_ACTION] = 1;
    s_pins[PIN_ENC_SW] = 1;
    s_pins[PIN_ENC_A] = 1;
    s_pins[PIN_ENC_B] = 1;
    s_pins[PIN_EPD_BUSY] = 0;
    s_pins[PIN_PWR_EN_SENS_NFC] = 1;
    s_pins[PIN_PWR_EN_GPS_EPD] = 1;

    s_gps_head = s_gps_len = 0;
    memset(s_i2c_fault, 0, sizeof(s_i2c_fault));
    for (int i = 0; i < BUS_DEV_COUNT; ++i) s_powered[i] = true;
    s_radio_wifi_state = 0;
    s_radio_ble_state = 0;
}

/* ---- I2C register devices ---- */

static bus_dev_t i2c_dev_of(uint8_t addr)
{
    switch (addr) {
        case I2C_ADDR_INA219:     return BUS_DEV_PWR_MON;
        case I2C_ADDR_BMP280:     return BUS_DEV_PRESSURE;
        case I2C_ADDR_LSM303_ACC: return BUS_DEV_ACCEL;
        case I2C_ADDR_LSM303_MAG: return BUS_DEV_MAG;
        case I2C_ADDR_PN532_NFC:    return BUS_DEV_NFC;
        case I2C_ADDR_LSM6DSO_GYRO: return BUS_DEV_GYRO;
        case I2C_ADDR_DS3231_RTC:   return BUS_DEV_RTC;
        case I2C_ADDR_SHT40_HUM:    return BUS_DEV_HUMIDITY;
        case I2C_ADDR_DRV2605L:     return BUS_DEV_HAPTIC;
        default:                  return BUS_DEV_COUNT;
    }
}

static bool rail_ok(bus_dev_t d)
{
    if (!s_powered[d]) return false;
    if (d == BUS_DEV_PRESSURE || d == BUS_DEV_ACCEL || d == BUS_DEV_MAG || d == BUS_DEV_NFC || d == BUS_DEV_GYRO || d == BUS_DEV_HUMIDITY) {
        return s_pins[PIN_PWR_EN_SENS_NFC] != 0;
    }
    if (d == BUS_DEV_GPS || d == BUS_DEV_EPD || d == BUS_DEV_HAPTIC) {
        return s_pins[PIN_PWR_EN_GPS_EPD] != 0;
    }
    return true;
}

static void pn532_build_response(const uint8_t *data, size_t n)
{
    /* data starts with TFI 0xD5 */
    size_t len = n;
    size_t i = 0;
    uint8_t sum = 0;
    s_nfc.resp[i++] = 0x00;
    s_nfc.resp[i++] = 0x00;
    s_nfc.resp[i++] = 0xFF;
    s_nfc.resp[i++] = (uint8_t)len;
    s_nfc.resp[i++] = (uint8_t)(0x100 - len);
    for (size_t k = 0; k < n; ++k) {
        s_nfc.resp[i++] = data[k];
        sum = (uint8_t)(sum + data[k]);
    }
    s_nfc.resp[i++] = (uint8_t)(0x100 - sum);
    s_nfc.resp[i++] = 0x00;
    s_nfc.resp_len = i;
}

static void pn532_handle_write(const uint8_t *f, size_t len)
{
    s_nfc.ack_pending = false;
    s_nfc.resp_pending = false;
    if (len < 7) return;
    if (!(f[0] == 0x00 && f[1] == 0x00 && f[2] == 0xFF)) return;
    uint8_t l = f[3], lcs = f[4];
    if ((uint8_t)(l + lcs) != 0) return;
    if (len < (size_t)(5 + l + 2)) return;
    if (f[5] != 0xD4) return;
    uint8_t sum = 0;
    for (uint8_t k = 0; k < l; ++k) sum = (uint8_t)(sum + f[5 + k]);
    if ((uint8_t)(sum + f[5 + l]) != 0) return; /* bad DCS: no ACK */
    s_nfc.ack_pending = true;
    uint8_t cmd = f[6];
    switch (cmd) {
        case 0x02: { /* GetFirmwareVersion */
            const uint8_t r[] = { 0xD5, 0x03, 0x32, 0x01, 0x06, 0x07 };
            pn532_build_response(r, sizeof(r));
            s_nfc.resp_pending = true;
            break;
        }
        case 0x14: { /* SAMConfiguration */
            const uint8_t r[] = { 0xD5, 0x15 };
            pn532_build_response(r, sizeof(r));
            s_nfc.resp_pending = true;
            break;
        }
        case 0x4A: { /* InListPassiveTarget */
            if (!s_nfc.tag_present || s_nfc.uid_len == 0) {
                const uint8_t r[] = { 0xD5, 0x4B, 0x00 };
                pn532_build_response(r, sizeof(r));
            } else {
                uint8_t ulen = s_nfc.uid_len > 7 ? 7 : s_nfc.uid_len;
                uint8_t r[16];
                r[0] = 0xD5; r[1] = 0x4B; r[2] = 0x01; r[3] = 0x01;
                r[4] = 0x00; r[5] = 0x04; r[6] = 0x08; r[7] = ulen;
                memcpy(&r[8], s_nfc.uid, ulen);
                pn532_build_response(r, (size_t)(8u + ulen));
            }
            s_nfc.resp_pending = true;
            break;
        }
        default: {
            const uint8_t r[] = { 0xD5, 0x7F }; /* unknown command */
            pn532_build_response(r, sizeof(r));
            s_nfc.resp_pending = true;
            break;
        }
    }
}

static bus_status_t emu_i2c_write(uint8_t addr, const uint8_t *data, size_t len)
{
    bus_dev_t d = i2c_dev_of(addr);
    if (d == BUS_DEV_COUNT) return BUS_NACK;
    count(d, len);
    if (s_i2c_fault[addr] != BUS_OK) return s_i2c_fault[addr];
    if (!rail_ok(d)) return BUS_NACK;
    if (len == 0) return BUS_OK;
    switch (d) {
        case BUS_DEV_PWR_MON:
            s_ina.ptr = data[0] & 0x07;
            if (len >= 3 && s_ina.ptr < 8) {
                s_ina.regs[s_ina.ptr][0] = data[1];
                s_ina.regs[s_ina.ptr][1] = data[2];
            }
            return BUS_OK;
        case BUS_DEV_PRESSURE:
            s_bmp.ptr = data[0];
            s_bmp.ptr_valid = true;
            for (size_t k = 1; k < len; ++k) {
                uint8_t reg = (uint8_t)(s_bmp.ptr + k - 1);
                if (reg == 0xE0 && data[k] == 0xB6) { /* soft reset */
                    uint8_t id = s_bmp.regs[0xD0];
                    uint8_t cal[24];
                    memcpy(cal, &s_bmp.regs[0x88], 24);
                    uint8_t raw[6];
                    memcpy(raw, &s_bmp.regs[0xF7], 6);
                    memset(s_bmp.regs, 0, sizeof(s_bmp.regs));
                    s_bmp.regs[0xD0] = id;
                    memcpy(&s_bmp.regs[0x88], cal, 24);
                    memcpy(&s_bmp.regs[0xF7], raw, 6);
                } else if (reg >= 0xF4) {
                    s_bmp.regs[reg] = data[k];
                }
            }
            return BUS_OK;
        case BUS_DEV_ACCEL:
        case BUS_DEV_MAG: {
            lsm_t *m = (d == BUS_DEV_ACCEL) ? &s_acc : &s_mag;
            m->ptr = data[0];
            bool inc = (m->ptr & 0x80) != 0;
            uint8_t reg = m->ptr & 0x7F;
            for (size_t k = 1; k < len; ++k) {
                m->regs[reg] = data[k];
                if (inc) reg++;
            }
            return BUS_OK;
        }
        case BUS_DEV_NFC:
            pn532_handle_write(data, len);
            return BUS_OK;
        case BUS_DEV_GYRO: {
            s_gyro.ptr = data[0] & 0x7Fu;
            for (size_t k = 1; k < len; ++k) {
                uint8_t r = (uint8_t)((s_gyro.ptr + k - 1) & 0x7Fu);
                if (r != 0x0F) s_gyro.regs[r] = data[k];
            }
            return BUS_OK;
        }
        case BUS_DEV_RTC: {
            s_rtc.ptr = data[0] & 0x1Fu;
            for (size_t k = 1; k < len; ++k) {
                uint8_t r = (uint8_t)((s_rtc.ptr + k - 1) & 0x1Fu);
                s_rtc.regs[r] = data[k];
            }
            return BUS_OK;
        }
        case BUS_DEV_HUMIDITY: {
            uint8_t cmd = data[0];
            if (cmd == 0x89) {
                uint8_t s0[2] = { 0xA2, 0x17 };
                uint8_t s1[2] = { 0x40, 0x01 };
                s_sht.resp[0] = s0[0]; s_sht.resp[1] = s0[1]; s_sht.resp[2] = sht40_crc8(s0, 2);
                s_sht.resp[3] = s1[0]; s_sht.resp[4] = s1[1]; s_sht.resp[5] = sht40_crc8(s1, 2);
                s_sht.resp_len = 6;
            } else if (cmd == 0xFD || cmd == 0xF6 || cmd == 0xE0) {
                int32_t t_num = (s_sht.temp_centi_c + 4500) * 65535;
                if (t_num < 0) t_num = 0;
                uint32_t t_raw = (uint32_t)(t_num / 17500);
                if (t_raw > 65535u) t_raw = 65535u;
                int32_t rh_num = ((int32_t)s_sht.rh_centi_pct + 600) * 65535;
                if (rh_num < 0) rh_num = 0;
                uint32_t rh_raw = (uint32_t)(rh_num / 12500);
                if (rh_raw > 65535u) rh_raw = 65535u;
                uint8_t tb[2] = { (uint8_t)(t_raw >> 8), (uint8_t)(t_raw & 0xFF) };
                uint8_t rb[2] = { (uint8_t)(rh_raw >> 8), (uint8_t)(rh_raw & 0xFF) };
                s_sht.resp[0] = tb[0]; s_sht.resp[1] = tb[1]; s_sht.resp[2] = sht40_crc8(tb, 2);
                s_sht.resp[3] = rb[0]; s_sht.resp[4] = rb[1]; s_sht.resp[5] = sht40_crc8(rb, 2);
                s_sht.resp_len = 6;
            }
            return BUS_OK;
        }
        case BUS_DEV_HAPTIC: {
            s_hap.ptr = data[0] & 0x1Fu;
            for (size_t k = 1; k < len; ++k) {
                uint8_t r = (uint8_t)((s_hap.ptr + k - 1) & 0x1Fu);
                if (r == 0x00) continue; /* STATUS read-only */
                s_hap.regs[r] = data[k];
                if (r == 0x0C && (data[k] & 0x01u)) {
                    s_hap.last_effect = s_hap.regs[0x04];
                    s_hap.triggers++;
                    s_hap.regs[0x0C] = 0x00; /* playback complete */
                }
            }
            return BUS_OK;
        }
        default:
            return BUS_NACK;
    }
}

static bus_status_t emu_i2c_read(uint8_t addr, uint8_t *out, size_t len)
{
    bus_dev_t d = i2c_dev_of(addr);
    if (d == BUS_DEV_COUNT) return BUS_NACK;
    count(d, len);
    if (s_i2c_fault[addr] != BUS_OK) return s_i2c_fault[addr];
    if (!rail_ok(d)) return BUS_NACK;
    switch (d) {
        case BUS_DEV_PWR_MON:
            for (size_t k = 0; k < len; ++k) {
                out[k] = (s_ina.ptr < 8) ? s_ina.regs[s_ina.ptr][k & 1] : 0;
            }
            return BUS_OK;
        case BUS_DEV_PRESSURE:
            for (size_t k = 0; k < len; ++k) {
                out[k] = s_bmp.regs[(uint8_t)(s_bmp.ptr + k)];
            }
            return BUS_OK;
        case BUS_DEV_ACCEL:
        case BUS_DEV_MAG: {
            lsm_t *m = (d == BUS_DEV_ACCEL) ? &s_acc : &s_mag;
            bool inc = (m->ptr & 0x80) != 0;
            uint8_t reg = m->ptr & 0x7F;
            for (size_t k = 0; k < len; ++k) {
                out[k] = m->regs[reg];
                if (inc) reg++;
            }
            return BUS_OK;
        }
        case BUS_DEV_NFC: {
            /* First byte is the ready status, then ACK or response frame. */
            static const uint8_t ack[6] = { 0x00, 0x00, 0xFF, 0x00, 0xFF, 0x00 };
            const uint8_t *body = NULL;
            size_t blen = 0;
            bool ready = s_nfc.ack_pending || s_nfc.resp_pending;
            if (s_nfc.ack_pending) {
                body = ack; blen = sizeof(ack);
            } else if (s_nfc.resp_pending) {
                body = s_nfc.resp; blen = s_nfc.resp_len;
            }
            for (size_t k = 0; k < len; ++k) {
                if (k == 0) out[k] = ready ? 0x01 : 0x00;
                else out[k] = (body && k - 1 < blen) ? body[k - 1] : 0x00;
            }
            /* The host reads the frame in pieces (header, then full frame), so a
             * pending frame is consumed only once the read covers all of it. */
            if (ready && len >= 1 + blen) {
                if (s_nfc.ack_pending) s_nfc.ack_pending = false;
                else s_nfc.resp_pending = false;
            }
            return BUS_OK;
        }
        case BUS_DEV_GYRO:
            for (size_t k = 0; k < len; ++k) {
                out[k] = s_gyro.regs[(uint8_t)((s_gyro.ptr + k) & 0x7Fu)];
            }
            return BUS_OK;
        case BUS_DEV_RTC:
            for (size_t k = 0; k < len; ++k) {
                out[k] = s_rtc.regs[(uint8_t)((s_rtc.ptr + k) & 0x1Fu)];
            }
            return BUS_OK;
        case BUS_DEV_HUMIDITY:
            for (size_t k = 0; k < len; ++k) {
                out[k] = (k < s_sht.resp_len) ? s_sht.resp[k] : 0;
            }
            return BUS_OK;
        case BUS_DEV_HAPTIC:
            for (size_t k = 0; k < len; ++k) {
                out[k] = s_hap.regs[(uint8_t)((s_hap.ptr + k) & 0x1Fu)];
            }
            return BUS_OK;
        default:
            return BUS_NACK;
    }
}

/* ---- SPI devices ---- */

static void epd_command(uint8_t c)
{
    s_epd.cmd = c;
    switch (c) {
        case 0x12: /* SWRESET */
            s_epd.ram_pos = 0;
            s_epd.busy_polls = 1;
            break;
        case 0x24: /* WRITE_RAM */
            s_epd.ram_pos = 0;
            break;
        case 0x20: /* MASTER_ACTIVATION: refresh */
            s_epd.refreshes++;
            s_epd.busy_polls = 3;
            break;
        case 0x10: /* DEEP_SLEEP */
            s_epd.sleep = true;
            break;
        default:
            break;
    }
}

static bus_status_t emu_spi(int cs, int dc, const uint8_t *tx, uint8_t *rx, size_t len)
{
    if (cs == PIN_EPD_CS) {
        count(BUS_DEV_EPD, len);
        if (!rail_ok(BUS_DEV_EPD)) return BUS_NACK;
        for (size_t k = 0; k < len; ++k) {
            if (rx) rx[k] = 0x00;
            if (dc == 0) {
                epd_command(tx[k]);
            } else if (s_epd.cmd == 0x24) {
                if (s_epd.ram_pos < EPD_RAM_SIZE) s_epd.ram[s_epd.ram_pos++] = tx[k];
            }
        }
        return BUS_OK;
    }
    if (cs == PIN_EXT_FLASH_CS) {
        count(BUS_DEV_EXT_FLASH, len);
        if (!rail_ok(BUS_DEV_EXT_FLASH) || len == 0) return BUS_NACK;
        uint8_t cmd = tx[0];
        uint32_t addr = 0;
        if (len >= 4) addr = ((uint32_t)tx[1] << 16) | ((uint32_t)tx[2] << 8) | tx[3];
        if (rx) memset(rx, 0, len);
        switch (cmd) {
            case 0x9F: /* JEDEC ID */
                if (rx) {
                    if (len > 1) rx[1] = 0xEF;
                    if (len > 2) rx[2] = 0x40;
                    if (len > 3) rx[3] = 0x18;
                }
                break;
            case 0x06: /* WRITE ENABLE */
                s_flash.wel = true;
                break;
            case 0x04: /* WRITE DISABLE */
                s_flash.wel = false;
                break;
            case 0x05: /* READ STATUS */
                if (rx && len > 1) rx[1] = s_flash.wel ? 0x02 : 0x00;
                break;
            case 0x03: /* READ DATA */
                for (size_t k = 4; k < len; ++k) {
                    uint32_t a = addr + (uint32_t)(k - 4);
                    {
                        uint8_t *cell = emu_flash_byte(a, false);
                        if (rx) rx[k] = cell ? *cell : 0xFF;
                    }
                }
                break;
            case 0x02: /* PAGE PROGRAM: bits can only go 1 -> 0 */
                if (s_flash.wel) {
                    for (size_t k = 4; k < len; ++k) {
                        uint32_t a = addr + (uint32_t)(k - 4);
                        if ((a & ~0xFFu) != (addr & ~0xFFu)) break; /* page wrap stop */
                        {
                            uint8_t *cell = emu_flash_byte(a, true);
                            if (cell) *cell &= tx[k];
                        }
                    }
                    s_flash.wel = false;
                }
                break;
            case 0x20: /* SECTOR ERASE 4K */
                if (s_flash.wel && len >= 4) {
                    uint32_t base = addr & ~0xFFFu;
                    if (base < EMU_FLASH_SIZE && s_flash_sectors[base / 4096u]) {
                        free(s_flash_sectors[base / 4096u]);
                        s_flash_sectors[base / 4096u] = NULL;
                    }
                    s_flash.wel = false;
                }
                break;
            default:
                break;
        }
        return BUS_OK;
    }
    return BUS_NACK;
}

/* ---- radio peers ---- */

static bus_status_t emu_radio(int kind, const uint8_t *tx, size_t n, uint8_t *rx, size_t max, size_t *rn)
{
    bus_dev_t d = kind == 0 ? BUS_DEV_WIFI : BUS_DEV_BLE;
    count(d, n);
    *rn = 0;
    if (n < 2) return BUS_ERR;
    if (kind == 0) {
        /* Wi-Fi link frames: 'W', subtype. 0x00 assoc req -> 0x01 assoc resp;
         * 0x08 data -> 0x0D ACK. */
        if (tx[0] != 'W') return BUS_ERR;
        if (tx[1] == 0x00) {
            s_radio_wifi_state = 1;
            if (max >= 3) { rx[0] = 'W'; rx[1] = 0x01; rx[2] = 0x00; *rn = 3; }
            return BUS_OK;
        }
        if (tx[1] == 0x08) {
            if (s_radio_wifi_state != 1) return BUS_ERR;
            if (max >= 3) { rx[0] = 'W'; rx[1] = 0x0D; rx[2] = 0x00; *rn = 3; }
            return BUS_OK;
        }
        return BUS_ERR;
    }
    /* BLE HCI-like frames: 'B', opcode. 0x01 reset -> 0x0E cmd complete;
     * 0x02 LE create connection -> 0x03 connected; 0x12 ATT write -> 0x13 write rsp. */
    if (tx[0] != 'B') return BUS_ERR;
    if (tx[1] == 0x01) {
        s_radio_ble_state = 1;
        if (max >= 3) { rx[0] = 'B'; rx[1] = 0x0E; rx[2] = 0x00; *rn = 3; }
        return BUS_OK;
    }
    if (tx[1] == 0x02) {
        if (s_radio_ble_state < 1) return BUS_ERR;
        s_radio_ble_state = 2;
        if (max >= 3) { rx[0] = 'B'; rx[1] = 0x03; rx[2] = 0x00; *rn = 3; }
        return BUS_OK;
    }
    if (tx[1] == 0x12) {
        if (s_radio_ble_state != 2) return BUS_ERR;
        if (max >= 3) { rx[0] = 'B'; rx[1] = 0x13; rx[2] = 0x00; *rn = 3; }
        return BUS_OK;
    }
    return BUS_ERR;
}

/* ------------------------------------------------------------------ */
/* PSRAM                                                               */
/* ------------------------------------------------------------------ */

static uint8_t *s_psram_fallback;
static bool s_psram_hw;

bool bus_psram_available(void)
{
#if defined(ESP_PLATFORM) && CONFIG_SPIRAM
    return esp_psram_is_initialized();
#else
    return false;
#endif
}

size_t bus_psram_size(void)
{
#if defined(ESP_PLATFORM) && CONFIG_SPIRAM
    if (esp_psram_is_initialized()) return esp_psram_get_size();
#endif
    return 0;
}

void *bus_psram_alloc(size_t bytes)
{
    s_psram_hw = false;
#if defined(ESP_PLATFORM) && CONFIG_SPIRAM
    if (esp_psram_is_initialized()) {
        void *p = heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM);
        if (p) {
            s_psram_hw = true;
            count(BUS_DEV_PSRAM, 0);
            return p;
        }
    }
#endif
    /* No PSRAM mapped (QEMU without SPIRAM, or host): use a plain buffer and
     * report hw=false so the result is not mistaken for real PSRAM traffic. */
    free(s_psram_fallback);
    s_psram_fallback = (uint8_t *)malloc(bytes);
    return s_psram_fallback;
}

void bus_psram_free(void *p)
{
    if (p == s_psram_fallback) {
        free(s_psram_fallback);
        s_psram_fallback = NULL;
        return;
    }
#if defined(ESP_PLATFORM) && CONFIG_SPIRAM
    heap_caps_free(p);
#else
    free(p);
#endif
}

#define PSRAM_MODEL_SIZE (64u * 1024u)
static uint8_t s_psram_model[PSRAM_MODEL_SIZE];

bool bus_psram_via_spi_model(void)
{
    return !bus_psram_available();
}

bus_status_t bus_psram_spi(const uint8_t *tx, uint8_t *rx, size_t len)
{
    if (!s_inited || !tx || len == 0) return BUS_ERR;
    count(BUS_DEV_PSRAM, len);
    uint32_t addr = 0;
    if (len >= 4) addr = ((uint32_t)tx[1] << 16) | ((uint32_t)tx[2] << 8) | tx[3];
    if (rx) memset(rx, 0, len);
#if defined(ESP_PLATFORM) && CONFIG_SPIRAM
    if (bus_psram_available() && (tx[0] == 0x02 || tx[0] == 0x03)) {
        /* Real mapped PSRAM: perform the same access through the memory map. */
        static uint8_t *mapped;
        static size_t mapped_size;
        if (!mapped) {
            mapped_size = bus_psram_size();
            mapped = (uint8_t *)heap_caps_malloc(mapped_size, MALLOC_CAP_SPIRAM);
        }
        if (mapped && addr + (len - 4) <= mapped_size) {
            if (tx[0] == 0x02) memcpy(mapped + addr, tx + 4, len - 4);
            else if (rx) memcpy(rx + 4, mapped + addr, len - 4);
            return BUS_OK;
        }
    }
#endif
    switch (tx[0]) {
        case 0x9F: /* read ID: MF ID 0x0D, KGD 0x5D */
            if (rx) {
                if (len > 1) rx[1] = 0x0D;
                if (len > 2) rx[2] = 0x5D;
            }
            break;
        case 0x02:
            for (size_t k = 4; k < len; ++k) {
                uint32_t a = (addr + (uint32_t)(k - 4)) % PSRAM_MODEL_SIZE;
                s_psram_model[a] = tx[k];
            }
            break;
        case 0x03:
            for (size_t k = 4; k < len; ++k) {
                uint32_t a = (addr + (uint32_t)(k - 4)) % PSRAM_MODEL_SIZE;
                if (rx) rx[k] = s_psram_model[a];
            }
            break;
        default:
            break;
    }
    return BUS_OK;
}

/* ------------------------------------------------------------------ */
/* Public API dispatch                                                 */
/* ------------------------------------------------------------------ */

#ifdef A2179_HW_BUS
static i2c_master_bus_handle_t s_hw_i2c;
static spi_device_handle_t s_hw_epd;
static spi_device_handle_t s_hw_flash;
#endif

void bus_init(int backend)
{
    if (backend < 0) {
#ifdef A2179_HW_BUS
        backend = BUS_BACKEND_HW;
#else
        backend = BUS_BACKEND_EMU;
#endif
    }
    s_backend = (backend == BUS_BACKEND_HW) ? BUS_BACKEND_HW : BUS_BACKEND_EMU;
    emu_reset_devices();
    bus_counters_reset();
    s_inited = true;
#ifdef A2179_HW_BUS
    if (s_backend == BUS_BACKEND_HW) {
        i2c_master_bus_config_t bc = {
            .i2c_port = I2C_NUM_0,
            .sda_io_num = PIN_I2C_SDA,
            .scl_io_num = PIN_I2C_SCL,
            .clk_source = I2C_CLK_SRC_DEFAULT,
            .glitch_ignore_cnt = 7,
            .flags.enable_internal_pullup = true,
        };
        i2c_new_master_bus(&bc, &s_hw_i2c);
        spi_bus_config_t sb = {
            .mosi_io_num = PIN_SPI_MOSI,
            .miso_io_num = PIN_SPI_MISO,
            .sclk_io_num = PIN_SPI_SCK,
            .quadwp_io_num = -1,
            .quadhd_io_num = -1,
            .max_transfer_sz = 8192,
        };
        spi_bus_initialize(SPI2_HOST, &sb, SPI_DMA_CH_AUTO);
        spi_device_interface_config_t epd = {
            .clock_speed_hz = 4 * 1000 * 1000, .mode = 0, .spics_io_num = PIN_EPD_CS, .queue_size = 1,
        };
        spi_device_interface_config_t fl = {
            .clock_speed_hz = 20 * 1000 * 1000, .mode = 0, .spics_io_num = PIN_EXT_FLASH_CS, .queue_size = 1,
        };
        spi_bus_add_device(SPI2_HOST, &epd, &s_hw_epd);
        spi_bus_add_device(SPI2_HOST, &fl, &s_hw_flash);
        gpio_set_direction(PIN_EPD_DC, GPIO_MODE_OUTPUT);
    }
#endif
}

#ifdef A2179_HW_BUS
static bus_status_t hw_err(esp_err_t e)
{
    if (e == ESP_OK) return BUS_OK;
    if (e == ESP_ERR_TIMEOUT) return BUS_TIMEOUT;
    return BUS_NACK;
}

static bus_status_t hw_i2c_xfer(uint8_t addr, const uint8_t *wr, size_t wl, uint8_t *rd, size_t rl)
{
    bus_dev_t d = i2c_dev_of(addr);
    if (d != BUS_DEV_COUNT) count(d, wl + rl);
    i2c_device_config_t dc = { .dev_addr_length = I2C_ADDR_BIT_LEN_7, .device_address = addr, .scl_speed_hz = 400000 };
    i2c_master_dev_handle_t dev;
    esp_err_t e = i2c_master_bus_add_device(s_hw_i2c, &dc, &dev);
    if (e != ESP_OK) return hw_err(e);
    if (wl && rl) e = i2c_master_transmit_receive(dev, wr, wl, rd, rl, 50);
    else if (wl) e = i2c_master_transmit(dev, wr, wl, 50);
    else e = i2c_master_receive(dev, rd, rl, 50);
    i2c_master_bus_rm_device(dev);
    return hw_err(e);
}
#endif

bus_status_t bus_i2c_write(uint8_t addr7, const uint8_t *data, size_t len)
{
    if (!s_inited || (!data && len)) return BUS_ERR;
#ifdef A2179_HW_BUS
    if (s_backend == BUS_BACKEND_HW) return hw_i2c_xfer(addr7, data, len, NULL, 0);
#endif
    return emu_i2c_write(addr7, data, len);
}

bus_status_t bus_i2c_read(uint8_t addr7, uint8_t *data, size_t len)
{
    if (!s_inited || (!data && len)) return BUS_ERR;
#ifdef A2179_HW_BUS
    if (s_backend == BUS_BACKEND_HW) return hw_i2c_xfer(addr7, NULL, 0, data, len);
#endif
    return emu_i2c_read(addr7, data, len);
}

bus_status_t bus_i2c_write_read(uint8_t addr7, const uint8_t *wr, size_t wr_len, uint8_t *rd, size_t rd_len)
{
    if (!s_inited) return BUS_ERR;
#ifdef A2179_HW_BUS
    if (s_backend == BUS_BACKEND_HW) return hw_i2c_xfer(addr7, wr, wr_len, rd, rd_len);
#endif
    bus_status_t st = emu_i2c_write(addr7, wr, wr_len);
    if (st != BUS_OK) return st;
    return emu_i2c_read(addr7, rd, rd_len);
}

bus_status_t bus_spi_transfer(int cs_pin, int dc, const uint8_t *tx, uint8_t *rx, size_t len)
{
    if (!s_inited || !tx) return BUS_ERR;
#ifdef A2179_HW_BUS
    if (s_backend == BUS_BACKEND_HW) {
        spi_device_handle_t h = (cs_pin == PIN_EPD_CS) ? s_hw_epd : s_hw_flash;
        count(cs_pin == PIN_EPD_CS ? BUS_DEV_EPD : BUS_DEV_EXT_FLASH, len);
        if (cs_pin == PIN_EPD_CS && dc >= 0) gpio_set_level(PIN_EPD_DC, dc);
        spi_transaction_t t;
        memset(&t, 0, sizeof(t));
        t.length = len * 8;
        t.tx_buffer = tx;
        t.rx_buffer = rx;
        return hw_err(spi_device_transmit(h, &t));
    }
#endif
    return emu_spi(cs_pin, dc, tx, rx, len);
}

bus_status_t bus_gpio_config_output(int pin)
{
    if (pin < 0 || pin >= 40) return BUS_ERR;
#ifdef A2179_HW_BUS
    if (s_backend == BUS_BACKEND_HW) return hw_err(gpio_set_direction(pin, GPIO_MODE_OUTPUT));
#endif
    return BUS_OK;
}

bus_status_t bus_gpio_config_input(int pin, bool pullup)
{
    if (pin < 0 || pin >= 40) return BUS_ERR;
#ifdef A2179_HW_BUS
    if (s_backend == BUS_BACKEND_HW) {
        gpio_set_direction(pin, GPIO_MODE_INPUT);
        if (pullup) gpio_set_pull_mode(pin, GPIO_PULLUP_ONLY);
        return BUS_OK;
    }
#endif
    (void)pullup;
    return BUS_OK;
}

void bus_gpio_write(int pin, int level)
{
    if (pin < 0 || pin >= 40) return;
    if (pin == PIN_EPD_RST || pin == PIN_PWR_EN_SENS_NFC || pin == PIN_PWR_EN_GPS_EPD) {
        /* counted with their devices below */
    }
#ifdef A2179_HW_BUS
    if (s_backend == BUS_BACKEND_HW) {
        gpio_set_level(pin, level);
        return;
    }
#endif
    if (pin == PIN_EPD_RST) {
        count(BUS_DEV_EPD, 1);
        if (level == 0) {
            s_epd.in_reset = true;
        } else if (s_epd.in_reset) {
            s_epd.in_reset = false;
            s_epd.cmd = 0;
            s_epd.sleep = false;
        }
    }
    s_pins[pin] = level ? 1 : 0;
}

int bus_gpio_read(int pin)
{
    if (pin < 0 || pin >= 40) return 0;
#ifdef A2179_HW_BUS
    if (s_backend == BUS_BACKEND_HW) return gpio_get_level(pin);
#endif
    if (pin == PIN_EPD_BUSY) {
        count(BUS_DEV_EPD, 1);
        if (s_epd.busy_polls > 0) {
            s_epd.busy_polls--;
            return 1;
        }
        return 0;
    }
    if (pin == PIN_BTN_BACK || pin == PIN_BTN_ACTION || pin == PIN_ENC_SW) count(BUS_DEV_BUTTONS, 1);
    if (pin == PIN_ENC_A || pin == PIN_ENC_B) count(BUS_DEV_ENCODER, 1);
    return s_pins[pin];
}

bus_status_t bus_uart_init(int uart_num, int tx_pin, int rx_pin, int baud)
{
#ifdef A2179_HW_BUS
    if (s_backend == BUS_BACKEND_HW) {
        uart_config_t c = {
            .baud_rate = baud, .data_bits = UART_DATA_8_BITS, .parity = UART_PARITY_DISABLE,
            .stop_bits = UART_STOP_BITS_1, .flow_ctrl = UART_HW_FLOWCTRL_DISABLE, .source_clk = UART_SCLK_DEFAULT,
        };
        if (uart_driver_install(uart_num, 1024, 0, 0, NULL, 0) != ESP_OK) return BUS_ERR;
        uart_param_config(uart_num, &c);
        uart_set_pin(uart_num, tx_pin, rx_pin, -1, -1);
        return BUS_OK;
    }
#endif
    (void)uart_num; (void)tx_pin; (void)rx_pin; (void)baud;
    return BUS_OK;
}

size_t bus_uart_read(int uart_num, uint8_t *buf, size_t max)
{
#ifdef A2179_HW_BUS
    if (s_backend == BUS_BACKEND_HW) {
        int n = uart_read_bytes(uart_num, buf, max, 0);
        if (n > 0) count(BUS_DEV_GPS, (size_t)n);
        return n > 0 ? (size_t)n : 0;
    }
#endif
    (void)uart_num;
    size_t n = 0;
    while (n < max && s_gps_len > 0) {
        buf[n++] = s_gps_rx[s_gps_head];
        s_gps_head = (s_gps_head + 1) % sizeof(s_gps_rx);
        s_gps_len--;
    }
    if (n) count(BUS_DEV_GPS, n);
    return n;
}

bus_status_t bus_uart_write(int uart_num, const uint8_t *buf, size_t len)
{
#ifdef A2179_HW_BUS
    if (s_backend == BUS_BACKEND_HW) {
        return uart_write_bytes(uart_num, buf, len) < 0 ? BUS_ERR : BUS_OK;
    }
#endif
    (void)uart_num; (void)buf;
    count(BUS_DEV_GPS, len);
    return BUS_OK;
}

bus_status_t bus_radio_xfer(int kind, const uint8_t *tx, size_t tx_len,
                            uint8_t *rx, size_t rx_max, size_t *rx_len)
{
    if (!s_inited || !tx || !rx || !rx_len) return BUS_ERR;
    if (s_backend == BUS_BACKEND_HW) return BUS_ERR;
    return emu_radio(kind, tx, tx_len, rx, rx_max, rx_len);
}

/* ---- emulation controls ---- */

void bus_emu_set_i2c_fault(uint8_t addr7, bus_status_t fault)
{
    if (addr7 < 128) s_i2c_fault[addr7] = fault;
}

void bus_emu_set_device_powered(bus_dev_t dev, bool powered)
{
    if (dev >= 0 && dev < BUS_DEV_COUNT) s_powered[dev] = powered;
}

void bus_emu_set_pin(int pin, int level)
{
    if (pin >= 0 && pin < 40) s_pins[pin] = level ? 1 : 0;
}

void bus_emu_gps_feed(const char *bytes)
{
    if (!bytes) return;
    for (const char *p = bytes; *p; ++p) {
        if (s_gps_len >= sizeof(s_gps_rx)) break;
        s_gps_rx[(s_gps_head + s_gps_len) % sizeof(s_gps_rx)] = (uint8_t)*p;
        s_gps_len++;
    }
}

void bus_emu_gps_clear(void)
{
    s_gps_head = s_gps_len = 0;
}

const uint8_t *bus_emu_epd_ram(size_t *len)
{
    if (len) *len = EPD_RAM_SIZE;
    return s_epd.ram;
}

uint32_t bus_emu_epd_refreshes(void)
{
    return s_epd.refreshes;
}

bool bus_emu_flash_wel(void)
{
    return s_flash.wel;
}

static uint16_t emu_le16u(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static int16_t emu_le16s(const uint8_t *p) { return (int16_t)emu_le16u(p); }

static int32_t emu_bmp280_eval_temp(int32_t adc_t, int32_t *out_tfine)
{
    const uint8_t *c = &s_bmp.regs[0x88];
    uint16_t t1 = emu_le16u(c);
    int16_t t2 = emu_le16s(c + 2);
    int16_t t3 = emu_le16s(c + 4);
    int32_t v1 = ((((adc_t >> 3) - ((int32_t)t1 << 1))) * ((int32_t)t2)) >> 11;
    int32_t v2 = (((((adc_t >> 4) - ((int32_t)t1)) * ((adc_t >> 4) - ((int32_t)t1))) >> 12) * ((int32_t)t3)) >> 14;
    int32_t tfine = v1 + v2;
    if (out_tfine) *out_tfine = tfine;
    return (tfine * 5 + 128) >> 8;
}

static int32_t emu_bmp280_eval_press(int32_t adc_p, int32_t tfine)
{
    const uint8_t *c = &s_bmp.regs[0x88];
    uint16_t sp1 = emu_le16u(c + 6);
    int16_t sp2 = emu_le16s(c + 8),  sp3 = emu_le16s(c + 10);
    int16_t sp4 = emu_le16s(c + 12), sp5 = emu_le16s(c + 14), sp6 = emu_le16s(c + 16);
    int16_t sp7 = emu_le16s(c + 18), sp8 = emu_le16s(c + 20), sp9 = emu_le16s(c + 22);
    int64_t p1 = ((int64_t)tfine) - 128000;
    int64_t p2 = p1 * p1 * (int64_t)sp6;
    p2 = p2 + ((p1 * (int64_t)sp5) << 17);
    p2 = p2 + (((int64_t)sp4) << 35);
    p1 = ((p1 * p1 * (int64_t)sp3) >> 8) + ((p1 * (int64_t)sp2) << 12);
    p1 = (((((int64_t)1) << 47) + p1)) * ((int64_t)sp1) >> 33;
    if (p1 == 0) return 0;
    int64_t p = 1048576 - adc_p;
    p = (((p << 31) - p2) * 3125) / p1;
    p1 = (((int64_t)sp9) * (p >> 13) * (p >> 13)) >> 25;
    p2 = (((int64_t)sp8) * p) >> 19;
    p = ((p + p1 + p2) >> 8) + (((int64_t)sp7) << 4);
    return (int32_t)(p / 256);
}

void bus_emu_set_ina219(uint16_t bus_mv, int16_t current_ma)
{
    uint16_t bus = (uint16_t)((((uint32_t)bus_mv / 4u) << 3) | 0x0002u);
    s_ina.regs[2][0] = (uint8_t)(bus >> 8);
    s_ina.regs[2][1] = (uint8_t)(bus & 0xFF);
    int32_t scaled = (int32_t)current_ma * 10;
    if (scaled > 32767) scaled = 32767;
    if (scaled < -32768) scaled = -32768;
    uint16_t u = (uint16_t)(int16_t)scaled;
    s_ina.regs[1][0] = (uint8_t)(u >> 8);
    s_ina.regs[1][1] = (uint8_t)(u & 0xFF);
    s_ina.regs[4][0] = (uint8_t)(u >> 8);
    s_ina.regs[4][1] = (uint8_t)(u & 0xFF);
}

void bus_emu_set_bmp280(int32_t pressure_pa, int32_t temp_centi_c)
{
    /* Binary search 20-bit adc_T (monotonic increasing with temperature). */
    int32_t lo = 0, hi = 0xFFFFF;
    while (lo < hi) {
        int32_t mid = lo + (hi - lo) / 2;
        if (emu_bmp280_eval_temp(mid, NULL) < temp_centi_c) lo = mid + 1;
        else hi = mid;
    }
    int32_t adc_t = lo;
    int32_t tfine = 0;
    (void)emu_bmp280_eval_temp(adc_t, &tfine);

    /* Binary search 20-bit adc_P (monotonic decreasing with pressure). */
    lo = 0; hi = 0xFFFFF;
    while (lo < hi) {
        int32_t mid = lo + (hi - lo) / 2;
        if (emu_bmp280_eval_press(mid, tfine) > pressure_pa) lo = mid + 1;
        else hi = mid;
    }
    int32_t adc_p = lo;

    s_bmp.regs[0xF7] = (uint8_t)((adc_p >> 12) & 0xFF);
    s_bmp.regs[0xF8] = (uint8_t)((adc_p >> 4) & 0xFF);
    s_bmp.regs[0xF9] = (uint8_t)((adc_p & 0x0F) << 4);
    s_bmp.regs[0xFA] = (uint8_t)((adc_t >> 12) & 0xFF);
    s_bmp.regs[0xFB] = (uint8_t)((adc_t >> 4) & 0xFF);
    s_bmp.regs[0xFC] = (uint8_t)((adc_t & 0x0F) << 4);
}

void bus_emu_set_accel(int16_t x_mg, int16_t y_mg, int16_t z_mg)
{
    put_le16(&s_acc.regs[0x28], (int16_t)((x_mg / 4) * 64));
    put_le16(&s_acc.regs[0x2A], (int16_t)((y_mg / 4) * 64));
    put_le16(&s_acc.regs[0x2C], (int16_t)((z_mg / 4) * 64));
}

void bus_emu_set_mag(int16_t x_mgauss, int16_t y_mgauss, int16_t z_mgauss)
{
    put_le16(&s_mag.regs[0x68], (int16_t)(((int32_t)x_mgauss * 2) / 3));
    put_le16(&s_mag.regs[0x6A], (int16_t)(((int32_t)y_mgauss * 2) / 3));
    put_le16(&s_mag.regs[0x6C], (int16_t)(((int32_t)z_mgauss * 2) / 3));
}

void bus_emu_set_nfc(bool present, const uint8_t *uid, uint8_t uid_len)
{
    s_nfc.tag_present = present && uid != NULL && uid_len > 0;
    memset(s_nfc.uid, 0, sizeof(s_nfc.uid));
    if (s_nfc.tag_present) {
        if (uid_len > 7) uid_len = 7;
        memcpy(s_nfc.uid, uid, uid_len);
        s_nfc.uid_len = uid_len;
    } else {
        s_nfc.uid_len = 0;
    }
}

void bus_emu_set_gyro(int16_t gx_dps, int16_t gy_dps, int16_t gz_dps)
{
    put_le16(&s_gyro.regs[0x22], (int16_t)(((int32_t)gx_dps * 1000) / 70));
    put_le16(&s_gyro.regs[0x24], (int16_t)(((int32_t)gy_dps * 1000) / 70));
    put_le16(&s_gyro.regs[0x26], (int16_t)(((int32_t)gz_dps * 1000) / 70));
}

void bus_emu_set_rtc(uint16_t year, uint8_t month, uint8_t day,
                     uint8_t hour, uint8_t min, uint8_t sec, bool vbat_ok)
{
    uint8_t yr = (year >= 2000u) ? (uint8_t)((year - 2000u) % 100u) : (uint8_t)(year % 100u);
    s_rtc.regs[0x00] = to_bcd(sec % 60u);
    s_rtc.regs[0x01] = to_bcd(min % 60u);
    s_rtc.regs[0x02] = to_bcd(hour % 24u);
    s_rtc.regs[0x04] = to_bcd(day >= 1u && day <= 31u ? day : 1u);
    s_rtc.regs[0x05] = to_bcd(month >= 1u && month <= 12u ? month : 1u);
    s_rtc.regs[0x06] = to_bcd(yr);
    if (vbat_ok) s_rtc.regs[0x0F] &= (uint8_t)~0x80u;
    else s_rtc.regs[0x0F] |= 0x80u;
}

void bus_emu_set_sht40(int32_t temp_centi_c, uint16_t rh_centi_pct)
{
    if (temp_centi_c < -4000) temp_centi_c = -4000;
    if (temp_centi_c > 12500) temp_centi_c = 12500;
    if (rh_centi_pct > 10000u) rh_centi_pct = 10000u;
    s_sht.temp_centi_c = temp_centi_c;
    s_sht.rh_centi_pct = rh_centi_pct;
}

uint32_t bus_emu_haptic_triggers(void)
{
    return s_hap.triggers;
}

uint8_t bus_emu_haptic_last_effect(void)
{
    return s_hap.last_effect;
}
