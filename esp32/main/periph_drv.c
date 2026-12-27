#include "periph_drv.h"
#include "board_pins.h"
#include "periph_mgr.h"
#include "sensors.h"
#include "trace.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ================================================================== */
/* INA219                                                              */
/* ================================================================== */

static bus_status_t ina_read_reg(uint8_t reg, uint16_t *v)
{
    uint8_t b[2];
    bus_status_t st = bus_i2c_write_read(I2C_ADDR_INA219, &reg, 1, b, 2);
    if (st == BUS_OK) *v = (uint16_t)((b[0] << 8) | b[1]);
    return st;
}

static bus_status_t ina_write_reg(uint8_t reg, uint16_t v)
{
    uint8_t b[3] = { reg, (uint8_t)(v >> 8), (uint8_t)(v & 0xFF) };
    return bus_i2c_write(I2C_ADDR_INA219, b, 3);
}

bus_status_t ina219_init(void)
{
    bus_status_t st = ina_write_reg(0x00, 0x399F);
    if (st != BUS_OK) return st;
    /* Calibration: 0.04096 / (current_LSB * Rshunt) = 0.04096 / (0.0001 * 0.1) = 4096 */
    return ina_write_reg(0x05, 4096);
}

bus_status_t ina219_read(uint16_t *bus_mv, int16_t *current_ma, int16_t *shunt_uv_x10)
{
    uint16_t bus, shunt, cur;
    bus_status_t st = ina_read_reg(0x02, &bus);
    if (st != BUS_OK) return st;
    st = ina_read_reg(0x01, &shunt);
    if (st != BUS_OK) return st;
    st = ina_read_reg(0x04, &cur);
    if (st != BUS_OK) return st;
    if (bus_mv) *bus_mv = (uint16_t)((bus >> 3) * 4u);
    if (shunt_uv_x10) *shunt_uv_x10 = (int16_t)shunt; /* LSB 10 uV */
    if (current_ma) {
        /* current LSB 0.1 mA */
        int32_t c = (int16_t)cur;
        *current_ma = (int16_t)(c / 10);
    }
    return BUS_OK;
}

/* ================================================================== */
/* BMP280                                                              */
/* ================================================================== */

static uint16_t s_t1, s_p1;
static int16_t s_t2, s_t3, s_p2, s_p3, s_p4, s_p5, s_p6, s_p7, s_p8, s_p9;
static int32_t s_t_fine;

static uint16_t le16u(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static int16_t le16s(const uint8_t *p) { return (int16_t)le16u(p); }

bus_status_t bmp280_init(uint8_t *chip_id)
{
    uint8_t reg = 0xD0, id = 0;
    bus_status_t st = bus_i2c_write_read(I2C_ADDR_BMP280, &reg, 1, &id, 1);
    if (st != BUS_OK) return st;
    if (chip_id) *chip_id = id;
    if (id != 0x58 && id != 0x60) return BUS_ERR;

    uint8_t rst[2] = { 0xE0, 0xB6 };
    st = bus_i2c_write(I2C_ADDR_BMP280, rst, 2);
    if (st != BUS_OK) return st;

    reg = 0x88;
    uint8_t c[24];
    st = bus_i2c_write_read(I2C_ADDR_BMP280, &reg, 1, c, 24);
    if (st != BUS_OK) return st;
    s_t1 = le16u(c);      s_t2 = le16s(c + 2);  s_t3 = le16s(c + 4);
    s_p1 = le16u(c + 6);  s_p2 = le16s(c + 8);  s_p3 = le16s(c + 10);
    s_p4 = le16s(c + 12); s_p5 = le16s(c + 14); s_p6 = le16s(c + 16);
    s_p7 = le16s(c + 18); s_p8 = le16s(c + 20); s_p9 = le16s(c + 22);

    /* ctrl_meas: osrs_t x1, osrs_p x1, normal mode */
    uint8_t cm[2] = { 0xF4, 0x27 };
    return bus_i2c_write(I2C_ADDR_BMP280, cm, 2);
}

bus_status_t bmp280_read(int32_t *pressure_pa, int32_t *temp_centi_c)
{
    uint8_t reg = 0xF7, d[6];
    bus_status_t st = bus_i2c_write_read(I2C_ADDR_BMP280, &reg, 1, d, 6);
    if (st != BUS_OK) return st;
    int32_t adc_p = (int32_t)(((uint32_t)d[0] << 12) | ((uint32_t)d[1] << 4) | (d[2] >> 4));
    int32_t adc_t = (int32_t)(((uint32_t)d[3] << 12) | ((uint32_t)d[4] << 4) | (d[5] >> 4));

    /* Bosch BMP280 datasheet 64-bit integer compensation */
    int32_t v1 = ((((adc_t >> 3) - ((int32_t)s_t1 << 1))) * ((int32_t)s_t2)) >> 11;
    int32_t v2 = (((((adc_t >> 4) - ((int32_t)s_t1)) * ((adc_t >> 4) - ((int32_t)s_t1))) >> 12) * ((int32_t)s_t3)) >> 14;
    s_t_fine = v1 + v2;
    int32_t t = (s_t_fine * 5 + 128) >> 8;

    int64_t p1 = ((int64_t)s_t_fine) - 128000;
    int64_t p2 = p1 * p1 * (int64_t)s_p6;
    p2 = p2 + ((p1 * (int64_t)s_p5) << 17);
    p2 = p2 + (((int64_t)s_p4) << 35);
    p1 = ((p1 * p1 * (int64_t)s_p3) >> 8) + ((p1 * (int64_t)s_p2) << 12);
    p1 = (((((int64_t)1) << 47) + p1)) * ((int64_t)s_p1) >> 33;
    int64_t p = 0;
    if (p1 != 0) {
        p = 1048576 - adc_p;
        p = (((p << 31) - p2) * 3125) / p1;
        p1 = (((int64_t)s_p9) * (p >> 13) * (p >> 13)) >> 25;
        p2 = (((int64_t)s_p8) * p) >> 19;
        p = ((p + p1 + p2) >> 8) + (((int64_t)s_p7) << 4);
    }
    if (pressure_pa) *pressure_pa = (int32_t)(p / 256);
    if (temp_centi_c) *temp_centi_c = t;
    return BUS_OK;
}

/* ================================================================== */
/* LSM303AGR                                                           */
/* ================================================================== */

static bus_status_t lsm_write(uint8_t addr, uint8_t reg, uint8_t v)
{
    uint8_t b[2] = { reg, v };
    return bus_i2c_write(addr, b, 2);
}

static bus_status_t lsm_read(uint8_t addr, uint8_t reg, uint8_t *out, size_t n)
{
    uint8_t r = (n > 1) ? (uint8_t)(reg | 0x80) : reg;
    return bus_i2c_write_read(addr, &r, 1, out, n);
}

bus_status_t lsm303_accel_init(uint8_t *who)
{
    uint8_t w = 0;
    bus_status_t st = lsm_read(I2C_ADDR_LSM303_ACC, 0x0F, &w, 1);
    if (st != BUS_OK) return st;
    if (who) *who = w;
    if (w != 0x33) return BUS_ERR;
    st = lsm_write(I2C_ADDR_LSM303_ACC, 0x20, 0x57); /* 100 Hz, XYZ enabled */
    if (st != BUS_OK) return st;
    return lsm_write(I2C_ADDR_LSM303_ACC, 0x23, 0x00); /* normal mode, +/-2g */
}

bus_status_t lsm303_accel_read(int16_t *x_mg, int16_t *y_mg, int16_t *z_mg)
{
    uint8_t d[6];
    bus_status_t st = lsm_read(I2C_ADDR_LSM303_ACC, 0x28, d, 6);
    if (st != BUS_OK) return st;
    /* normal mode: 10-bit left justified, 4 mg/digit */
    if (x_mg) *x_mg = (int16_t)(((int16_t)le16u(d) >> 6) * 4);
    if (y_mg) *y_mg = (int16_t)(((int16_t)le16u(d + 2) >> 6) * 4);
    if (z_mg) *z_mg = (int16_t)(((int16_t)le16u(d + 4) >> 6) * 4);
    return BUS_OK;
}

bus_status_t lsm303_mag_init(uint8_t *who)
{
    uint8_t w = 0;
    bus_status_t st = lsm_read(I2C_ADDR_LSM303_MAG, 0x4F, &w, 1);
    if (st != BUS_OK) return st;
    if (who) *who = w;
    if (w != 0x40) return BUS_ERR;
    st = lsm_write(I2C_ADDR_LSM303_MAG, 0x60, 0x00); /* continuous mode, 10 Hz */
    if (st != BUS_OK) return st;
    return lsm_write(I2C_ADDR_LSM303_MAG, 0x62, 0x10); /* BDU */
}

bus_status_t lsm303_mag_read(int16_t *x, int16_t *y, int16_t *z)
{
    uint8_t d[6];
    bus_status_t st = lsm_read(I2C_ADDR_LSM303_MAG, 0x68, d, 6);
    if (st != BUS_OK) return st;
    /* 1.5 mgauss/LSB */
    if (x) *x = (int16_t)(((int32_t)le16s(d) * 3) / 2);
    if (y) *y = (int16_t)(((int32_t)le16s(d + 2) * 3) / 2);
    if (z) *z = (int16_t)(((int32_t)le16s(d + 4) * 3) / 2);
    return BUS_OK;
}

/* ================================================================== */
/* PN532                                                               */
/* ================================================================== */

static bus_status_t pn532_cmd(const uint8_t *cmd, size_t n, uint8_t *resp, size_t *resp_len)
{
    uint8_t f[32];
    size_t i = 0;
    uint8_t len = (uint8_t)(n + 1);
    uint8_t sum = 0xD4;
    f[i++] = 0x00; f[i++] = 0x00; f[i++] = 0xFF;
    f[i++] = len; f[i++] = (uint8_t)(0x100 - len);
    f[i++] = 0xD4;
    for (size_t k = 0; k < n; ++k) { f[i++] = cmd[k]; sum = (uint8_t)(sum + cmd[k]); }
    f[i++] = (uint8_t)(0x100 - sum);
    f[i++] = 0x00;
    bus_status_t st = bus_i2c_write(I2C_ADDR_PN532_NFC, f, i);
    if (st != BUS_OK) return st;

    /* Wait for ready status, then read ACK */
    uint8_t b[40];
    bool ready = false;
    for (int tries = 0; tries < 20 && !ready; ++tries) {
        st = bus_i2c_read(I2C_ADDR_PN532_NFC, b, 1);
        if (st != BUS_OK) return st;
        ready = (b[0] & 0x01) != 0;
    }
    if (!ready) return BUS_TIMEOUT;
    st = bus_i2c_read(I2C_ADDR_PN532_NFC, b, 7);
    if (st != BUS_OK) return st;
    static const uint8_t ack[6] = { 0x00, 0x00, 0xFF, 0x00, 0xFF, 0x00 };
    if (!(b[0] & 0x01) || memcmp(b + 1, ack, 6) != 0) return BUS_ERR;

    ready = false;
    for (int tries = 0; tries < 20 && !ready; ++tries) {
        st = bus_i2c_read(I2C_ADDR_PN532_NFC, b, 1);
        if (st != BUS_OK) return st;
        ready = (b[0] & 0x01) != 0;
    }
    if (!ready) return BUS_TIMEOUT;
    st = bus_i2c_read(I2C_ADDR_PN532_NFC, b, 1 + 6);
    if (st != BUS_OK) return st;
    if (!(b[1] == 0x00 && b[2] == 0x00 && b[3] == 0xFF)) return BUS_ERR;
    uint8_t rl = b[4];
    if ((uint8_t)(rl + b[5]) != 0 || rl < 2 || rl > 32) return BUS_ERR;
    st = bus_i2c_read(I2C_ADDR_PN532_NFC, b, 1 + 5 + rl + 2);
    if (st != BUS_OK) return st;
    const uint8_t *fr = b + 1;
    if (fr[5] != 0xD5) return BUS_ERR;
    uint8_t s = 0;
    for (uint8_t k = 0; k < rl; ++k) s = (uint8_t)(s + fr[5 + k]);
    if ((uint8_t)(s + fr[5 + rl]) != 0) return BUS_ERR; /* DCS */
    if (resp && resp_len) {
        memcpy(resp, fr + 6, rl - 1);
        *resp_len = rl - 1;
    }
    return BUS_OK;
}

bus_status_t pn532_get_firmware(uint8_t *ic, uint8_t *ver)
{
    const uint8_t c[] = { 0x02 };
    uint8_t r[16];
    size_t n = 0;
    bus_status_t st = pn532_cmd(c, sizeof(c), r, &n);
    if (st != BUS_OK) return st;
    if (n < 3 || r[0] != 0x03) return BUS_ERR;
    if (ic) *ic = r[1];
    if (ver) *ver = r[2];
    return BUS_OK;
}

bus_status_t pn532_sam_config(void)
{
    const uint8_t c[] = { 0x14, 0x01, 0x14, 0x01 };
    uint8_t r[16];
    size_t n = 0;
    bus_status_t st = pn532_cmd(c, sizeof(c), r, &n);
    if (st != BUS_OK) return st;
    return (n >= 1 && r[0] == 0x15) ? BUS_OK : BUS_ERR;
}

bus_status_t pn532_list_passive_target(uint8_t *uid, uint8_t *uid_len)
{
    const uint8_t c[] = { 0x4A, 0x01, 0x00 };
    uint8_t r[32];
    size_t n = 0;
    bus_status_t st = pn532_cmd(c, sizeof(c), r, &n);
    if (st != BUS_OK) return st;
    if (n < 2 || r[0] != 0x4B) return BUS_ERR;
    if (r[1] == 0) { if (uid_len) *uid_len = 0; return BUS_OK; }
    if (n < 8) return BUS_ERR;
    uint8_t l = r[6];
    if (l > 7 || n < (size_t)(7 + l)) return BUS_ERR;
    if (uid) memcpy(uid, r + 7, l);
    if (uid_len) *uid_len = l;
    return BUS_OK;
}

/* ================================================================== */
/* E-paper SSD1680                                                     */
/* ================================================================== */

static bus_status_t epd_cmd(uint8_t c)
{
    return bus_spi_transfer(PIN_EPD_CS, 0, &c, NULL, 1);
}

static bus_status_t epd_data(const uint8_t *d, size_t n)
{
    return bus_spi_transfer(PIN_EPD_CS, 1, d, NULL, n);
}

static uint32_t epd_wait_busy(void)
{
    uint32_t polls = 0;
    while (bus_gpio_read(PIN_EPD_BUSY) == 1 && polls < 1000) polls++;
    return polls;
}

bus_status_t epd_hw_init(void)
{
    bus_gpio_config_output(PIN_EPD_RST);
    bus_gpio_config_output(PIN_EPD_DC);
    bus_gpio_config_input(PIN_EPD_BUSY, false);
    bus_gpio_write(PIN_EPD_RST, 1);
    bus_gpio_write(PIN_EPD_RST, 0);
    bus_gpio_write(PIN_EPD_RST, 1);
    bus_status_t st = epd_cmd(0x12); /* SWRESET */
    if (st != BUS_OK) return st;
    epd_wait_busy();
    const uint8_t drv[3] = { 0x27, 0x01, 0x00 }; /* 296 gates */
    st = epd_cmd(0x01); if (st == BUS_OK) st = epd_data(drv, 3);
    const uint8_t dem = { 0x03 };
    if (st == BUS_OK) st = epd_cmd(0x11);
    if (st == BUS_OK) st = epd_data(&dem, 1);
    const uint8_t xr[2] = { 0x00, 0x0F }; /* x 0..15 bytes = 128 px */
    if (st == BUS_OK) st = epd_cmd(0x44);
    if (st == BUS_OK) st = epd_data(xr, 2);
    const uint8_t yr[4] = { 0x00, 0x00, 0x27, 0x01 }; /* y 0..295 */
    if (st == BUS_OK) st = epd_cmd(0x45);
    if (st == BUS_OK) st = epd_data(yr, 4);
    return st;
}

bus_status_t epd_hw_display(const uint8_t *fb, size_t len, uint32_t *busy_polls)
{
    const uint8_t z = 0x00;
    bus_status_t st = epd_cmd(0x4E); if (st == BUS_OK) st = epd_data(&z, 1);
    if (st == BUS_OK) st = epd_cmd(0x4F);
    const uint8_t y0[2] = { 0x00, 0x00 };
    if (st == BUS_OK) st = epd_data(y0, 2);
    if (st == BUS_OK) st = epd_cmd(0x24);
    if (st == BUS_OK) st = epd_data(fb, len);
    const uint8_t upd = 0xF7;
    if (st == BUS_OK) st = epd_cmd(0x22);
    if (st == BUS_OK) st = epd_data(&upd, 1);
    if (st == BUS_OK) st = epd_cmd(0x20);
    uint32_t p = epd_wait_busy();
    if (busy_polls) *busy_polls = p;
    if (st == BUS_OK && p == 0) return BUS_TIMEOUT; /* BUSY never asserted: controller silent */
    return st;
}

/* ================================================================== */
/* W25Q128JV                                                           */
/* ================================================================== */

bus_status_t w25q_read_jedec(uint8_t id[3])
{
    uint8_t tx[4] = { 0x9F, 0, 0, 0 }, rx[4];
    bus_status_t st = bus_spi_transfer(PIN_EXT_FLASH_CS, -1, tx, rx, 4);
    if (st == BUS_OK) memcpy(id, rx + 1, 3);
    return st;
}

bus_status_t w25q_read_status(uint8_t *sr)
{
    uint8_t tx[2] = { 0x05, 0 }, rx[2];
    bus_status_t st = bus_spi_transfer(PIN_EXT_FLASH_CS, -1, tx, rx, 2);
    if (st == BUS_OK && sr) *sr = rx[1];
    return st;
}

static bus_status_t w25q_wren(void)
{
    uint8_t c = 0x06;
    return bus_spi_transfer(PIN_EXT_FLASH_CS, -1, &c, NULL, 1);
}

static bus_status_t w25q_wait_ready(void)
{
    for (int i = 0; i < 1000; ++i) {
        uint8_t sr = 0;
        bus_status_t st = w25q_read_status(&sr);
        if (st != BUS_OK) return st;
        if ((sr & 0x01) == 0) return BUS_OK;
    }
    return BUS_TIMEOUT;
}

bus_status_t w25q_erase_sector(uint32_t addr)
{
    bus_status_t st = w25q_wren();
    if (st != BUS_OK) return st;
    uint8_t sr = 0;
    st = w25q_read_status(&sr);
    if (st != BUS_OK) return st;
    if ((sr & 0x02) == 0) return BUS_ERR; /* WEL not latched */
    uint8_t tx[4] = { 0x20, (uint8_t)(addr >> 16), (uint8_t)(addr >> 8), (uint8_t)addr };
    st = bus_spi_transfer(PIN_EXT_FLASH_CS, -1, tx, NULL, 4);
    if (st != BUS_OK) return st;
    return w25q_wait_ready();
}

bus_status_t w25q_program(uint32_t addr, const uint8_t *data, size_t len)
{
    while (len > 0) {
        size_t room = 256u - (addr & 0xFFu);
        size_t n = len < room ? len : room;
        bus_status_t st = w25q_wren();
        if (st != BUS_OK) return st;
        uint8_t tx[4 + 256];
        tx[0] = 0x02; tx[1] = (uint8_t)(addr >> 16); tx[2] = (uint8_t)(addr >> 8); tx[3] = (uint8_t)addr;
        memcpy(tx + 4, data, n);
        st = bus_spi_transfer(PIN_EXT_FLASH_CS, -1, tx, NULL, 4 + n);
        if (st != BUS_OK) return st;
        st = w25q_wait_ready();
        if (st != BUS_OK) return st;
        addr += (uint32_t)n;
        data += n;
        len -= n;
    }
    return BUS_OK;
}

bus_status_t w25q_read(uint32_t addr, uint8_t *out, size_t len)
{
    while (len > 0) {
        size_t n = len > 256 ? 256 : len;
        uint8_t tx[4 + 256], rx[4 + 256];
        tx[0] = 0x03; tx[1] = (uint8_t)(addr >> 16); tx[2] = (uint8_t)(addr >> 8); tx[3] = (uint8_t)addr;
        memset(tx + 4, 0, n);
        bus_status_t st = bus_spi_transfer(PIN_EXT_FLASH_CS, -1, tx, rx, 4 + n);
        if (st != BUS_OK) return st;
        memcpy(out, rx + 4, n);
        addr += (uint32_t)n;
        out += n;
        len -= n;
    }
    return BUS_OK;
}

/* ================================================================== */
/* GPS UART                                                            */
/* ================================================================== */

static char s_line[128];
static size_t s_line_len;
static gps_data_t s_gps_last;
static bool s_gps_have;

void gps_uart_start(void)
{
    bus_uart_init(2, PIN_GPS_TX, PIN_GPS_RX, 9600);
    s_line_len = 0;
    s_gps_have = false;
}

bool gps_uart_poll(void *gps_out, uint32_t *lines, uint32_t *bad_checksums)
{
    uint8_t buf[64];
    size_t n;
    bool got = false;
    while ((n = bus_uart_read(2, buf, sizeof(buf))) > 0) {
        for (size_t k = 0; k < n; ++k) {
            char c = (char)buf[k];
            if (c == '\n' || c == '\r') {
                if (s_line_len > 0) {
                    s_line[s_line_len] = '\0';
                    if (lines) (*lines)++;
                    gps_data_t g;
                    if (gps_parse_nmea_gga(s_line, &g)) {
                        s_gps_last = g;
                        s_gps_have = true;
                        got = true;
                    } else if (bad_checksums && strchr(s_line, '*')) {
                        (*bad_checksums)++;
                    }
                    s_line_len = 0;
                }
            } else if (s_line_len < sizeof(s_line) - 1) {
                s_line[s_line_len++] = c;
            } else {
                s_line_len = 0;
            }
        }
    }
    if (gps_out && s_gps_have) *(gps_data_t *)gps_out = s_gps_last;
    return got || s_gps_have;
}

/* ================================================================== */
/* Buttons / encoder GPIO                                              */
/* ================================================================== */

static const int s_btn_pins[3] = { PIN_BTN_BACK, PIN_BTN_ACTION, PIN_ENC_SW };

void inputs_gpio_init(void)
{
    for (int i = 0; i < 3; ++i) bus_gpio_config_input(s_btn_pins[i], true);
    bus_gpio_config_input(PIN_ENC_A, true);
    bus_gpio_config_input(PIN_ENC_B, true);
}

int inputs_read_button(int idx)
{
    if (idx < 0 || idx >= 3) return 0;
    return bus_gpio_read(s_btn_pins[idx]) == 0 ? 1 : 0; /* active low */
}

uint8_t inputs_read_encoder_ab(void)
{
    int a = bus_gpio_read(PIN_ENC_A) ? 1 : 0;
    int b = bus_gpio_read(PIN_ENC_B) ? 1 : 0;
    return (uint8_t)((a << 1) | b);
}

/* ================================================================== */
/* PSRAM                                                               */
/* ================================================================== */

bool psram_bus_pattern_test(size_t bytes, bool *hw, size_t *psram_size, uint32_t *errors)
{
    /* Drive the SPI PSRAM protocol: read ID, write the pattern, read it back,
     * invert, read back again. Every byte travels as an SPI PSRAM transaction. */
    uint32_t err = 0;
    uint8_t id_tx[4] = { 0x9F, 0, 0, 0 }, id_rx[4] = { 0 };
    if (bus_psram_spi(id_tx, id_rx, 4) != BUS_OK) err++;
    if (bytes > 64u * 1024u) bytes = 64u * 1024u;
    uint8_t tx[4 + 256], rx[4 + 256];
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t addr = 0; addr < bytes; addr += 256) {
            size_t n = (bytes - addr) < 256 ? (bytes - addr) : 256;
            tx[0] = 0x02; tx[1] = (uint8_t)(addr >> 16); tx[2] = (uint8_t)(addr >> 8); tx[3] = (uint8_t)addr;
            for (size_t i = 0; i < n; ++i) {
                uint8_t v = (uint8_t)(((addr + i) * 31u) ^ 0xA5u ^ ((addr + i) >> 8));
                tx[4 + i] = pass ? (uint8_t)~v : v;
            }
            if (bus_psram_spi(tx, NULL, 4 + n) != BUS_OK) err++;
        }
        for (uint32_t addr = 0; addr < bytes; addr += 256) {
            size_t n = (bytes - addr) < 256 ? (bytes - addr) : 256;
            tx[0] = 0x03; tx[1] = (uint8_t)(addr >> 16); tx[2] = (uint8_t)(addr >> 8); tx[3] = (uint8_t)addr;
            memset(tx + 4, 0, n);
            memset(rx, 0, sizeof(rx));
            if (bus_psram_spi(tx, rx, 4 + n) != BUS_OK) err++;
            for (size_t i = 0; i < n; ++i) {
                uint8_t v = (uint8_t)(((addr + i) * 31u) ^ 0xA5u ^ ((addr + i) >> 8));
                if (pass) v = (uint8_t)~v;
                if (rx[4 + i] != v) err++;
            }
        }
    }
    bool is_hw = bus_psram_available();
    if (!is_hw && !(id_rx[1] == 0x0D && id_rx[2] == 0x5D)) err++;
    if (hw) *hw = is_hw;
    if (psram_size) *psram_size = bus_psram_size();
    if (errors) *errors = err;
    return err == 0;
}

/* ================================================================== */
/* Radio links                                                         */
/* ================================================================== */

bus_status_t wifi_link_exchange(const uint8_t *payload, size_t len, uint32_t *frames)
{
    uint8_t tx[300], rx[16];
    size_t rn = 0;
    uint32_t f = 0;
    const uint8_t assoc[] = { 'W', 0x00, 'a', '2', '1', '7', '9' };
    bus_status_t st = bus_radio_xfer(0, assoc, sizeof(assoc), rx, sizeof(rx), &rn);
    f++;
    if (st != BUS_OK) return st;
    if (rn != 3 || rx[0] != 'W' || rx[1] != 0x01 || rx[2] != 0x00) return BUS_ERR;
    if (len > sizeof(tx) - 2) return BUS_ERR;
    tx[0] = 'W'; tx[1] = 0x08;
    memcpy(tx + 2, payload, len);
    st = bus_radio_xfer(0, tx, len + 2, rx, sizeof(rx), &rn);
    f++;
    if (frames) *frames = f;
    if (st != BUS_OK) return st;
    if (rn != 3 || rx[0] != 'W' || rx[1] != 0x0D || rx[2] != 0x00) return BUS_ERR;
    return BUS_OK;
}

bus_status_t ble_link_exchange(const uint8_t *payload, size_t len, uint32_t *frames)
{
    uint8_t tx[300], rx[16];
    size_t rn = 0;
    uint32_t f = 0;
    const uint8_t reset[] = { 'B', 0x01 };
    bus_status_t st = bus_radio_xfer(1, reset, sizeof(reset), rx, sizeof(rx), &rn);
    f++;
    if (st != BUS_OK) return st;
    if (rn != 3 || rx[1] != 0x0E || rx[2] != 0x00) return BUS_ERR;
    const uint8_t conn[] = { 'B', 0x02 };
    st = bus_radio_xfer(1, conn, sizeof(conn), rx, sizeof(rx), &rn);
    f++;
    if (st != BUS_OK) return st;
    if (rn != 3 || rx[1] != 0x03 || rx[2] != 0x00) return BUS_ERR;
    if (len > sizeof(tx) - 2) return BUS_ERR;
    tx[0] = 'B'; tx[1] = 0x12;
    memcpy(tx + 2, payload, len);
    st = bus_radio_xfer(1, tx, len + 2, rx, sizeof(rx), &rn);
    f++;
    if (frames) *frames = f;
    if (st != BUS_OK) return st;
    if (rn != 3 || rx[1] != 0x13 || rx[2] != 0x00) return BUS_ERR;
    return BUS_OK;
}

/* ================================================================== */
/* LSM6DSO Gyroscope (I2C 0x6A)                                        */
/* ================================================================== */

bus_status_t lsm6dso_gyro_init(uint8_t *who)
{
    uint8_t reg = 0x0F, w = 0;
    bus_status_t st = bus_i2c_write_read(I2C_ADDR_LSM6DSO_GYRO, &reg, 1, &w, 1);
    if (st != BUS_OK) return st;
    if (who) *who = w;
    if (w != 0x6C) return BUS_ERR;
    uint8_t cfg[2] = { 0x11, 0x4C }; /* CTRL2_G: 104 Hz, +/-2000 dps */
    return bus_i2c_write(I2C_ADDR_LSM6DSO_GYRO, cfg, 2);
}

bus_status_t lsm6dso_gyro_read(int16_t *gx_dps, int16_t *gy_dps, int16_t *gz_dps)
{
    uint8_t reg = 0x22, d[6];
    bus_status_t st = bus_i2c_write_read(I2C_ADDR_LSM6DSO_GYRO, &reg, 1, d, 6);
    if (st != BUS_OK) return st;
    int32_t rx = le16s(d);
    int32_t ry = le16s(d + 2);
    int32_t rz = le16s(d + 4);
    if (gx_dps) *gx_dps = (int16_t)((rx * 70 + (rx >= 0 ? 500 : -500)) / 1000);
    if (gy_dps) *gy_dps = (int16_t)((ry * 70 + (ry >= 0 ? 500 : -500)) / 1000);
    if (gz_dps) *gz_dps = (int16_t)((rz * 70 + (rz >= 0 ? 500 : -500)) / 1000);
    return BUS_OK;
}

/* ================================================================== */
/* DS3231 RTC with VBAT Backup Battery (I2C 0x68)                      */
/* ================================================================== */

static uint8_t from_bcd(uint8_t b) { return (uint8_t)(((b >> 4) * 10u) + (b & 0x0Fu)); }
static uint8_t to_bcd_u8(uint8_t v) { return (uint8_t)(((v / 10u) << 4) | (v % 10u)); }

bus_status_t ds3231_init(bool *vbat_ok)
{
    uint8_t reg = 0x0F, sr = 0;
    bus_status_t st = bus_i2c_write_read(I2C_ADDR_DS3231_RTC, &reg, 1, &sr, 1);
    if (st != BUS_OK) return st;
    if (vbat_ok) *vbat_ok = ((sr & 0x80u) == 0); /* OSF=0 means VBAT kept oscillator running */
    uint8_t ctl[2] = { 0x0E, 0x1C }; /* EOSC=0, INTCN=1 */
    return bus_i2c_write(I2C_ADDR_DS3231_RTC, ctl, 2);
}

bus_status_t ds3231_read_time(uint16_t *year, uint8_t *month, uint8_t *day,
                              uint8_t *hour, uint8_t *min, uint8_t *sec, bool *vbat_ok)
{
    uint8_t reg = 0x00, d[7];
    bus_status_t st = bus_i2c_write_read(I2C_ADDR_DS3231_RTC, &reg, 1, d, 7);
    if (st != BUS_OK) return st;
    uint8_t sreg = 0x0F, sr = 0;
    st = bus_i2c_write_read(I2C_ADDR_DS3231_RTC, &sreg, 1, &sr, 1);
    if (st != BUS_OK) return st;
    if (sec)     *sec = from_bcd(d[0] & 0x7Fu);
    if (min)     *min = from_bcd(d[1] & 0x7Fu);
    if (hour)    *hour = from_bcd(d[2] & 0x3Fu);
    if (day)     *day = from_bcd(d[4] & 0x3Fu);
    if (month)   *month = from_bcd(d[5] & 0x1Fu);
    if (year)    *year = (uint16_t)(2000u + from_bcd(d[6]));
    if (vbat_ok) *vbat_ok = ((sr & 0x80u) == 0);
    return BUS_OK;
}

bus_status_t ds3231_set_time(uint16_t year, uint8_t month, uint8_t day,
                             uint8_t hour, uint8_t min, uint8_t sec)
{
    uint8_t yr = (year >= 2000u) ? (uint8_t)((year - 2000u) % 100u) : (uint8_t)(year % 100u);
    uint8_t buf[8] = {
        0x00,
        to_bcd_u8(sec % 60u),
        to_bcd_u8(min % 60u),
        to_bcd_u8(hour % 24u),
        1,
        to_bcd_u8(day >= 1u && day <= 31u ? day : 1u),
        to_bcd_u8(month >= 1u && month <= 12u ? month : 1u),
        to_bcd_u8(yr),
    };
    return bus_i2c_write(I2C_ADDR_DS3231_RTC, buf, sizeof(buf));
}

/* ================================================================== */
/* SHT40 Humidity & Temperature Sensor (I2C 0x44, CRC-8)               */
/* ================================================================== */

static uint8_t drv_sht40_crc8(const uint8_t *d, size_t n)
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

bus_status_t sht40_read_serial(uint32_t *serial)
{
    uint8_t cmd = 0x89, d[6];
    bus_status_t st = bus_i2c_write(I2C_ADDR_SHT40_HUM, &cmd, 1);
    if (st != BUS_OK) return st;
    st = bus_i2c_read(I2C_ADDR_SHT40_HUM, d, 6);
    if (st != BUS_OK) return st;
    if (drv_sht40_crc8(d, 2) != d[2] || drv_sht40_crc8(d + 3, 2) != d[5]) return BUS_ERR;
    if (serial) {
        *serial = ((uint32_t)d[0] << 24) | ((uint32_t)d[1] << 16) |
                  ((uint32_t)d[3] << 8) | (uint32_t)d[4];
    }
    return BUS_OK;
}

bus_status_t sht40_read(int32_t *temp_centi_c, uint16_t *rh_centi_pct)
{
    uint8_t cmd = 0xFD, d[6]; /* High precision measurement */
    bus_status_t st = bus_i2c_write(I2C_ADDR_SHT40_HUM, &cmd, 1);
    if (st != BUS_OK) return st;
    st = bus_i2c_read(I2C_ADDR_SHT40_HUM, d, 6);
    if (st != BUS_OK) return st;
    if (drv_sht40_crc8(d, 2) != d[2] || drv_sht40_crc8(d + 3, 2) != d[5]) return BUS_ERR;
    uint32_t t_raw = ((uint32_t)d[0] << 8) | d[1];
    uint32_t rh_raw = ((uint32_t)d[3] << 8) | d[4];
    int32_t tc = (int32_t)((t_raw * 17500u + 32767u) / 65535u) - 4500;
    int32_t rh = (int32_t)((rh_raw * 12500u + 32767u) / 65535u) - 600;
    if (rh < 0) rh = 0;
    if (rh > 10000) rh = 10000;
    if (temp_centi_c) *temp_centi_c = tc;
    if (rh_centi_pct) *rh_centi_pct = (uint16_t)rh;
    return BUS_OK;
}

/* ================================================================== */
/* DRV2605L Haptic / Vibration Driver (I2C 0x5A)                       */
/* ================================================================== */

bus_status_t drv2605_init(uint8_t *status)
{
    uint8_t reg = 0x00, sr = 0;
    bus_status_t st = bus_i2c_write_read(I2C_ADDR_DRV2605L, &reg, 1, &sr, 1);
    if (st != BUS_OK) return st;
    if (status) *status = sr;
    if (((sr >> 5) & 0x07u) != 7u) return BUS_ERR; /* DRV2605L ID = 7 */
    uint8_t mode[2] = { 0x01, 0x00 }; /* out of standby, internal trigger */
    st = bus_i2c_write(I2C_ADDR_DRV2605L, mode, 2);
    if (st != BUS_OK) return st;
    uint8_t lib[2] = { 0x03, 0x06 }; /* LRA library */
    return bus_i2c_write(I2C_ADDR_DRV2605L, lib, 2);
}

bus_status_t drv2605_play_effect(uint8_t effect_id)
{
    uint8_t seq[3] = { 0x04, effect_id, 0x00 }; /* WAVESEQ1=effect, WAVESEQ2=stop */
    bus_status_t st = bus_i2c_write(I2C_ADDR_DRV2605L, seq, 3);
    if (st != BUS_OK) return st;
    uint8_t go[2] = { 0x0C, 0x01 };
    return bus_i2c_write(I2C_ADDR_DRV2605L, go, 2);
}
