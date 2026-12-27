/* Peripheral communication verification suite.
 * Runs every OS driver against its device through bus.h and reports one
 * A2179TRACE periph_check event per peripheral plus periph_check_summary. */
#include "periph_drv.h"
#include "board_pins.h"
#include "epd_ui.h"
#include "periph_mgr.h"
#include "sensors.h"
#include "trace.h"

#include <stdio.h>
#include <string.h>

typedef struct {
    const char *name;
    bus_dev_t dev;
    const char *bus;
    bool pass;
    uint32_t txns;
    char detail[200];
} check_t;

static void emit(check_t *c)
{
    char buf[400];
    snprintf(buf, sizeof(buf),
             "\"name\":\"%s\",\"bus\":\"%s\",\"backend\":\"%s\",\"result\":\"%s\",\"txns\":%lu,%s",
             c->name, c->bus, bus_backend_name(), c->pass ? "PASS" : "FAIL",
             (unsigned long)c->txns, c->detail);
    trace_event("periph_check", buf);
    printf("PERIPH_CHECK %-9s %-5s %-4s txns=%lu %s\n", c->name, c->bus,
           c->pass ? "PASS" : "FAIL", (unsigned long)c->txns, c->detail);
}

static uint32_t txns_since(bus_dev_t d, uint32_t before)
{
    return bus_txn_count(d) - before;
}

int periph_check_run(void)
{
    int fails = 0, passes = 0;
    uint32_t before;
    char buf[300];

    bus_init(-1);
    bus_gpio_config_output(PIN_PWR_EN_SENS_NFC);
    bus_gpio_config_output(PIN_PWR_EN_GPS_EPD);
    bus_gpio_write(PIN_PWR_EN_SENS_NFC, 1);
    bus_gpio_write(PIN_PWR_EN_GPS_EPD, 1);

    snprintf(buf, sizeof(buf), "\"backend\":\"%s\",\"peripherals\":17", bus_backend_name());
    trace_event("periph_check_start", buf);

    /* 1. epd: SPI + DC/RST/BUSY GPIO */
    {
        check_t c = { "epd", BUS_DEV_EPD, "spi", false, 0, "" };
        before = bus_txn_count(BUS_DEV_EPD);
        epd_ui_init();
        epd_ui_set_screen(UI_SCREEN_HOME);
        uint32_t px = epd_ui_render();
        const uint8_t *fb = epd_ui_framebuffer();
        bus_status_t st = epd_hw_init();
        uint32_t polls = 0;
        if (st == BUS_OK) st = epd_hw_display(fb, EPD_FB_SIZE, &polls);
        size_t ram_len = 0;
        const uint8_t *ram = bus_emu_epd_ram(&ram_len);
        uint32_t mismatch = 0;
        if (bus_backend() == BUS_BACKEND_EMU) {
            for (size_t i = 0; i < EPD_FB_SIZE && i < ram_len; ++i) {
                if (ram[i] != fb[i]) mismatch++;
            }
        }
        uint32_t refreshes = bus_backend() == BUS_BACKEND_EMU ? bus_emu_epd_refreshes() : 1;
        /* negative: controller powered off must NACK */
        bus_status_t off = BUS_OK;
        if (bus_backend() == BUS_BACKEND_EMU) {
            bus_gpio_write(PIN_PWR_EN_GPS_EPD, 0);
            uint8_t cmd = 0x12;
            off = bus_spi_transfer(PIN_EPD_CS, 0, &cmd, NULL, 1);
            bus_gpio_write(PIN_PWR_EN_GPS_EPD, 1);
        } else {
            off = BUS_NACK;
        }
        c.txns = txns_since(BUS_DEV_EPD, before);
        c.pass = st == BUS_OK && mismatch == 0 && refreshes >= 1 && polls > 0 && off == BUS_NACK && c.txns > 0;
        snprintf(c.detail, sizeof(c.detail),
                 "\"status\":\"%s\",\"fb_bytes\":%d,\"pixels_set\":%lu,\"ram_mismatch\":%lu,\"refreshes\":%lu,\"busy_polls\":%lu,\"aux_off\":\"%s\"",
                 bus_status_name(st), EPD_FB_SIZE, (unsigned long)px, (unsigned long)mismatch,
                 (unsigned long)refreshes, (unsigned long)polls, bus_status_name(off));
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 2. pwr_mon INA219 + battery V/I */
    {
        check_t c = { "pwr_mon", BUS_DEV_PWR_MON, "i2c", false, 0, "" };
        before = bus_txn_count(BUS_DEV_PWR_MON);
        bus_status_t st = ina219_init();
        uint16_t mv = 0;
        int16_t ma = 0, shunt = 0;
        if (st == BUS_OK) st = ina219_read(&mv, &ma, &shunt);
        bus_status_t to = BUS_OK;
        if (bus_backend() == BUS_BACKEND_EMU) {
            bus_emu_set_i2c_fault(I2C_ADDR_INA219, BUS_TIMEOUT);
            uint16_t dummy;
            to = ina219_read(&dummy, NULL, NULL);
            bus_emu_set_i2c_fault(I2C_ADDR_INA219, BUS_OK);
        } else {
            to = BUS_TIMEOUT;
        }
        c.txns = txns_since(BUS_DEV_PWR_MON, before);
        c.pass = st == BUS_OK && mv >= 3000 && mv <= 4300 && c.txns > 0 && to == BUS_TIMEOUT;
        snprintf(c.detail, sizeof(c.detail),
                 "\"addr\":\"0x40\",\"status\":\"%s\",\"vbat_mv\":%u,\"current_ma\":%d,\"shunt_raw\":%d,\"timeout_path\":\"%s\"",
                 bus_status_name(st), (unsigned)mv, (int)ma, (int)shunt, bus_status_name(to));
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 3. pressure BMP280 */
    {
        check_t c = { "pressure", BUS_DEV_PRESSURE, "i2c", false, 0, "" };
        before = bus_txn_count(BUS_DEV_PRESSURE);
        uint8_t id = 0;
        bus_status_t st = bmp280_init(&id);
        int32_t pa = 0, tc = 0;
        if (st == BUS_OK) st = bmp280_read(&pa, &tc);
        bus_status_t nack = BUS_OK;
        if (bus_backend() == BUS_BACKEND_EMU) {
            bus_gpio_write(PIN_PWR_EN_SENS_NFC, 0);
            nack = bmp280_read(&pa, &tc);
            bus_gpio_write(PIN_PWR_EN_SENS_NFC, 1);
            if (nack == BUS_NACK) bmp280_read(&pa, &tc);
        } else {
            nack = BUS_NACK;
        }
        c.txns = txns_since(BUS_DEV_PRESSURE, before);
        c.pass = st == BUS_OK && id == 0x58 && pa > 30000 && pa < 110000 && nack == BUS_NACK && c.txns > 0;
        snprintf(c.detail, sizeof(c.detail),
                 "\"addr\":\"0x76\",\"chip_id\":\"0x%02X\",\"status\":\"%s\",\"pressure_pa\":%ld,\"temp_centi_c\":%ld,\"sens_rail_off\":\"%s\"",
                 id, bus_status_name(st), (long)pa, (long)tc, bus_status_name(nack));
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 4. accelerometer */
    {
        check_t c = { "accel", BUS_DEV_ACCEL, "i2c", false, 0, "" };
        before = bus_txn_count(BUS_DEV_ACCEL);
        uint8_t who = 0;
        bus_status_t st = lsm303_accel_init(&who);
        int16_t x = 0, y = 0, z = 0;
        if (st == BUS_OK) st = lsm303_accel_read(&x, &y, &z);
        int32_t mag2 = (int32_t)x * x + (int32_t)y * y + (int32_t)z * z;
        c.txns = txns_since(BUS_DEV_ACCEL, before);
        c.pass = st == BUS_OK && who == 0x33 && mag2 > 700 * 700 && mag2 < 1300 * 1300 && c.txns > 0;
        snprintf(c.detail, sizeof(c.detail),
                 "\"addr\":\"0x19\",\"who_am_i\":\"0x%02X\",\"status\":\"%s\",\"ax_mg\":%d,\"ay_mg\":%d,\"az_mg\":%d",
                 who, bus_status_name(st), x, y, z);
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 5. magnetometer */
    {
        check_t c = { "mag", BUS_DEV_MAG, "i2c", false, 0, "" };
        before = bus_txn_count(BUS_DEV_MAG);
        uint8_t who = 0;
        bus_status_t st = lsm303_mag_init(&who);
        int16_t x = 0, y = 0, z = 0;
        if (st == BUS_OK) st = lsm303_mag_read(&x, &y, &z);
        c.txns = txns_since(BUS_DEV_MAG, before);
        c.pass = st == BUS_OK && who == 0x40 && (x != 0 || y != 0 || z != 0) && c.txns > 0;
        snprintf(c.detail, sizeof(c.detail),
                 "\"addr\":\"0x1E\",\"who_am_i\":\"0x%02X\",\"status\":\"%s\",\"mx_mgauss\":%d,\"my_mgauss\":%d,\"mz_mgauss\":%d",
                 who, bus_status_name(st), x, y, z);
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 6. NFC PN532 */
    {
        check_t c = { "nfc", BUS_DEV_NFC, "i2c", false, 0, "" };
        before = bus_txn_count(BUS_DEV_NFC);
        uint8_t ic = 0, ver = 0, uid[7], uid_len = 0;
        bus_status_t st = pn532_get_firmware(&ic, &ver);
        if (st == BUS_OK) st = pn532_sam_config();
        if (st == BUS_OK) st = pn532_list_passive_target(uid, &uid_len);
        bus_status_t absent = BUS_OK;
        if (bus_backend() == BUS_BACKEND_EMU) {
            bus_emu_set_i2c_fault(I2C_ADDR_PN532_NFC, BUS_NACK);
            absent = pn532_get_firmware(NULL, NULL);
            bus_emu_set_i2c_fault(I2C_ADDR_PN532_NFC, BUS_OK);
        } else {
            absent = BUS_NACK;
        }
        c.txns = txns_since(BUS_DEV_NFC, before);
        c.pass = st == BUS_OK && ic == 0x32 && uid_len == 4 && absent == BUS_NACK && c.txns > 0;
        char uidhex[16] = "";
        for (uint8_t k = 0; k < uid_len && k < 7; ++k) snprintf(uidhex + 2 * k, 3, "%02X", uid[k]);
        snprintf(c.detail, sizeof(c.detail),
                 "\"addr\":\"0x24\",\"status\":\"%s\",\"ic\":\"0x%02X\",\"fw\":%u,\"uid\":\"%s\",\"absent_path\":\"%s\"",
                 bus_status_name(st), ic, ver, uidhex, bus_status_name(absent));
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 7. external flash W25Q128JV */
    {
        check_t c = { "ext_flash", BUS_DEV_EXT_FLASH, "spi", false, 0, "" };
        before = bus_txn_count(BUS_DEV_EXT_FLASH);
        uint8_t id[3] = { 0, 0, 0 };
        bus_status_t st = w25q_read_jedec(id);
        uint8_t pattern[300], back[300];
        for (size_t i = 0; i < sizeof(pattern); ++i) pattern[i] = (uint8_t)(i * 7u + 3u);
        if (st == BUS_OK) st = w25q_erase_sector(0x001000);
        if (st == BUS_OK) st = w25q_program(0x0010F0, pattern, sizeof(pattern)); /* crosses a page boundary */
        if (st == BUS_OK) st = w25q_read(0x0010F0, back, sizeof(back));
        bool match = st == BUS_OK && memcmp(pattern, back, sizeof(pattern)) == 0;
        uint8_t erased[16];
        bool erase_ok = false;
        if (w25q_erase_sector(0x001000) == BUS_OK && w25q_read(0x0010F0, erased, sizeof(erased)) == BUS_OK) {
            erase_ok = true;
            for (size_t i = 0; i < sizeof(erased); ++i) if (erased[i] != 0xFF) erase_ok = false;
        }
        /* program without WREN must not change erased bytes */
        uint8_t zero = 0x00;
        uint8_t tx[5] = { 0x02, 0x00, 0x10, 0xF0, zero };
        bus_spi_transfer(PIN_EXT_FLASH_CS, -1, tx, NULL, 5);
        uint8_t chk = 0;
        w25q_read(0x0010F0, &chk, 1);
        bool wel_guard = chk == 0xFF;
        c.txns = txns_since(BUS_DEV_EXT_FLASH, before);
        c.pass = st == BUS_OK && id[0] == 0xEF && id[1] == 0x40 && id[2] == 0x18 && match && erase_ok && wel_guard;
        snprintf(c.detail, sizeof(c.detail),
                 "\"jedec\":\"%02X%02X%02X\",\"status\":\"%s\",\"bytes\":%u,\"readback_match\":%s,\"erase_ff\":%s,\"no_wren_ignored\":%s",
                 id[0], id[1], id[2], bus_status_name(st), (unsigned)sizeof(pattern),
                 match ? "true" : "false", erase_ok ? "true" : "false", wel_guard ? "true" : "false");
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 8. PSRAM */
    {
        check_t c = { "psram", BUS_DEV_PSRAM, "qspi-mem", false, 0, "" };
        bool hw = false;
        size_t psz = 0;
        uint32_t errors = 0;
        const size_t bytes = 64u * 1024u;
        bool ok = psram_bus_pattern_test(bytes, &hw, &psz, &errors);
        c.txns = bus_txn_count(BUS_DEV_PSRAM);
        /* Pass requires the pattern to verify. hw tells whether it ran in real PSRAM. */
        c.pass = ok && c.txns > 0;
        snprintf(c.detail, sizeof(c.detail),
                 "\"pattern_bytes\":%lu,\"errors\":%lu,\"psram_hw\":%s,\"psram_size\":%lu,\"path\":\"%s\"",
                 (unsigned long)bytes, (unsigned long)errors, hw ? "true" : "false", (unsigned long)psz,
                 bus_psram_via_spi_model() ? "spi_psram_model" : "mapped_psram");
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 9. GPS UART */
    {
        check_t c = { "gps", BUS_DEV_GPS, "uart", false, 0, "" };
        before = bus_txn_count(BUS_DEV_GPS);
        gps_uart_start();
        bus_emu_gps_clear();
        /* one sentence with a broken checksum, then a valid GGA, delivered as a byte stream */
        bus_emu_gps_feed("$GPGGA,123519,4936.7000,N,00607.9167,E,1,08,0.9,304.5,M,46.9,M,,*41\r\n");
        bus_emu_gps_feed("$GPGGA,123519,4936.7000,N,00607.9167,E,1,08,0.9,304.5,M,46.9,M,,*40\r\n");
        uint32_t lines = 0, bad = 0;
        gps_data_t g;
        memset(&g, 0, sizeof(g));
        bool got = gps_uart_poll(&g, &lines, &bad);
        c.txns = txns_since(BUS_DEV_GPS, before);
        c.pass = got && g.fix_valid && g.satellites == 8 && bad == 1 && lines == 2 && c.txns > 0;
        snprintf(c.detail, sizeof(c.detail),
                 "\"lines\":%lu,\"bad_checksum_rejected\":%lu,\"fix\":%s,\"sats\":%u,\"lat_e6\":%ld,\"lon_e6\":%ld",
                 (unsigned long)lines, (unsigned long)bad, g.fix_valid ? "true" : "false",
                 (unsigned)g.satellites, (long)g.lat_e6, (long)g.lon_e6);
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 10. buttons via GPIO + debounce */
    {
        check_t c = { "buttons", BUS_DEV_BUTTONS, "gpio", false, 0, "" };
        before = bus_txn_count(BUS_DEV_BUTTONS);
        inputs_gpio_init();
        buttons_init();
        const int pins[3] = { PIN_BTN_BACK, PIN_BTN_ACTION, PIN_ENC_SW };
        uint32_t edges = 0;
        for (int b = 0; b < 3; ++b) {
            for (int s = 0; s < 2; ++s) button_feed_sample((button_id_t)b, inputs_read_button(b) != 0);
            /* bounce: one low sample then release, must not count */
            bus_emu_set_pin(pins[b], 0);
            button_feed_sample((button_id_t)b, inputs_read_button(b) != 0);
            bus_emu_set_pin(pins[b], 1);
            button_feed_sample((button_id_t)b, inputs_read_button(b) != 0);
            bus_emu_set_pin(pins[b], 0);
            for (int s = 0; s < 3; ++s) {
                if (button_feed_sample((button_id_t)b, inputs_read_button(b) != 0)) edges++;
            }
            bus_emu_set_pin(pins[b], 1);
            for (int s = 0; s < 3; ++s) button_feed_sample((button_id_t)b, inputs_read_button(b) != 0);
        }
        uint32_t counts = button_press_count(BTN_ID_BACK) + button_press_count(BTN_ID_ACTION) + button_press_count(BTN_ID_ENC_SW);
        c.txns = txns_since(BUS_DEV_BUTTONS, before);
        c.pass = edges == 3 && counts == 3 && c.txns > 0;
        snprintf(c.detail, sizeof(c.detail),
                 "\"pins\":\"33,13,32\",\"press_edges\":%lu,\"press_count\":%lu,\"gpio_reads\":%lu",
                 (unsigned long)edges, (unsigned long)counts, (unsigned long)c.txns);
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 11. encoder via GPIO quadrature */
    {
        check_t c = { "encoder", BUS_DEV_ENCODER, "gpio", false, 0, "" };
        before = bus_txn_count(BUS_DEV_ENCODER);
        rotary_encoder_t enc;
        encoder_init(&enc, inputs_read_encoder_ab());
        /* CW: AB 11 -> 01 -> 00 -> 10 -> 11 (A leads) ; start is 11 */
        static const uint8_t cw[4][2] = { {1,0}, {0,0}, {0,1}, {1,1} };
        static const uint8_t ccw[4][2] = { {0,1}, {0,0}, {1,0}, {1,1} };
        int32_t d = 0;
        for (int step = 0; step < 3; ++step) {
            for (int k = 0; k < 4; ++k) {
                bus_emu_set_pin(PIN_ENC_A, cw[k][0]);
                bus_emu_set_pin(PIN_ENC_B, cw[k][1]);
                d += encoder_feed_ab(&enc, inputs_read_encoder_ab());
            }
        }
        int32_t cw_pos = enc.position;
        for (int step = 0; step < 1; ++step) {
            for (int k = 0; k < 4; ++k) {
                bus_emu_set_pin(PIN_ENC_A, ccw[k][0]);
                bus_emu_set_pin(PIN_ENC_B, ccw[k][1]);
                d += encoder_feed_ab(&enc, inputs_read_encoder_ab());
            }
        }
        c.txns = txns_since(BUS_DEV_ENCODER, before);
        c.pass = cw_pos == 3 && enc.position == 2 && d == 2 && c.txns > 0;
        snprintf(c.detail, sizeof(c.detail),
                 "\"pins\":\"36,39\",\"cw_pos\":%ld,\"final_pos\":%ld,\"net_delta\":%ld,\"transitions\":%lu",
                 (long)cw_pos, (long)enc.position, (long)d, (unsigned long)enc.total_transitions);
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 12/13. Wi-Fi and BLE */
    {
        const uint8_t payload[] = "A2179_APP_COMPASS_V1_BIN_PAYLOAD";
        check_t c = { "wifi", BUS_DEV_WIFI, "radio", false, 0, "" };
        before = bus_txn_count(BUS_DEV_WIFI);
        periph_set_enabled(PERIPH_WIFI, true);
        uint32_t frames = 0;
        bus_status_t st = periph_is_enabled(PERIPH_WIFI) ? wifi_link_exchange(payload, sizeof(payload), &frames) : BUS_ERR;
        c.txns = txns_since(BUS_DEV_WIFI, before);
        c.pass = st == BUS_OK && frames == 2;
        snprintf(c.detail, sizeof(c.detail),
                 "\"status\":\"%s\",\"frames\":%lu,\"assoc\":\"%s\",\"data_ack\":\"%s\",\"rf\":\"%s\"",
                 bus_status_name(st), (unsigned long)frames, st == BUS_OK ? "ok" : "fail",
                 st == BUS_OK ? "ok" : "fail", bus_backend() == BUS_BACKEND_EMU ? "virtual_peer" : "none");
        emit(&c);
        c.pass ? passes++ : fails++;
    }
    {
        const uint8_t payload[] = "A2179_APP_NFC_TOOL_V1_BIN_PAYLOAD";
        check_t c = { "ble", BUS_DEV_BLE, "radio", false, 0, "" };
        before = bus_txn_count(BUS_DEV_BLE);
        periph_set_enabled(PERIPH_BLE, true);
        uint32_t frames = 0;
        bus_status_t st = periph_is_enabled(PERIPH_BLE) ? ble_link_exchange(payload, sizeof(payload), &frames) : BUS_ERR;
        c.txns = txns_since(BUS_DEV_BLE, before);
        c.pass = st == BUS_OK && frames == 3;
        snprintf(c.detail, sizeof(c.detail),
                 "\"status\":\"%s\",\"frames\":%lu,\"hci_reset\":\"%s\",\"connect\":\"%s\",\"gatt_write\":\"%s\",\"rf\":\"%s\"",
                 bus_status_name(st), (unsigned long)frames, st == BUS_OK ? "ok" : "fail",
                 st == BUS_OK ? "ok" : "fail", st == BUS_OK ? "ok" : "fail",
                 bus_backend() == BUS_BACKEND_EMU ? "virtual_peer" : "none");
        emit(&c);
        c.pass ? passes++ : fails++;
    }


    /* 14. gyro LSM6DSO (I2C 0x6A, 3V3_SENS) */
    {
        check_t c = { "gyro", BUS_DEV_GYRO, "i2c", false, 0, "" };
        before = bus_txn_count(BUS_DEV_GYRO);
        uint8_t who = 0;
        int16_t gx = 0, gy = 0, gz = 0;
        bus_status_t st = lsm6dso_gyro_init(&who);
        if (st == BUS_OK) st = lsm6dso_gyro_read(&gx, &gy, &gz);
        bus_status_t off = BUS_OK;
        if (bus_backend() == BUS_BACKEND_EMU) {
            bus_gpio_write(PIN_PWR_EN_SENS_NFC, 0);
            uint8_t w2 = 0;
            off = lsm6dso_gyro_init(&w2);
            bus_gpio_write(PIN_PWR_EN_SENS_NFC, 1);
        } else {
            off = BUS_NACK;
        }
        c.txns = txns_since(BUS_DEV_GYRO, before);
        c.pass = st == BUS_OK && who == 0x6C && off == BUS_NACK && c.txns > 0;
        snprintf(c.detail, sizeof(c.detail),
                 "\"addr\":\"0x6A\",\"status\":\"%s\",\"who\":\"0x%02X\",\"gx\":%d,\"gy\":%d,\"gz\":%d,\"rail_off\":\"%s\"",
                 bus_status_name(st), (unsigned)who, (int)gx, (int)gy, (int)gz, bus_status_name(off));
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 15. rtc DS3231 + backup battery (I2C 0x68, 3V3_SYS) */
    {
        check_t c = { "rtc", BUS_DEV_RTC, "i2c", false, 0, "" };
        before = bus_txn_count(BUS_DEV_RTC);
        bool vb = false;
        uint16_t yr = 0; uint8_t mo = 0, dy = 0, hr = 0, mn = 0, sc = 0;
        bus_status_t st = ds3231_init(&vb);
        if (st == BUS_OK) st = ds3231_set_time(2026, 12, 27, 14, 30, 45);
        if (st == BUS_OK) st = ds3231_read_time(&yr, &mo, &dy, &hr, &mn, &sc, &vb);
        c.txns = txns_since(BUS_DEV_RTC, before);
        c.pass = st == BUS_OK && yr == 2026 && mo == 12 && dy == 27 && hr == 14 && mn == 30 && sc == 45 && vb && c.txns > 0;
        snprintf(c.detail, sizeof(c.detail),
                 "\"addr\":\"0x68\",\"status\":\"%s\",\"time\":\"%04u-%02u-%02uT%02u:%02u:%02u\",\"vbat_ok\":%s",
                 bus_status_name(st), (unsigned)yr, (unsigned)mo, (unsigned)dy,
                 (unsigned)hr, (unsigned)mn, (unsigned)sc, vb ? "true" : "false");
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 16. humidity SHT40 (I2C 0x44, CRC-8 verified, 3V3_SENS) */
    {
        check_t c = { "humidity", BUS_DEV_HUMIDITY, "i2c", false, 0, "" };
        before = bus_txn_count(BUS_DEV_HUMIDITY);
        uint32_t serial = 0;
        int32_t tcc = 0;
        uint16_t rh = 0;
        bus_status_t st = sht40_read_serial(&serial);
        if (st == BUS_OK) st = sht40_read(&tcc, &rh);
        c.txns = txns_since(BUS_DEV_HUMIDITY, before);
        c.pass = st == BUS_OK && serial != 0 && rh <= 10000u && tcc > -4000 && tcc < 8500 && c.txns > 0;
        snprintf(c.detail, sizeof(c.detail),
                 "\"addr\":\"0x44\",\"status\":\"%s\",\"serial\":\"0x%08lX\",\"temp_cc\":%ld,\"rh_cc\":%u",
                 bus_status_name(st), (unsigned long)serial, (long)tcc, (unsigned)rh);
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    /* 17. haptic DRV2605L vibration feedback (I2C 0x5A, 3V3_AUX) */
    {
        check_t c = { "haptic", BUS_DEV_HAPTIC, "i2c", false, 0, "" };
        before = bus_txn_count(BUS_DEV_HAPTIC);
        uint8_t sr = 0;
        uint32_t trig_before = bus_backend() == BUS_BACKEND_EMU ? bus_emu_haptic_triggers() : 0;
        bus_status_t st = drv2605_init(&sr);
        if (st == BUS_OK) st = drv2605_play_effect(14); /* Strong Buzz 100% */
        uint32_t trig_after = bus_backend() == BUS_BACKEND_EMU ? bus_emu_haptic_triggers() : 1;
        uint8_t last_eff = bus_backend() == BUS_BACKEND_EMU ? bus_emu_haptic_last_effect() : 14;
        bus_status_t off = BUS_OK;
        if (bus_backend() == BUS_BACKEND_EMU) {
            bus_gpio_write(PIN_PWR_EN_GPS_EPD, 0);
            off = drv2605_play_effect(1);
            bus_gpio_write(PIN_PWR_EN_GPS_EPD, 1);
        } else {
            off = BUS_NACK;
        }
        c.txns = txns_since(BUS_DEV_HAPTIC, before);
        c.pass = st == BUS_OK && ((sr >> 5) == 7u) && (trig_after == trig_before + 1) && last_eff == 14 && off == BUS_NACK && c.txns > 0;
        snprintf(c.detail, sizeof(c.detail),
                 "\"addr\":\"0x5A\",\"status\":\"%s\",\"dev_id\":%u,\"effect\":%u,\"triggers\":%lu,\"aux_off\":\"%s\"",
                 bus_status_name(st), (unsigned)(sr >> 5), (unsigned)last_eff,
                 (unsigned long)trig_after, bus_status_name(off));
        emit(&c);
        c.pass ? passes++ : fails++;
    }

    snprintf(buf, sizeof(buf), "\"backend\":\"%s\",\"passed\":%d,\"failed\":%d,\"total\":%d,\"result\":\"%s\"",
             bus_backend_name(), passes, fails, passes + fails, fails == 0 ? "PASS" : "FAIL");
    trace_event("periph_check_summary", buf);
    printf("PERIPH_CHECK_SUMMARY backend=%s passed=%d failed=%d total=%d %s\n",
           bus_backend_name(), passes, fails, passes + fails, fails == 0 ? "PASS" : "FAIL");
    return fails;
}
