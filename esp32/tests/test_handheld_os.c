#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "app_dl.h"
#include "epd_ui.h"
#include "ota_mgr.h"
#include "periph_mgr.h"
#include "power_mgr.h"
#include "sensors.h"
#include "sha256_util.h"
#include "trace.h"
#include "web_screen.h"

static void test_sha256_vectors(void)
{
    char hex[65];
    sha256_hex((const uint8_t *)"abc", 3, hex);
    assert(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);
    sha256_hex((const uint8_t *)"", 0, hex);
    assert(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);
    printf("[PASS] test_sha256_vectors\n");
}

static void test_periph_manager_and_rails(void)
{
    periph_mgr_init();
    assert(periph_enabled_count() == 15); /* Wi-Fi & BLE off by default */
    assert(periph_rail_is_powered(RAIL_SYS));
    assert(periph_rail_is_powered(RAIL_SENS_NFC));
    assert(periph_rail_is_powered(RAIL_GPS_EPD));
    assert(!periph_rail_is_powered(RAIL_RADIO));

    uint32_t draw_before = periph_total_draw_ma();
    assert(periph_set_enabled(PERIPH_WIFI, true));
    assert(periph_rail_is_powered(RAIL_RADIO));
    assert(periph_total_draw_ma() == draw_before + 80);

    /* Disabling all RAIL_SENS_NFC peripherals must gate off 3V3_SENS */
    assert(periph_set_enabled(PERIPH_PRESSURE, false));
    assert(periph_set_enabled(PERIPH_ACCEL, false));
    assert(periph_set_enabled(PERIPH_MAG, false));
    assert(periph_set_enabled(PERIPH_GYRO, false));
    assert(periph_set_enabled(PERIPH_HUMIDITY, false));
    assert(periph_rail_is_powered(RAIL_SENS_NFC)); /* NFC still on */
    assert(periph_set_enabled(PERIPH_NFC, false));
    assert(!periph_rail_is_powered(RAIL_SENS_NFC));

    /* Re-enabling one restores the rail */
    assert(periph_set_enabled(PERIPH_PRESSURE, true));
    assert(periph_rail_is_powered(RAIL_SENS_NFC));

    periph_id_t found;
    assert(periph_find_by_name("gps", &found) && found == PERIPH_GPS);
    assert(!periph_find_by_name("nonexistent", &found));
    printf("[PASS] test_periph_manager_and_rails\n");
}

static void test_power_saving_modes(void)
{
    periph_mgr_init();
    power_mgr_init();
    periph_set_enabled(PERIPH_WIFI, true);
    periph_set_enabled(PERIPH_BLE, true);

    power_telemetry_t act, low, slp, restored;
    power_mgr_sample(&act);
    assert(act.mode == PWR_MODE_ACTIVE);
    assert(act.voltage_mv == 3980);
    assert(act.soc_pct > 70 && act.soc_pct < 85);

    assert(power_mgr_set_mode(PWR_MODE_LOW_POWER));
    assert(!periph_is_enabled(PERIPH_WIFI));
    assert(!periph_is_enabled(PERIPH_BLE));
    assert(!periph_is_enabled(PERIPH_GPS));
    assert(!periph_is_enabled(PERIPH_NFC));
    power_mgr_sample(&low);
    assert(low.current_ma < act.current_ma);

    assert(power_mgr_set_mode(PWR_MODE_DEEP_SLEEP));
    assert(!periph_rail_is_powered(RAIL_SENS_NFC));
    assert(!periph_rail_is_powered(RAIL_GPS_EPD));
    power_mgr_sample(&slp);
    assert(slp.current_ma == 2);

    /* Wake back to ACTIVE restores prior peripheral state */
    assert(power_mgr_set_mode(PWR_MODE_ACTIVE));
    assert(periph_is_enabled(PERIPH_WIFI));
    assert(periph_is_enabled(PERIPH_GPS));
    power_mgr_sample(&restored);
    assert(restored.current_ma == act.current_ma);

    /* Charging state produces negative net current */
    power_mgr_set_sim_battery(4150, true);
    power_telemetry_t chg;
    power_mgr_sample(&chg);
    assert(chg.charging && chg.current_ma < 0);
    printf("[PASS] test_power_saving_modes\n");
}

static void test_sensors_storage_and_inputs(void)
{
    periph_mgr_init();
    sensors_init();

    pressure_data_t baro;
    accel_data_t acc;
    mag_data_t mag;
    nfc_data_t nfc;
    gps_data_t gps;
    assert(sensor_read_pressure(&baro) && baro.pressure_pa == 100653 /* BMP280 datasheet example raw values, read over I2C */);
    assert(sensor_read_accel(&acc) && acc.az_mg > 900);
    assert(sensor_read_mag(&mag) && mag.heading_deg < 360);
    assert(sensor_read_nfc(&nfc) && nfc.tag_present && nfc.uid_len == 4);
    assert(sensor_read_gps(&gps) && gps.fix_valid && gps.satellites == 8);

    /* Disabled peripheral must refuse reads */
    periph_set_enabled(PERIPH_NFC, false);
    assert(!sensor_read_nfc(&nfc));
    periph_set_enabled(PERIPH_NFC, true);

    /* Real NMEA-0183 checksum validation */
    gps_data_t parsed;
    assert(gps_parse_nmea_gga(
        "$GPGGA,123519,4936.7000,N,00607.9167,E,1,08,0.9,304.5,M,46.9,M,,*40", &parsed));
    assert(parsed.fix_valid && parsed.lat_e6 > 49600000 && parsed.lon_e6 > 6100000);
    assert(!gps_parse_nmea_gga(
        "$GPGGA,123519,4936.7000,N,00607.9167,E,1,08,0.9,304.5,M,46.9,M,,*FF", &parsed));

    /* External SPI flash erase/write/read */
    const uint8_t pattern[16] = "W25Q128JV_TEST!";
    uint8_t readback[16] = {0};
    assert(ext_flash_erase_sector(2));
    assert(ext_flash_write(2 * EXT_FLASH_SECTOR_SIZE, pattern, sizeof(pattern)));
    assert(ext_flash_read(2 * EXT_FLASH_SECTOR_SIZE, readback, sizeof(readback)));
    assert(memcmp(pattern, readback, sizeof(pattern)) == 0);

    /* PSRAM self-test */
    size_t psram_sz = 0;
    bool psram_hw = false;
    assert(psram_self_test(&psram_sz, &psram_hw) && psram_sz == 8u * 1024u * 1024u);

    /* Infinite-rotation rotary encoder (wrap-free multi-revolution) */
    rotary_encoder_t enc;
    encoder_init(&enc, 0);
    assert(encoder_step_cw(&enc, 100) == 100);
    assert(enc.position == 100);
    assert(encoder_step_ccw(&enc, 150) == -150);
    assert(enc.position == -50);

    /* Debounced buttons: single glitch ignored, 3 steady samples fire once */
    buttons_init();
    assert(!button_feed_sample(BTN_ID_ACTION, true));
    assert(!button_feed_sample(BTN_ID_ACTION, false)); /* bounce */
    assert(!button_feed_sample(BTN_ID_ACTION, true));
    assert(!button_feed_sample(BTN_ID_ACTION, true));
    assert(button_feed_sample(BTN_ID_ACTION, true));   /* 3rd steady -> pressed */
    assert(button_is_pressed(BTN_ID_ACTION));
    assert(button_press_count(BTN_ID_ACTION) == 1);
    printf("[PASS] test_sensors_storage_and_inputs\n");
}

static void test_epd_ui_and_navigation(void)
{
    periph_mgr_init();
    power_mgr_init();
    sensors_init();
    epd_ui_init();

    uint32_t px_home = epd_ui_render();
    assert(px_home > 500);
    assert(epd_ui_get_screen() == UI_SCREEN_HOME);

    /* Rotate + open PERIPHERALS screen, then toggle EPD off and verify blank render */
    epd_ui_on_encoder(1);
    assert(epd_ui_get_cursor() == 1);
    epd_ui_on_button(BTN_ID_ACTION);
    assert(epd_ui_get_screen() == UI_SCREEN_PERIPHERALS);
    assert(epd_ui_render() > 500);

    epd_ui_on_button(BTN_ID_BACK);
    assert(epd_ui_get_screen() == UI_SCREEN_HOME);

    /* Render every screen */
    for (int s = 0; s < UI_SCREEN_COUNT; ++s) {
        epd_ui_set_screen((ui_screen_t)s);
        assert(epd_ui_render() > 300);
    }
    assert(epd_ui_emit_trace_frame());

    /* Disabled EPD renders 0 pixels */
    periph_set_enabled(PERIPH_EPD, false);
    assert(epd_ui_render() == 0);
    printf("[PASS] test_epd_ui_and_navigation\n");
}

static void test_app_download_wifi_ble(void)
{
    periph_mgr_init();
    sensors_init();
    app_dl_init();

    const uint8_t bin1[] = "BINARY_PAYLOAD_WIFI_APP_001";
    app_manifest_t m1;
    memset(&m1, 0, sizeof(m1));
    snprintf(m1.app_id, sizeof(m1.app_id), "weather");
    snprintf(m1.version, sizeof(m1.version), "1.0.0");
    m1.size = (uint32_t)sizeof(bin1);
    m1.transport = APP_TRANSPORT_WIFI;
    sha256_hex(bin1, sizeof(bin1), m1.sha256_hex);

    /* Must fail while Wi-Fi is disabled */
    assert(!app_dl_install(&m1, bin1, sizeof(bin1)));

    /* Enable Wi-Fi, test corrupted SHA-256 rejection */
    periph_set_enabled(PERIPH_WIFI, true);
    m1.sha256_hex[0] = (m1.sha256_hex[0] == '0') ? '1' : '0';
    assert(!app_dl_install(&m1, bin1, sizeof(bin1)));

    /* Fix SHA-256 -> install succeeds and flash readback verifies */
    sha256_hex(bin1, sizeof(bin1), m1.sha256_hex);
    assert(app_dl_install(&m1, bin1, sizeof(bin1)));
    assert(app_dl_count() == 1);
    assert(app_dl_verify_stored(0));

    /* BLE download */
    periph_set_enabled(PERIPH_BLE, true);
    const uint8_t bin2[] = "BINARY_PAYLOAD_BLE_APP_002";
    app_manifest_t m2;
    memset(&m2, 0, sizeof(m2));
    snprintf(m2.app_id, sizeof(m2.app_id), "notes");
    snprintf(m2.version, sizeof(m2.version), "0.9.1");
    m2.size = (uint32_t)sizeof(bin2);
    m2.transport = APP_TRANSPORT_BLE;
    sha256_hex(bin2, sizeof(bin2), m2.sha256_hex);
    assert(app_dl_install(&m2, bin2, sizeof(bin2)));
    assert(app_dl_count() == 2);
    assert(app_dl_verify_stored(1));

    /* Launch verifies the stored image and remembers the running app */
    assert(app_dl_running() == -1);
    assert(app_dl_launch(1));
    assert(app_dl_running() == 1);
    assert(!app_dl_launch(7));
    assert(strcmp(app_dl_last_error(), "bad_index") == 0);
    periph_set_enabled(PERIPH_EXT_FLASH, false);
    assert(!app_dl_launch(0));
    assert(strcmp(app_dl_last_error(), "ext_flash_disabled") == 0);
    periph_set_enabled(PERIPH_EXT_FLASH, true);
    assert(app_dl_launch(0));
    assert(app_dl_running() == 0);
    printf("[PASS] test_app_download_wifi_ble\n");
}

static void test_ota_self_update_and_rollback(void)
{
    periph_mgr_init();
    ota_mgr_init("1.0.0");

    const uint8_t img[] = "HANDHELD_OS_1_2_0_FIRMWARE_IMAGE";
    char sha[65];
    sha256_hex(img, sizeof(img), sha);

    /* Reject when no radio enabled */
    assert(!ota_stage_update("1.2.0", img, sizeof(img), sha));

    periph_set_enabled(PERIPH_WIFI, true);
    /* Reject downgrade or same version */
    assert(!ota_stage_update("1.0.0", img, sizeof(img), sha));
    assert(!ota_stage_update("0.9.9", img, sizeof(img), sha));
    /* Reject bad SHA-256 */
    assert(!ota_stage_update("1.2.0", img, sizeof(img), "0000000000000000000000000000000000000000000000000000000000000000"));

    /* Stage valid 1.2.0 -> reboot to ota_1 -> fail health check -> rollback to ota_0 v1.0.0 */
    assert(ota_stage_update("1.2.0", img, sizeof(img), sha));
    assert(ota_mgr_status()->state == OTA_STATE_STAGED);
    assert(ota_simulate_reboot_to_staged());
    assert(ota_mgr_status()->active_slot == 1);
    assert(strcmp(ota_mgr_status()->running_version, "1.2.0") == 0);
    assert(ota_confirm_boot(false));
    assert(ota_mgr_status()->state == OTA_STATE_ROLLED_BACK);
    assert(ota_mgr_status()->active_slot == 0);
    assert(strcmp(ota_mgr_status()->running_version, "1.0.0") == 0);
    assert(ota_mgr_status()->rollback_count == 1);

    /* Stage valid 1.2.1 -> reboot -> confirm health OK */
    assert(ota_stage_update("1.2.1", img, sizeof(img), sha));
    assert(ota_simulate_reboot_to_staged());
    assert(ota_confirm_boot(true));
    assert(ota_mgr_status()->state == OTA_STATE_CONFIRMED);
    assert(ota_mgr_status()->active_slot == 1);
    assert(strcmp(ota_mgr_status()->running_version, "1.2.1") == 0);
    assert(ota_mgr_status()->update_count == 1);

    /* Stage + cancel returns cleanly to IDLE */
    assert(ota_stage_update_for_radio(PERIPH_WIFI, "1.2.2", img, sizeof(img), sha));
    assert(ota_mgr_status()->state == OTA_STATE_STAGED);
    assert(ota_cancel_staged());
    assert(ota_mgr_status()->state == OTA_STATE_IDLE);
    assert(!ota_cancel_staged());
    assert(strcmp(ota_mgr_last_error(), "not_staged") == 0);

    /* Radio-specific rejection when BLE is disabled */
    periph_set_enabled(PERIPH_BLE, false);
    assert(!ota_stage_update_for_radio(PERIPH_BLE, "1.2.2", img, sizeof(img), sha));
    assert(strcmp(ota_mgr_last_error(), "radio_disabled") == 0);

    /* Pending verify blocks staging another image until confirmed/rolled back */
    assert(ota_stage_update_for_radio(PERIPH_WIFI, "1.2.2", img, sizeof(img), sha));
    assert(ota_simulate_reboot_to_staged());
    assert(!ota_stage_update("1.2.3", img, sizeof(img), sha));
    assert(strcmp(ota_mgr_last_error(), "pending_verify") == 0);
    assert(ota_confirm_boot(true));
    assert(ota_mgr_status()->update_count == 2);
    printf("[PASS] test_ota_self_update_and_rollback\n");
}


static void test_ota_stream_flash_slot(void)
{
    periph_mgr_init();
    ota_mgr_init("1.0.0");

    const uint8_t img[] = "A2179_STREAMING_FLASH_SLOT_IMAGE_V1_3_0_PAYLOAD_DATA";
    const size_t total = sizeof(img) - 1;
    char sha[65];
    sha256_hex(img, total, sha);

    /* Refused when Wi-Fi is off */
    periph_set_enabled(PERIPH_WIFI, false);
    assert(!ota_stream_begin(PERIPH_WIFI, true, "1.3.0", (uint32_t)total, sha));
    assert(strcmp(ota_mgr_last_error(), "radio_disabled") == 0);

    periph_set_enabled(PERIPH_WIFI, true);
    /* Refused on downgrade */
    assert(!ota_stream_begin(PERIPH_WIFI, true, "1.0.0", (uint32_t)total, sha));
    assert(strcmp(ota_mgr_last_error(), "version_not_newer") == 0);

    /* Size mismatch aborts cleanly */
    assert(ota_stream_begin(PERIPH_WIFI, true, "1.3.0", (uint32_t)total, sha));
    assert(ota_mgr_status()->state == OTA_STATE_RECEIVING);
    assert(ota_stream_write(img, 10));
    assert(!ota_stream_end(NULL));
    assert(strcmp(ota_mgr_last_error(), "size_mismatch") == 0);
    assert(ota_mgr_status()->state == OTA_STATE_IDLE);

    /* Bad SHA-256 aborts cleanly */
    assert(ota_stream_begin(PERIPH_WIFI, true, "1.3.0", (uint32_t)total,
                            "0000000000000000000000000000000000000000000000000000000000000000"));
    assert(ota_stream_write(img, total));
    assert(!ota_stream_end(NULL));
    assert(strcmp(ota_mgr_last_error(), "sha256_mismatch") == 0);
    assert(ota_mgr_status()->state == OTA_STATE_IDLE);

    /* Explicit abort during transfer returns to IDLE */
    assert(ota_stream_begin(PERIPH_WIFI, true, "1.3.0", (uint32_t)total, sha));
    assert(ota_stream_write(img, 8));
    assert(ota_stream_abort());
    assert(ota_mgr_status()->state == OTA_STATE_IDLE);

    /* Full multi-chunk stream -> staged -> reboot -> confirm */
    assert(ota_stream_begin(PERIPH_WIFI, true, "1.3.0", (uint32_t)total, sha));
    assert(ota_stream_write(img, 16));
    assert(ota_stream_write(img + 16, total - 16));
    assert(ota_mgr_status()->received_bytes == total);
    assert(ota_stream_end(NULL));
    assert(ota_mgr_status()->state == OTA_STATE_STAGED);
    assert(strcmp(ota_mgr_status()->staged_sha256, sha) == 0);
    assert(ota_simulate_reboot_to_staged());
    assert(ota_mgr_status()->state == OTA_STATE_PENDING_VERIFY);
    assert(ota_confirm_boot(true));
    assert(ota_mgr_status()->state == OTA_STATE_CONFIRMED);
    assert(strcmp(ota_mgr_status()->running_version, "1.3.0") == 0);
    printf("[PASS] test_ota_stream_flash_slot\n");
}


static void test_web_screen_and_program_manager(void)
{
    periph_mgr_init();
    sensors_init();
    epd_ui_init();
    app_dl_init();
    web_screen_init();

    /* Put mini e-ink screen on SENSORS and launch an e-ink app */
    epd_ui_set_screen(UI_SCREEN_SENSORS);
    assert(epd_ui_render() > 0);
    uint32_t epd_frames_before = epd_ui_frame_count();

    periph_set_enabled(PERIPH_WIFI, true);
    const uint8_t epd_app[] = "EINK_COMPASS_APP";
    app_manifest_t m0;
    memset(&m0, 0, sizeof(m0));
    snprintf(m0.app_id, sizeof(m0.app_id), "compass");
    snprintf(m0.version, sizeof(m0.version), "1.0.0");
    m0.size = (uint32_t)(sizeof(epd_app) - 1);
    m0.transport = APP_TRANSPORT_WIFI;
    m0.kind = APP_KIND_APP;
    sha256_hex(epd_app, m0.size, m0.sha256_hex);
    int idx0 = -1;
    assert(app_dl_upsert(&m0, epd_app, m0.size, &idx0));
    assert(idx0 == 0);
    assert(app_dl_launch(idx0));
    assert(app_dl_running() == 0);

    /* Connecting browser second screen requires Wi-Fi */
    periph_set_enabled(PERIPH_WIFI, false);
    assert(!web_screen_connect("browser", "wifi"));
    assert(strcmp(web_screen_last_error(), "wifi_disabled") == 0);

    periph_set_enabled(PERIPH_WIFI, true);
    assert(web_screen_connect("browser", "qemu_bridge"));
    assert(web_screen_status()->connected);
    assert(web_screen_set_view("ide"));

    /* Save a user script, update it in place, read it back, run on second screen */
    const uint8_t scr1[] = "PRINT Hello v1\nSENSOR\n";
    app_manifest_t m1;
    memset(&m1, 0, sizeof(m1));
    snprintf(m1.app_id, sizeof(m1.app_id), "hello_dev");
    snprintf(m1.version, sizeof(m1.version), "0.1.0");
    m1.size = (uint32_t)(sizeof(scr1) - 1);
    m1.transport = APP_TRANSPORT_WIFI;
    m1.kind = APP_KIND_SCRIPT;
    sha256_hex(scr1, m1.size, m1.sha256_hex);
    int idx1 = -1;
    assert(app_dl_upsert(&m1, scr1, m1.size, &idx1));
    assert(idx1 == 1);
    assert(app_dl_count() == 2);

    /* Update same app_id in-place */
    const uint8_t scr2[] = "PRINT Hello v2\nSENSOR\nHAPTIC 14\n";
    m1.size = (uint32_t)(sizeof(scr2) - 1);
    snprintf(m1.version, sizeof(m1.version), "0.2.0");
    sha256_hex(scr2, m1.size, m1.sha256_hex);
    int idx1_upd = -1;
    assert(app_dl_upsert(&m1, scr2, m1.size, &idx1_upd));
    assert(idx1_upd == 1);
    assert(app_dl_count() == 2);

    uint8_t readback[128];
    size_t rlen = 0;
    assert(app_dl_read_payload(idx1, readback, sizeof(readback), &rlen));
    assert(rlen == m1.size);
    assert(memcmp(readback, scr2, rlen) == 0);

    assert(web_screen_run_program(idx1));
    assert(web_screen_status()->running_app_idx == idx1);
    assert(strstr(web_screen_status()->last_output, "Hello v2") != NULL);
    assert(strstr(web_screen_status()->last_output, "HAPTIC#14") != NULL);

    /* Launch and play a game on the second screen */
    assert(web_screen_game_start("snake"));
    assert(web_screen_status()->game_active);
    assert(strcmp(web_screen_status()->view, "games") == 0);
    assert(web_screen_game_input("right", 20));
    assert(web_screen_game_input("down", 35));
    assert(web_screen_status()->game_score == 55);
    assert(web_screen_status()->game_level == 2);
    assert(web_screen_status()->game_tick == 2);
    web_screen_game_stop();
    assert(!web_screen_status()->game_active);

    /* Cannot remove program running on mini e-ink screen */
    assert(!app_dl_remove(0));
    assert(strcmp(app_dl_last_error(), "app_running_on_epd") == 0);

    /* Can remove second-screen script */
    assert(app_dl_remove(1));
    web_screen_on_program_removed(1);
    assert(app_dl_count() == 1);

    /* Dual-screen independence: mini e-ink screen stayed on SENSORS with compass running! */
    assert(epd_ui_get_screen() == UI_SCREEN_SENSORS);
    assert(app_dl_running() == 0);
    assert(epd_ui_frame_count() == epd_frames_before);

    printf("[PASS] test_web_screen_and_program_manager\n");
}

int main(void)
{
    test_sha256_vectors();
    test_periph_manager_and_rails();
    test_power_saving_modes();
    test_sensors_storage_and_inputs();
    test_epd_ui_and_navigation();
    test_app_download_wifi_ble();
    test_ota_self_update_and_rollback();
    test_ota_stream_flash_slot();
    test_web_screen_and_program_manager();
    printf("ALL HANDHELD OS C TESTS PASSED (8/8)\n");
    return 0;
}
