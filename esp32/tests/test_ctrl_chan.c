#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bus.h"
#include "ctrl_chan.h"
#include "epd_ui.h"
#include "ota_mgr.h"
#include "periph_drv.h"
#include "periph_mgr.h"
#include "power_mgr.h"
#include "sensors.h"
#include "trace.h"
#include "web_screen.h"
#include "app_dl.h"

int main(void)
{
    trace_reset_for_test();
    bus_init(BUS_BACKEND_EMU);
    periph_mgr_init();
    power_mgr_init();
    sensors_init();
    epd_ui_init();
    ota_mgr_init("1.1.0");
    epd_hw_init();
    web_screen_init();
    ctrl_chan_init();

    assert(ctrl_chan_handle_line("ping") == CTRL_OK);
    assert(epd_ui_get_screen() == UI_SCREEN_HOME);

    /* Action opens SENSORS (cursor 0) */
    assert(ctrl_chan_handle_line("btn action") == CTRL_OK);
    assert(epd_ui_get_screen() == UI_SCREEN_SENSORS);
    uint32_t f_before = epd_ui_frame_count();

    /* Pressure + temperature through real BMP280 compensation */
    assert(ctrl_chan_handle_line("pressure 98500 1850") == CTRL_OK);
    pressure_data_t pr;
    assert(sensor_read_pressure(&pr));
    assert(abs((int)pr.pressure_pa - 98500) <= 5);
    assert(abs((int)pr.temp_centi_c - 1850) <= 5);
    assert(epd_ui_frame_count() > f_before);

    /* Accel & Mag */
    assert(ctrl_chan_handle_line("accel 240 -120 960") == CTRL_OK);
    accel_data_t ac;
    assert(sensor_read_accel(&ac));
    assert(ac.ax_mg == 240 && ac.ay_mg == -120 && ac.az_mg == 960);

    assert(ctrl_chan_handle_line("mag 0 300 -150") == CTRL_OK);
    mag_data_t mg;
    assert(sensor_read_mag(&mg));
    assert(mg.heading_deg == 90);

    /* Gyro (LSM6DSO) */
    assert(ctrl_chan_handle_line("gyro 120 -45 30") == CTRL_OK);
    gyro_data_t gy;
    assert(sensor_read_gyro(&gy));
    assert(abs(gy.gx_dps - 120) <= 1 && abs(gy.gy_dps - (-45)) <= 1 && abs(gy.gz_dps - 30) <= 1);

    /* DS3231 RTC with VBAT */
    assert(ctrl_chan_handle_line("rtc 2027-01-15 08:45:12 1") == CTRL_OK);
    rtc_data_t rt;
    assert(sensor_read_rtc(&rt));
    assert(rt.year == 2027 && rt.month == 1 && rt.day == 15);
    assert(rt.hour == 8 && rt.min == 45 && rt.sec == 12 && rt.vbat_ok);

    /* SHT40 Humidity (CRC-8 verified) */
    assert(ctrl_chan_handle_line("humidity 6250 2310") == CTRL_OK);
    humidity_data_t hm;
    assert(sensor_read_humidity(&hm));
    assert(abs((int)hm.rh_centi_pct - 6250) <= 5);
    assert(abs((int)hm.temp_centi_c - 2310) <= 5);

    /* DRV2605L Vibration feedback */
    uint32_t trig0 = bus_emu_haptic_triggers();
    assert(ctrl_chan_handle_line("vibrate 47") == CTRL_OK);
    assert(bus_emu_haptic_triggers() == trig0 + 1);
    assert(bus_emu_haptic_last_effect() == 47);

    /* Battery via INA219 + power_mgr */
    assert(ctrl_chan_handle_line("battery 3720 -180 1") == CTRL_OK);
    power_telemetry_t pw;
    power_mgr_sample(&pw);
    assert(pw.voltage_mv == 3720 && pw.current_ma == -180 && pw.charging);
    uint16_t ina_mv = 0; int16_t ina_ma = 0;
    assert(ina219_read(&ina_mv, &ina_ma, NULL) == BUS_OK);
    assert(abs((int)ina_mv - 3720) <= 4 && ina_ma == -180);

    /* GPS via UART2 NMEA */
    assert(ctrl_chan_handle_line("gps fix 48.8566 2.3522 35.0 11") == CTRL_OK);
    gps_data_t gp;
    assert(sensor_read_gps(&gp));
    assert(gp.fix_valid && gp.satellites == 11);
    assert(abs((int)gp.lat_e6 - 48856600) < 200);
    assert(abs((int)gp.lon_e6 - 2352200) < 200);

    /* NFC via PN532 */
    assert(ctrl_chan_handle_line("nfc DEADBEEF") == CTRL_OK);
    nfc_data_t nf;
    assert(sensor_read_nfc(&nf));
    assert(nf.tag_present && nf.uid_len == 4 && nf.uid[0] == 0xDE && nf.uid[3] == 0xEF);

    assert(ctrl_chan_handle_line("nfc none") == CTRL_OK);
    assert(sensor_read_nfc(&nf));
    assert(!nf.tag_present);

    /* Back + Encoder + Peripherals screen */
    assert(ctrl_chan_handle_line("btn back") == CTRL_OK);
    assert(epd_ui_get_screen() == UI_SCREEN_HOME && epd_ui_get_cursor() == 0);
    assert(ctrl_chan_handle_line("enc 1") == CTRL_OK);
    assert(epd_ui_get_cursor() == 1);
    assert(ctrl_chan_handle_line("btn action") == CTRL_OK);
    assert(epd_ui_get_screen() == UI_SCREEN_PERIPHERALS);

    /* Live-session OS self-update (OTA) over control channel + OTA screen UI */
    assert(ctrl_chan_handle_line("btn back") == CTRL_OK);
    assert(ctrl_chan_handle_line("enc 3") == CTRL_OK);
    assert(ctrl_chan_handle_line("btn action") == CTRL_OK);
    assert(epd_ui_get_screen() == UI_SCREEN_OTA);
    assert(ctrl_chan_handle_line("ota status") == CTRL_OK);

    /* Refusals: radio off, downgrade, bad SHA-256 */
    assert(ctrl_chan_handle_line("periph wifi off") == CTRL_OK);
    assert(ctrl_chan_handle_line("periph ble off") == CTRL_OK);
    assert(ctrl_chan_handle_line("ota stage 1.2.0 LIVE_OS_120_BIN") == CTRL_ERR);
    assert(strcmp(ota_mgr_last_error(), "no_radio_enabled") == 0);
    assert(ctrl_chan_handle_line("periph wifi on") == CTRL_OK);
    assert(ctrl_chan_handle_line("ota stage ble 1.2.0 LIVE_OS_120_BIN") == CTRL_ERR);
    assert(strcmp(ota_mgr_last_error(), "radio_disabled") == 0);
    assert(ctrl_chan_handle_line("ota stage wifi 1.1.0 LIVE_OS_110_BIN") == CTRL_ERR);
    assert(strcmp(ota_mgr_last_error(), "version_not_newer") == 0);
    assert(ctrl_chan_handle_line("ota stage wifi 1.2.0 LIVE_OS_120_BIN 0000000000000000000000000000000000000000000000000000000000000000") == CTRL_ERR);
    assert(strcmp(ota_mgr_last_error(), "sha256_mismatch") == 0);

    /* Stage v1.2.0 -> cancel from OTA screen UI */
    assert(ctrl_chan_handle_line("ota stage wifi 1.2.0 LIVE_OS_120_BIN") == CTRL_OK);
    assert(ota_mgr_status()->state == OTA_STATE_STAGED);
    assert(ctrl_chan_handle_line("enc 1") == CTRL_OK);
    assert(ctrl_chan_handle_line("btn action") == CTRL_OK);
    assert(ota_mgr_status()->state == OTA_STATE_IDLE);

    /* Stage v1.2.0 -> reboot via OTA screen UI -> rollback via OTA screen UI */
    assert(ctrl_chan_handle_line("ota stage wifi 1.2.0 LIVE_OS_120_BIN") == CTRL_OK);
    assert(ctrl_chan_handle_line("btn action") == CTRL_OK);
    assert(ota_mgr_status()->state == OTA_STATE_PENDING_VERIFY);
    assert(strcmp(ota_mgr_status()->running_version, "1.2.0") == 0);
    assert(ota_mgr_status()->active_slot == 1);
    assert(ctrl_chan_handle_line("enc 1") == CTRL_OK);
    assert(ctrl_chan_handle_line("btn action") == CTRL_OK);
    assert(ota_mgr_status()->state == OTA_STATE_ROLLED_BACK);
    assert(strcmp(ota_mgr_status()->running_version, "1.1.0") == 0);
    assert(ota_mgr_status()->active_slot == 0);
    assert(ota_mgr_status()->rollback_count == 1);

    /* Stage v1.2.1 over BLE -> reboot -> confirm via OTA screen UI */
    assert(ctrl_chan_handle_line("periph ble on") == CTRL_OK);
    assert(ctrl_chan_handle_line("ota stage ble 1.2.1 LIVE_OS_121_BIN") == CTRL_OK);
    assert(ctrl_chan_handle_line("ota reboot") == CTRL_OK);
    assert(ota_mgr_status()->state == OTA_STATE_PENDING_VERIFY);
    assert(ctrl_chan_handle_line("btn action") == CTRL_OK);
    assert(ota_mgr_status()->state == OTA_STATE_CONFIRMED);
    assert(strcmp(ota_mgr_status()->running_version, "1.2.1") == 0);
    assert(ota_mgr_status()->active_slot == 1);
    assert(ota_mgr_status()->update_count == 1);


    /* Streaming OTA begin/write/end over base64 chunks */
    /* "HELLO_OTA!" -> base64 "SEVMTE9fT1RBIQ==" (10 bytes) */
    assert(ctrl_chan_handle_line("ota begin wifi 1.3.0 10") == CTRL_OK);
    assert(ota_mgr_status()->state == OTA_STATE_RECEIVING);
    assert(ctrl_chan_handle_line("ota write !!!bad!!!") == CTRL_ERR);
    assert(ctrl_chan_handle_line("ota write SEVMTE9fT1RBIQ==") == CTRL_OK);
    assert(ota_mgr_status()->received_bytes == 10);
    assert(ctrl_chan_handle_line("ota end") == CTRL_OK);
    assert(ota_mgr_status()->state == OTA_STATE_STAGED);
    assert(ota_mgr_status()->staged_bytes == 10);
    assert(ctrl_chan_handle_line("ota reboot") == CTRL_OK);
    assert(ota_mgr_status()->state == OTA_STATE_PENDING_VERIFY);
    assert(strcmp(ota_mgr_status()->running_version, "1.3.0") == 0);
    assert(ctrl_chan_handle_line("ota confirm") == CTRL_OK);
    assert(ota_mgr_status()->state == OTA_STATE_CONFIRMED);
    assert(ctrl_chan_handle_line("reboot") == CTRL_OK);


    /* Browser second screen + program manager with strict dual-screen independence */
    assert(ctrl_chan_handle_line("btn back") == CTRL_OK);
    assert(ctrl_chan_handle_line("btn action") == CTRL_OK);
    assert(epd_ui_get_screen() == UI_SCREEN_SENSORS);
    int epd_app_before = app_dl_running();
    uint32_t epd_frame_before_ws = epd_ui_frame_count();

    assert(ctrl_chan_handle_line("periph wifi off") == CTRL_OK);
    assert(ctrl_chan_handle_line("ws connect browser qemu_bridge") == CTRL_ERR);
    assert(ctrl_chan_handle_line("periph wifi on") == CTRL_OK);
    assert(ctrl_chan_handle_line("ws connect browser qemu_bridge") == CTRL_OK);
    assert(web_screen_status()->connected);
    assert(ctrl_chan_handle_line("ws view ide") == CTRL_OK);
    assert(ctrl_chan_handle_line("ws status") == CTRL_OK);

    /* "PRINT Hi\nSENSOR\n" -> base64 "UFJJTlQgSGkKU0VOU09SCg==" */
    assert(ctrl_chan_handle_line("prog save dev_tool 1.0.0 script UFJJTlQgSGkKU0VOU09SCg==") == CTRL_OK);
    assert(ctrl_chan_handle_line("prog list") == CTRL_OK);
    assert(ctrl_chan_handle_line("prog read dev_tool") == CTRL_OK);
    assert(ctrl_chan_handle_line("prog run dev_tool") == CTRL_OK);
    assert(strstr(web_screen_status()->last_output, "Hi") != NULL);

    /* Launch & play game on second screen */
    assert(ctrl_chan_handle_line("ws game start snake") == CTRL_OK);
    assert(ctrl_chan_handle_line("ws game input right 10") == CTRL_OK);
    assert(ctrl_chan_handle_line("ws game input down 20") == CTRL_OK);
    assert(web_screen_status()->game_score == 30);
    assert(ctrl_chan_handle_line("ws game stop") == CTRL_OK);

    /* Delete dev_tool; verify mini e-ink screen & running e-ink app stayed completely untouched */
    assert(ctrl_chan_handle_line("prog delete dev_tool") == CTRL_OK);
    assert(epd_ui_get_screen() == UI_SCREEN_SENSORS);
    assert(app_dl_running() == epd_app_before);
    /* Only the two periph wifi off/on commands above triggered refresh_display; ws/prog triggered 0 */
    assert(epd_ui_frame_count() == epd_frame_before_ws + 2);

    /* State & error handling */
    assert(ctrl_chan_handle_line("state") == CTRL_OK);
    assert(ctrl_chan_handle_line("unknown_xyz") == CTRL_ERR);
    assert(ctrl_chan_handle_line("quit") == CTRL_QUIT);

    printf("[PASS] test_ctrl_chan (all 17 peripherals + external control channel)\n");
    return 0;
}
