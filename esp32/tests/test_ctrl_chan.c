#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bus.h"
#include "ctrl_chan.h"
#include "epd_ui.h"
#include "periph_drv.h"
#include "periph_mgr.h"
#include "power_mgr.h"
#include "sensors.h"
#include "trace.h"

int main(void)
{
    trace_reset_for_test();
    bus_init(BUS_BACKEND_EMU);
    periph_mgr_init();
    power_mgr_init();
    sensors_init();
    epd_ui_init();
    epd_hw_init();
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

    /* State & error handling */
    assert(ctrl_chan_handle_line("state") == CTRL_OK);
    assert(ctrl_chan_handle_line("unknown_xyz") == CTRL_ERR);
    assert(ctrl_chan_handle_line("quit") == CTRL_QUIT);

    printf("[PASS] test_ctrl_chan (all 17 peripherals + external control channel)\n");
    return 0;
}
