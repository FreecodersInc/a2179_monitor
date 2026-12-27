#include "power_mgr.h"
#include "periph_mgr.h"
#include "trace.h"

#include <stdio.h>

static power_mode_t s_mode = PWR_MODE_ACTIVE;
static uint16_t s_sim_vbat_mv = 3980;
static bool s_sim_charging = false;
static bool s_ext_current_enabled = false;
static int16_t s_ext_current_ma = 0;
static bool s_saved_mask[PERIPH_COUNT];
static bool s_has_saved_mask = false;

const char *power_mode_name(power_mode_t mode)
{
    switch (mode) {
        case PWR_MODE_ACTIVE:     return "ACTIVE";
        case PWR_MODE_LOW_POWER:  return "LOW_POWER";
        case PWR_MODE_DEEP_SLEEP: return "DEEP_SLEEP";
        default:                  return "UNKNOWN";
    }
}

void power_mgr_init(void)
{
    s_mode = PWR_MODE_ACTIVE;
    s_sim_vbat_mv = 3980;
    s_sim_charging = false;
    s_ext_current_enabled = false;
    s_ext_current_ma = 0;
    s_has_saved_mask = false;
}

void power_mgr_set_sim_battery(uint16_t voltage_mv, bool charging)
{
    s_sim_vbat_mv = voltage_mv;
    s_sim_charging = charging;
}

void power_mgr_set_external_current(bool enabled, int16_t current_ma)
{
    s_ext_current_enabled = enabled;
    s_ext_current_ma = current_ma;
}

power_mode_t power_mgr_get_mode(void)
{
    return s_mode;
}

static uint8_t mv_to_soc(uint16_t mv)
{
    if (mv <= 3300) return 0;
    if (mv >= 4200) return 100;
    return (uint8_t)(((uint32_t)(mv - 3300) * 100u) / 900u);
}

bool power_mgr_set_mode(power_mode_t mode)
{
    if (mode == s_mode) {
        return true;
    }

    if (s_mode == PWR_MODE_ACTIVE && (mode == PWR_MODE_LOW_POWER || mode == PWR_MODE_DEEP_SLEEP)) {
        for (int i = 0; i < PERIPH_COUNT; ++i) {
            s_saved_mask[i] = periph_is_enabled((periph_id_t)i);
        }
        s_has_saved_mask = true;
    }

    if (mode == PWR_MODE_LOW_POWER) {
        periph_set_enabled(PERIPH_WIFI, false);
        periph_set_enabled(PERIPH_BLE, false);
        periph_set_enabled(PERIPH_GPS, false);
        periph_set_enabled(PERIPH_NFC, false);
    } else if (mode == PWR_MODE_DEEP_SLEEP) {
        for (int i = 0; i < PERIPH_COUNT; ++i) {
            const periph_info_t *info = periph_get_info((periph_id_t)i);
            if (info && !info->essential) {
                periph_set_enabled((periph_id_t)i, false);
            }
        }
    } else if (mode == PWR_MODE_ACTIVE && s_has_saved_mask) {
        for (int i = 0; i < PERIPH_COUNT; ++i) {
            periph_set_enabled((periph_id_t)i, s_saved_mask[i]);
        }
        s_has_saved_mask = false;
    }

    s_mode = mode;
    power_telemetry_t tel;
    power_mgr_sample(&tel);

    char buf[160];
    snprintf(buf, sizeof(buf),
             "\"mode\":\"%s\",\"vbat_mv\":%u,\"current_ma\":%d,\"soc_pct\":%u,\"sens_rail\":%s,\"aux_rail\":%s",
             power_mode_name(s_mode),
             (unsigned)tel.voltage_mv,
             (int)tel.current_ma,
             (unsigned)tel.soc_pct,
             periph_rail_is_powered(RAIL_SENS_NFC) ? "true" : "false",
             periph_rail_is_powered(RAIL_GPS_EPD) ? "true" : "false");
    trace_event("power_mode", buf);
    return true;
}

void power_mgr_sample(power_telemetry_t *out)
{
    if (!out) return;
    int32_t draw = (int32_t)periph_total_draw_ma();
    if (s_mode == PWR_MODE_LOW_POWER) {
        draw = draw / 2;
        if (draw < 12) draw = 12;
    } else if (s_mode == PWR_MODE_DEEP_SLEEP) {
        draw = 2; /* ~2 mA with RTC wake + INA219 quiescent */
    }
    if (s_ext_current_enabled) {
        draw = (int32_t)s_ext_current_ma;
    } else if (s_sim_charging) {
        draw = -350 + draw; /* net charging current negative */
    }
    out->voltage_mv = s_sim_vbat_mv;
    out->current_ma = (int16_t)draw;
    int32_t abs_ma = draw < 0 ? -draw : draw;
    out->power_mw = ((uint32_t)s_sim_vbat_mv * (uint32_t)abs_ma) / 1000u;
    out->soc_pct = mv_to_soc(s_sim_vbat_mv);
    out->charging = s_sim_charging;
    out->mode = s_mode;
}
