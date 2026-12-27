#include "periph_mgr.h"
#include "board_pins.h"
#include "trace.h"

#include <stdio.h>
#include <string.h>

#ifdef ESP_PLATFORM
#include "driver/gpio.h"
#endif

static periph_info_t s_periphs[PERIPH_COUNT];
static bool s_rail_powered[RAIL_COUNT];

static void apply_rail_gpio(power_rail_t rail, bool on)
{
#ifdef ESP_PLATFORM
    if (rail == RAIL_SENS_NFC) {
        gpio_set_level(PIN_PWR_EN_SENS_NFC, on ? 1 : 0);
    } else if (rail == RAIL_GPS_EPD) {
        gpio_set_level(PIN_PWR_EN_GPS_EPD, on ? 1 : 0);
    }
#else
    (void)rail;
    (void)on;
#endif
}

static const char *rail_name(power_rail_t rail)
{
    switch (rail) {
        case RAIL_SYS:      return "3V3_SYS";
        case RAIL_SENS_NFC: return "3V3_SENS";
        case RAIL_GPS_EPD:  return "3V3_AUX";
        case RAIL_RADIO:    return "RADIO";
        default:            return "UNKNOWN";
    }
}

static void update_rails(void)
{
    for (int r = 0; r < RAIL_COUNT; ++r) {
        bool need = (r == RAIL_SYS);
        for (int i = 0; i < PERIPH_COUNT; ++i) {
            if (s_periphs[i].rail == (power_rail_t)r && s_periphs[i].enabled) {
                need = true;
                break;
            }
        }
        if (s_rail_powered[r] != need) {
            s_rail_powered[r] = need;
            apply_rail_gpio((power_rail_t)r, need);
            char buf[96];
            snprintf(buf, sizeof(buf), "\"rail\":\"%s\",\"powered\":%s",
                     rail_name((power_rail_t)r), need ? "true" : "false");
            trace_event("rail_gate", buf);
        }
    }
}

void periph_mgr_init(void)
{
    static const periph_info_t defaults[PERIPH_COUNT] = {
        { PERIPH_EPD,       "epd",       RAIL_GPS_EPD,  true,  false, 12, 0 },
        { PERIPH_PWR_MON,   "pwr_mon",   RAIL_SYS,      true,  true,   1, 0 },
        { PERIPH_PRESSURE,  "pressure",  RAIL_SENS_NFC, true,  false,  1, 0 },
        { PERIPH_ACCEL,     "accel",     RAIL_SENS_NFC, true,  false,  1, 0 },
        { PERIPH_MAG,       "mag",       RAIL_SENS_NFC, true,  false,  2, 0 },
        { PERIPH_NFC,       "nfc",       RAIL_SENS_NFC, true,  false, 25, 0 },
        { PERIPH_EXT_FLASH, "ext_flash", RAIL_SYS,      true,  false,  8, 0 },
        { PERIPH_PSRAM,     "psram",     RAIL_SYS,      true,  true,   6, 0 },
        { PERIPH_GPS,       "gps",       RAIL_GPS_EPD,  true,  false, 35, 0 },
        { PERIPH_BUTTONS,   "buttons",   RAIL_SYS,      true,  true,   1, 0 },
        { PERIPH_ENCODER,   "encoder",   RAIL_SYS,      true,  true,   1, 0 },
        { PERIPH_WIFI,      "wifi",      RAIL_RADIO,    false, false, 80, 0 },
        { PERIPH_BLE,       "ble",       RAIL_RADIO,    false, false, 30, 0 },
        { PERIPH_GYRO,      "gyro",      RAIL_SENS_NFC, true,  false,  2, 0 },
        { PERIPH_RTC,       "rtc",       RAIL_SYS,      true,  true,   1, 0 },
        { PERIPH_HUMIDITY,  "humidity",  RAIL_SENS_NFC, true,  false,  1, 0 },
        { PERIPH_HAPTIC,    "haptic",    RAIL_GPS_EPD,  true,  false, 15, 0 },
    };
    memcpy(s_periphs, defaults, sizeof(s_periphs));
    for (int r = 0; r < RAIL_COUNT; ++r) {
        s_rail_powered[r] = false;
    }

#ifdef ESP_PLATFORM
    gpio_reset_pin(PIN_PWR_EN_SENS_NFC);
    gpio_set_direction(PIN_PWR_EN_SENS_NFC, GPIO_MODE_OUTPUT);
    gpio_reset_pin(PIN_PWR_EN_GPS_EPD);
    gpio_set_direction(PIN_PWR_EN_GPS_EPD, GPIO_MODE_OUTPUT);
#endif

    update_rails();
    char buf[96];
    snprintf(buf, sizeof(buf), "\"count\":%d,\"enabled\":%d,\"draw_ma\":%lu",
             (int)PERIPH_COUNT, periph_enabled_count(), (unsigned long)periph_total_draw_ma());
    trace_event("periph_init", buf);
}

bool periph_set_enabled(periph_id_t id, bool enable)
{
    if (id < 0 || id >= PERIPH_COUNT) {
        return false;
    }
    if (s_periphs[id].enabled == enable) {
        return true;
    }
    s_periphs[id].enabled = enable;
    s_periphs[id].toggle_count++;
    update_rails();

    char buf[128];
    snprintf(buf, sizeof(buf), "\"name\":\"%s\",\"enabled\":%s,\"rail\":\"%s\",\"draw_ma\":%lu",
             s_periphs[id].name,
             enable ? "true" : "false",
             rail_name(s_periphs[id].rail),
             (unsigned long)periph_total_draw_ma());
    trace_event("periph_state", buf);
    return true;
}

bool periph_is_enabled(periph_id_t id)
{
    if (id < 0 || id >= PERIPH_COUNT) return false;
    return s_periphs[id].enabled;
}

const periph_info_t *periph_get_info(periph_id_t id)
{
    if (id < 0 || id >= PERIPH_COUNT) return NULL;
    return &s_periphs[id];
}

bool periph_find_by_name(const char *name, periph_id_t *out_id)
{
    if (!name || !out_id) return false;
    for (int i = 0; i < PERIPH_COUNT; ++i) {
        if (strcmp(s_periphs[i].name, name) == 0) {
            *out_id = (periph_id_t)i;
            return true;
        }
    }
    return false;
}

bool periph_rail_is_powered(power_rail_t rail)
{
    if (rail < 0 || rail >= RAIL_COUNT) return false;
    return s_rail_powered[rail];
}

uint32_t periph_total_draw_ma(void)
{
    uint32_t base_mcu_ma = 28;
    uint32_t total = base_mcu_ma;
    for (int i = 0; i < PERIPH_COUNT; ++i) {
        if (s_periphs[i].enabled) {
            total += s_periphs[i].active_ma;
        }
    }
    return total;
}

int periph_enabled_count(void)
{
    int n = 0;
    for (int i = 0; i < PERIPH_COUNT; ++i) {
        if (s_periphs[i].enabled) n++;
    }
    return n;
}
