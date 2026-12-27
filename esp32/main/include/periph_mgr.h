#pragma once

#include <stdbool.h>
#include <stdint.h>

typedef enum {
    PERIPH_EPD = 0,
    PERIPH_PWR_MON,
    PERIPH_PRESSURE,
    PERIPH_ACCEL,
    PERIPH_MAG,
    PERIPH_NFC,
    PERIPH_EXT_FLASH,
    PERIPH_PSRAM,
    PERIPH_GPS,
    PERIPH_BUTTONS,
    PERIPH_ENCODER,
    PERIPH_WIFI,
    PERIPH_BLE,
    PERIPH_GYRO,
    PERIPH_RTC,
    PERIPH_HUMIDITY,
    PERIPH_HAPTIC,
    PERIPH_COUNT
} periph_id_t;

typedef enum {
    RAIL_SYS = 0,
    RAIL_SENS_NFC,
    RAIL_GPS_EPD,
    RAIL_RADIO,
    RAIL_COUNT
} power_rail_t;

typedef struct {
    periph_id_t id;
    const char *name;
    power_rail_t rail;
    bool enabled;
    bool essential;
    uint16_t active_ma;
    uint32_t toggle_count;
} periph_info_t;

void periph_mgr_init(void);
bool periph_set_enabled(periph_id_t id, bool enable);
bool periph_is_enabled(periph_id_t id);
const periph_info_t *periph_get_info(periph_id_t id);
bool periph_find_by_name(const char *name, periph_id_t *out_id);
bool periph_rail_is_powered(power_rail_t rail);
uint32_t periph_total_draw_ma(void);
int periph_enabled_count(void);
