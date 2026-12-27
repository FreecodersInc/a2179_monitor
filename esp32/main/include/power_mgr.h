#pragma once

#include <stdbool.h>
#include <stdint.h>

typedef enum {
    PWR_MODE_ACTIVE = 0,
    PWR_MODE_LOW_POWER,
    PWR_MODE_DEEP_SLEEP
} power_mode_t;

typedef struct {
    uint16_t voltage_mv;
    int16_t current_ma;
    uint32_t power_mw;
    uint8_t soc_pct;
    bool charging;
    power_mode_t mode;
} power_telemetry_t;

void power_mgr_init(void);
bool power_mgr_set_mode(power_mode_t mode);
power_mode_t power_mgr_get_mode(void);
const char *power_mode_name(power_mode_t mode);
void power_mgr_sample(power_telemetry_t *out);
void power_mgr_set_sim_battery(uint16_t voltage_mv, bool charging);
void power_mgr_set_external_current(bool enabled, int16_t current_ma);
