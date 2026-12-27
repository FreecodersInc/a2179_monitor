/* Check 3: read a sensor snapshot. */
#include "hos_abi.h"

int entry(const hos_api_t *api, void *ctx)
{
    (void)ctx;
    hos_sensors_t s;
    if (!api->sensors_read(&s)) {
        api->log("sensors: read failed");
        return 3;
    }
    api->log_int("pressure_pa", s.pressure_pa);
    api->log_int("accel_z_mg", s.az_mg);
    api->log_int("heading_deg", s.heading_deg);
    api->log_int("rh_centi_pct", s.rh_centi_pct);
    api->log_int("rtc_year", s.rtc_year);
    api->screen_clear(0);
    api->screen_text(8, 8, "NATIVE SENSOR SNAPSHOT");
    api->screen_flush();
    return 0;
}
