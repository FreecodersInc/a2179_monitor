/* Check 4: trigger a DRV2605L haptic pulse. */
#include "hos_abi.h"

int entry(const hos_api_t *api, void *ctx)
{
    (void)ctx;
    uint32_t before = api->haptic_triggers();
    int ok = api->haptic_pulse(47);
    uint32_t after = api->haptic_triggers();
    api->log_int("haptic_ok", ok);
    api->log_int("haptic_before", (int32_t)before);
    api->log_int("haptic_after", (int32_t)after);
    return ok ? 0 : 4;
}
