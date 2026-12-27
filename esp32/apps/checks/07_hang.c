/* Check 7: deliberate infinite loop, recovered by button or watchdog. */
#include "hos_abi.h"

static volatile uint32_t spins;

int entry(const hos_api_t *api, void *ctx)
{
    (void)ctx;
    api->log("hang: entering deliberate infinite loop");
    api->screen_clear(0);
    api->screen_text(8, 8, "NATIVE PROGRAM HUNG");
    api->screen_flush();
    for (;;) {
        spins = spins + 1u;
    }
    return 7;
}
