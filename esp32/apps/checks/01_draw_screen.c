/* Check 1: draw on the mini e-ink screen and exit cleanly. */
#include "hos_abi.h"

int entry(const hos_api_t *api, void *ctx)
{
    (void)ctx;
    api->screen_clear(0);
    api->screen_rect(4, 4, 288, 120, 0);
    api->screen_rect(10, 10, 60, 40, 1);
    for (int i = 0; i < 100; ++i) {
        api->screen_pixel(80 + i, 20 + i / 2, 1);
    }
    api->screen_text(12, 70, "NATIVE XTENSA DRAW");
    api->screen_flush();
    api->log("draw: frame written to mini e-ink");
    return 0;
}
