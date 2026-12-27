/* Check 8: loaded and started from the web monitor, reports output. */
#include "hos_abi.h"

int entry(const hos_api_t *api, void *ctx)
{
    (void)ctx;
    api->log("web_hello: native Xtensa program running on device");
    api->log_int("millis", (int32_t)api->millis());
    api->screen_clear(0);
    api->screen_rect(0, 0, 296, 128, 0);
    api->screen_text(20, 56, "HELLO FROM WEB MONITOR");
    api->screen_flush();
    api->sleep_ms(20);
    return 8;
}
