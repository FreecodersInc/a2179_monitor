/* Check 9: allocate memory through the OS, use it, and release it. */
#include "hos_abi.h"

int entry(const hos_api_t *api, void *ctx)
{
    (void)ctx;
    if (api->struct_size < sizeof(hos_api_t) || !api->mem_alloc) {
        api->log("mem: api missing");
        return 1;
    }
    unsigned char *buf = (unsigned char *)api->mem_alloc(256);
    if (!buf) {
        api->log("mem: alloc failed");
        return 2;
    }
    for (int i = 0; i < 256; ++i) buf[i] = (unsigned char)(i ^ 0x5A);
    unsigned char *grown = (unsigned char *)api->mem_realloc(buf, 512);
    if (!grown) {
        api->log("mem: realloc failed");
        return 3;
    }
    int ok = 1;
    for (int i = 0; i < 256; ++i) {
        if (grown[i] != (unsigned char)(i ^ 0x5A)) ok = 0;
    }
    hos_mem_stats_t st;
    api->mem_stats(&st);
    api->log_int("mem_ok", ok);
    api->log_int("mem_used", (int32_t)st.used_bytes);
    api->mem_free(grown);
    api->mem_stats(&st);
    api->log_int("mem_live", (int32_t)st.live_blocks);
    return ok ? 0 : 4;
}
