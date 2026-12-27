/* Check 11: write a message to stdout for the next program in a pipe. */
#include "hos_abi.h"

int entry(const hos_api_t *api, void *ctx)
{
    (void)ctx;
    const char *msg = "hello-pipe";
    int n = 0;
    while (msg[n]) n++;
    int wrote = api->stdout_write(msg, (uint32_t)n);
    api->log_int("pipe_wrote", wrote);
    return wrote == n ? 0 : 1;
}
