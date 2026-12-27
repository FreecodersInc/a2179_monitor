/* Check 12: read stdin that the OS filled from the previous program. */
#include "hos_abi.h"

int entry(const hos_api_t *api, void *ctx)
{
    (void)ctx;
    char buf[32];
    int avail = api->stdin_avail();
    int got = api->stdin_read(buf, sizeof(buf) - 1);
    if (got < 0) got = 0;
    buf[got] = 0;
    api->log_int("pipe_avail", avail);
    api->log("pipe_in:");
    api->log(buf);
    const char *want = "hello-pipe";
    int same = got == 10;
    for (int i = 0; same && i < 10; ++i) if (buf[i] != want[i]) same = 0;
    return same ? 0 : 1;
}
