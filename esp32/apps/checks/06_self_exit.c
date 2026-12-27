/* Check 6: exit through the OS exit call with an explicit code. */
#include "hos_abi.h"

static int nested(const hos_api_t *api, int depth)
{
    if (depth > 0) {
        return nested(api, depth - 1);
    }
    api->log("self_exit: leaving from nested call");
    api->exit(42);
    return -1; /* not reached */
}

int entry(const hos_api_t *api, void *ctx)
{
    (void)ctx;
    nested(api, 3);
    api->log("self_exit: returned after exit");
    return -2;
}
