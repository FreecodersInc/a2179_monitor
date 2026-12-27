/* Check 10: write a file on the external flash and read it back. */
#include "hos_abi.h"

int entry(const hos_api_t *api, void *ctx)
{
    (void)ctx;
    if (!api->fs_open) {
        api->log("fs: api missing");
        return 1;
    }
    const char *name = "note.txt";
    const char *text = "foundation-file";
    int fd = api->fs_open(name, HOS_O_WRONLY | HOS_O_CREAT | HOS_O_TRUNC);
    if (fd < 0) {
        api->log("fs: open write failed");
        return 2;
    }
    int n = 0;
    while (text[n]) n++;
    if (api->fs_write(fd, text, (uint32_t)n) != n) {
        api->log("fs: write failed");
        api->fs_close(fd);
        return 3;
    }
    if (api->fs_close(fd) != 0) {
        api->log("fs: close failed");
        return 4;
    }
    fd = api->fs_open(name, HOS_O_RDONLY);
    if (fd < 0) {
        api->log("fs: open read failed");
        return 5;
    }
    char buf[32];
    int got = api->fs_read(fd, buf, sizeof(buf) - 1);
    api->fs_close(fd);
    if (got != n) {
        api->log("fs: short read");
        return 6;
    }
    buf[got] = 0;
    int same = 1;
    for (int i = 0; i < n; ++i) if (buf[i] != text[i]) same = 0;
    api->log(same ? "fs: foundation-file" : "fs: mismatch");
    hos_fs_entry_t st;
    if (api->fs_stat(name, &st) == 0) api->log_int("fs_size", (int32_t)st.size);
    return same ? 0 : 7;
}
