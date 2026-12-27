#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../../apps/include/hos_abi.h"

/* Simple, crash-resilient filesystem stored in external W25Q128 flash sectors
 * [EXT_FS_FIRST_SECTOR .. EXT_FS_FIRST_SECTOR + EXT_FS_SECTORS - 1].
 * Each file occupies one 4 KB sector: 128-byte HOSF header + up to 3968 bytes payload. */

#define EXT_FS_FIRST_SECTOR 48u
#define EXT_FS_SECTORS      32u
#define EXT_FS_MAX_FILES    EXT_FS_SECTORS
#define EXT_FS_HEADER_SIZE  128u
#define EXT_FS_MAX_FILE_SIZE HOS_FS_MAX_FILE_SIZE

void ext_fs_init(void);
bool ext_fs_format(void);

int ext_fs_open(const char *path, uint32_t flags);
int ext_fs_read(int fd, void *buf, uint32_t len);
int ext_fs_write(int fd, const void *buf, uint32_t len);
int ext_fs_seek(int fd, int32_t offset, int whence);
int ext_fs_close(int fd);
int ext_fs_list(uint32_t index, hos_fs_entry_t *out);
int ext_fs_delete(const char *path);
int ext_fs_stat(const char *path, hos_fs_entry_t *out);

/* Close any open FDs (called on program exit/kill). Returns number of FDs closed. */
uint32_t ext_fs_close_all(bool flush_dirty);
int ext_fs_open_fd_count(void);
int ext_fs_file_count(void);
const char *ext_fs_last_error(void);
