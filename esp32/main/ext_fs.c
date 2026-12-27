#include "ext_fs.h"

#include "sensors.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    bool used;
    uint32_t sector;
    uint32_t flags;
    uint32_t pos;
    uint32_t size;
    bool dirty;
    uint8_t *image;
    char name[HOS_FS_NAME_MAX];
} ext_fd_t;

static ext_fd_t s_fds[HOS_FS_MAX_FDS];
static const char *s_error = "";
static bool s_ready = false;

static void set_error(const char *e) { s_error = e ? e : ""; }
const char *ext_fs_last_error(void) { return s_error; }

static uint32_t crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int k = 0; k < 8; ++k) {
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(crc & 1u)));
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static uint32_t rd32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void wr32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static bool name_ok(const char *path)
{
    if (!path || !path[0]) return false;
    size_t n = strlen(path);
    if (n >= HOS_FS_NAME_MAX) return false;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)path[i];
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    if (strcmp(path, ".") == 0 || strcmp(path, "..") == 0) return false;
    return true;
}

static bool read_sector(uint32_t sector, uint8_t *out)
{
    return ext_flash_read(sector * EXT_FLASH_SECTOR_SIZE, out, EXT_FLASH_SECTOR_SIZE);
}

static bool parse_header(const uint8_t *img, char *name, uint32_t *size, uint32_t *crc)
{
    if (img[0] != 'H' || img[1] != 'O' || img[2] != 'S' || img[3] != 'F') return false;
    if (img[6] != 1) return false;
    uint32_t sz = rd32(img + 8);
    if (sz > EXT_FS_MAX_FILE_SIZE) return false;
    uint8_t nlen = img[16];
    if (nlen == 0 || nlen >= HOS_FS_NAME_MAX) return false;
    memcpy(name, img + 17, nlen);
    name[nlen] = '\0';
    if (!name_ok(name)) return false;
    uint32_t stored = rd32(img + 12);
    if (stored != crc32(img + EXT_FS_HEADER_SIZE, sz)) return false;
    if (size) *size = sz;
    if (crc) *crc = stored;
    return true;
}

static void write_header(uint8_t *img, const char *name, uint32_t size)
{
    memset(img, 0xFF, EXT_FS_HEADER_SIZE);
    img[0] = 'H'; img[1] = 'O'; img[2] = 'S'; img[3] = 'F';
    img[4] = 1; img[5] = 0;
    img[6] = 1; img[7] = 0;
    wr32(img + 8, size);
    wr32(img + 12, crc32(img + EXT_FS_HEADER_SIZE, size));
    size_t nlen = strlen(name);
    img[16] = (uint8_t)nlen;
    memcpy(img + 17, name, nlen);
}

static bool flush_fd(ext_fd_t *fd)
{
    if (!fd->dirty) return true;
    write_header(fd->image, fd->name, fd->size);
    if (!ext_flash_erase_sector(fd->sector)) { set_error("erase_failed"); return false; }
    if (!ext_flash_write(fd->sector * EXT_FLASH_SECTOR_SIZE, fd->image, EXT_FLASH_SECTOR_SIZE)) {
        set_error("write_failed");
        return false;
    }
    uint8_t *rb = (uint8_t *)malloc(EXT_FLASH_SECTOR_SIZE);
    if (!rb) { set_error("no_memory"); return false; }
    bool ok = read_sector(fd->sector, rb) && memcmp(rb, fd->image, EXT_FLASH_SECTOR_SIZE) == 0;
    free(rb);
    if (!ok) { set_error("readback_mismatch"); return false; }
    fd->dirty = false;
    return true;
}

static int find_sector_by_name(const char *path, uint8_t *scratch)
{
    for (uint32_t i = 0; i < EXT_FS_SECTORS; ++i) {
        uint32_t sector = EXT_FS_FIRST_SECTOR + i;
        if (!read_sector(sector, scratch)) continue;
        char name[HOS_FS_NAME_MAX];
        if (!parse_header(scratch, name, NULL, NULL)) continue;
        if (strcmp(name, path) == 0) return (int)sector;
    }
    return -1;
}

static int find_free_sector(uint8_t *scratch)
{
    for (uint32_t i = 0; i < EXT_FS_SECTORS; ++i) {
        uint32_t sector = EXT_FS_FIRST_SECTOR + i;
        if (!read_sector(sector, scratch)) continue;
        char name[HOS_FS_NAME_MAX];
        if (!parse_header(scratch, name, NULL, NULL)) return (int)sector;
    }
    return -1;
}

static bool sector_is_open(uint32_t sector)
{
    for (int i = 0; i < (int)HOS_FS_MAX_FDS; ++i) {
        if (s_fds[i].used && s_fds[i].sector == sector) return true;
    }
    return false;
}

static ext_fd_t *get_fd(int fd)
{
    if (fd < 0 || fd >= (int)HOS_FS_MAX_FDS || !s_fds[fd].used) return NULL;
    return &s_fds[fd];
}

void ext_fs_init(void)
{
    for (int i = 0; i < (int)HOS_FS_MAX_FDS; ++i) {
        if (s_fds[i].image) free(s_fds[i].image);
    }
    memset(s_fds, 0, sizeof(s_fds));
    s_ready = true;
    s_error = "";
}

bool ext_fs_format(void)
{
    if (!s_ready) ext_fs_init();
    for (int i = 0; i < (int)HOS_FS_MAX_FDS; ++i) {
        if (s_fds[i].used) { set_error("busy"); return false; }
    }
    for (uint32_t i = 0; i < EXT_FS_SECTORS; ++i) {
        if (!ext_flash_erase_sector(EXT_FS_FIRST_SECTOR + i)) {
            set_error("erase_failed");
            return false;
        }
    }
    set_error("");
    return true;
}

int ext_fs_open(const char *path, uint32_t flags)
{
    if (!s_ready) ext_fs_init();
    if (!name_ok(path)) { set_error("bad_name"); return -1; }
    uint32_t acc = flags & HOS_O_RDWR;
    if (acc != HOS_O_RDONLY && acc != HOS_O_WRONLY && acc != HOS_O_RDWR) { set_error("bad_flags"); return -1; }
    if ((flags & HOS_O_TRUNC) && acc == HOS_O_RDONLY) { set_error("bad_flags"); return -1; }
    int slot = -1;
    for (int i = 0; i < (int)HOS_FS_MAX_FDS; ++i) {
        if (!s_fds[i].used) { slot = i; break; }
    }
    if (slot < 0) { set_error("fds_full"); return -1; }

    uint8_t *scratch = (uint8_t *)malloc(EXT_FLASH_SECTOR_SIZE);
    if (!scratch) { set_error("no_memory"); return -1; }
    int sector = find_sector_by_name(path, scratch);
    bool created = false;
    if (sector < 0) {
        if (!(flags & HOS_O_CREAT) || acc == HOS_O_RDONLY) {
            free(scratch);
            set_error("not_found");
            return -1;
        }
        sector = find_free_sector(scratch);
        if (sector < 0) {
            free(scratch);
            set_error("fs_full");
            return -1;
        }
        memset(scratch, 0xFF, EXT_FLASH_SECTOR_SIZE);
        created = true;
    }
    if (sector_is_open((uint32_t)sector)) {
        free(scratch);
        set_error("already_open");
        return -1;
    }
    uint8_t *image = (uint8_t *)malloc(EXT_FLASH_SECTOR_SIZE);
    if (!image) {
        free(scratch);
        set_error("no_memory");
        return -1;
    }
    memcpy(image, scratch, EXT_FLASH_SECTOR_SIZE);
    free(scratch);

    uint32_t size = 0;
    if (!created) {
        char name[HOS_FS_NAME_MAX];
        if (!parse_header(image, name, &size, NULL)) {
            free(image);
            set_error("corrupt");
            return -1;
        }
    }
    bool dirty = created;
    if (flags & HOS_O_TRUNC) {
        size = 0;
        dirty = true;
    }
    ext_fd_t *f = &s_fds[slot];
    memset(f, 0, sizeof(*f));
    f->used = true;
    f->sector = (uint32_t)sector;
    f->flags = flags;
    f->size = size;
    f->pos = (flags & HOS_O_APPEND) ? size : 0;
    f->dirty = dirty;
    f->image = image;
    snprintf(f->name, sizeof(f->name), "%s", path);
    set_error("");
    return slot;
}

int ext_fs_read(int fd, void *buf, uint32_t len)
{
    ext_fd_t *f = get_fd(fd);
    if (!f || !buf) { set_error("bad_fd"); return -1; }
    if ((f->flags & HOS_O_RDWR) == HOS_O_WRONLY) { set_error("not_readable"); return -1; }
    if (f->pos >= f->size) return 0;
    uint32_t avail = f->size - f->pos;
    if (len > avail) len = avail;
    memcpy(buf, f->image + EXT_FS_HEADER_SIZE + f->pos, len);
    f->pos += len;
    return (int)len;
}

int ext_fs_write(int fd, const void *buf, uint32_t len)
{
    ext_fd_t *f = get_fd(fd);
    if (!f || (!buf && len)) { set_error("bad_fd"); return -1; }
    if ((f->flags & HOS_O_RDWR) == HOS_O_RDONLY) { set_error("not_writable"); return -1; }
    if (f->flags & HOS_O_APPEND) f->pos = f->size;
    if (f->pos > EXT_FS_MAX_FILE_SIZE) { set_error("too_large"); return -1; }
    if (len > EXT_FS_MAX_FILE_SIZE - f->pos) { set_error("too_large"); return -1; }
    if (len == 0) return 0;
    memcpy(f->image + EXT_FS_HEADER_SIZE + f->pos, buf, len);
    f->pos += len;
    if (f->pos > f->size) f->size = f->pos;
    f->dirty = true;
    return (int)len;
}

int ext_fs_seek(int fd, int32_t offset, int whence)
{
    ext_fd_t *f = get_fd(fd);
    if (!f) { set_error("bad_fd"); return -1; }
    int64_t base = 0;
    if (whence == HOS_SEEK_SET) base = 0;
    else if (whence == HOS_SEEK_CUR) base = f->pos;
    else if (whence == HOS_SEEK_END) base = f->size;
    else { set_error("bad_whence"); return -1; }
    int64_t pos = base + offset;
    if (pos < 0 || pos > (int64_t)EXT_FS_MAX_FILE_SIZE) { set_error("bad_offset"); return -1; }
    f->pos = (uint32_t)pos;
    return (int)f->pos;
}

int ext_fs_close(int fd)
{
    ext_fd_t *f = get_fd(fd);
    if (!f) { set_error("bad_fd"); return -1; }
    bool ok = flush_fd(f);
    free(f->image);
    memset(f, 0, sizeof(*f));
    if (ok) set_error("");
    return ok ? 0 : -1;
}

static int nth_file(uint32_t index, uint8_t *scratch, uint32_t *sector_out, char *name, uint32_t *size, uint32_t *crc)
{
    uint32_t seen = 0;
    for (uint32_t i = 0; i < EXT_FS_SECTORS; ++i) {
        uint32_t sector = EXT_FS_FIRST_SECTOR + i;
        if (!read_sector(sector, scratch)) continue;
        if (!parse_header(scratch, name, size, crc)) continue;
        if (seen == index) {
            if (sector_out) *sector_out = sector;
            return 1;
        }
        seen++;
    }
    return 0;
}

int ext_fs_list(uint32_t index, hos_fs_entry_t *out)
{
    if (!s_ready) ext_fs_init();
    if (!out) { set_error("bad_arg"); return -1; }
    uint8_t *scratch = (uint8_t *)malloc(EXT_FLASH_SECTOR_SIZE);
    if (!scratch) { set_error("no_memory"); return -1; }
    char name[HOS_FS_NAME_MAX];
    uint32_t size = 0, crc = 0;
    int found = nth_file(index, scratch, NULL, name, &size, &crc);
    free(scratch);
    if (found <= 0) return 0;
    memset(out, 0, sizeof(*out));
    snprintf(out->name, sizeof(out->name), "%s", name);
    out->size = size;
    out->crc32 = crc;
    return 1;
}

int ext_fs_stat(const char *path, hos_fs_entry_t *out)
{
    if (!s_ready) ext_fs_init();
    if (!name_ok(path) || !out) { set_error("bad_name"); return -1; }
    for (int i = 0; i < (int)HOS_FS_MAX_FDS; ++i) {
        if (s_fds[i].used && strcmp(s_fds[i].name, path) == 0) {
            memset(out, 0, sizeof(*out));
            snprintf(out->name, sizeof(out->name), "%s", path);
            out->size = s_fds[i].size;
            out->crc32 = crc32(s_fds[i].image + EXT_FS_HEADER_SIZE, s_fds[i].size);
            return 0;
        }
    }
    uint8_t *scratch = (uint8_t *)malloc(EXT_FLASH_SECTOR_SIZE);
    if (!scratch) { set_error("no_memory"); return -1; }
    int sector = find_sector_by_name(path, scratch);
    if (sector < 0) {
        free(scratch);
        set_error("not_found");
        return -1;
    }
    char name[HOS_FS_NAME_MAX];
    uint32_t size = 0, crc = 0;
    parse_header(scratch, name, &size, &crc);
    free(scratch);
    memset(out, 0, sizeof(*out));
    snprintf(out->name, sizeof(out->name), "%s", name);
    out->size = size;
    out->crc32 = crc;
    return 0;
}

int ext_fs_delete(const char *path)
{
    if (!s_ready) ext_fs_init();
    if (!name_ok(path)) { set_error("bad_name"); return -1; }
    for (int i = 0; i < (int)HOS_FS_MAX_FDS; ++i) {
        if (s_fds[i].used && strcmp(s_fds[i].name, path) == 0) {
            set_error("already_open");
            return -1;
        }
    }
    uint8_t *scratch = (uint8_t *)malloc(EXT_FLASH_SECTOR_SIZE);
    if (!scratch) { set_error("no_memory"); return -1; }
    int sector = find_sector_by_name(path, scratch);
    free(scratch);
    if (sector < 0) { set_error("not_found"); return -1; }
    if (!ext_flash_erase_sector((uint32_t)sector)) { set_error("erase_failed"); return -1; }
    set_error("");
    return 0;
}

uint32_t ext_fs_close_all(bool flush_dirty)
{
    uint32_t n = 0;
    for (int i = 0; i < (int)HOS_FS_MAX_FDS; ++i) {
        if (!s_fds[i].used) continue;
        if (flush_dirty) flush_fd(&s_fds[i]);
        free(s_fds[i].image);
        memset(&s_fds[i], 0, sizeof(s_fds[i]));
        n++;
    }
    return n;
}

int ext_fs_open_fd_count(void)
{
    int n = 0;
    for (int i = 0; i < (int)HOS_FS_MAX_FDS; ++i) n += s_fds[i].used ? 1 : 0;
    return n;
}

int ext_fs_file_count(void)
{
    if (!s_ready) ext_fs_init();
    uint8_t *scratch = (uint8_t *)malloc(EXT_FLASH_SECTOR_SIZE);
    if (!scratch) return 0;
    int n = 0;
    for (uint32_t i = 0; i < EXT_FS_SECTORS; ++i) {
        if (!read_sector(EXT_FS_FIRST_SECTOR + i, scratch)) continue;
        char name[HOS_FS_NAME_MAX];
        if (parse_header(scratch, name, NULL, NULL)) n++;
    }
    free(scratch);
    return n;
}
