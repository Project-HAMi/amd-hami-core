/*
 * Names of the per-device memory limit variables, HIP_DEVICE_MEMORY_LIMIT_<i>
 * and the CUDA_DEVICE_MEMORY_LIMIT_<i> spelling, for 0 <= i < HIP_MAX_DEVICES.
 * read_memory_limits() reads the HIP ones for every device, so the restore
 * list in libamvgpu_audit.c cannot name a fixed handful of indexes. Kept free
 * of I/O so it can be unit tested (test/test_device_limit_env.c).
 */
#ifndef DEVICE_LIMIT_ENV_H
#define DEVICE_LIMIT_ENV_H

#include <stddef.h>
#include <stdio.h>
#include <string.h>

/* Prefixes of the per-device limit variables, HIP family first. */
static const char *const device_limit_env_prefixes[] = {
    "HIP_DEVICE_MEMORY_LIMIT_",
    "CUDA_DEVICE_MEMORY_LIMIT_",
    NULL
};

/* Write PREFIX<dev> to buf. Returns -1 when it does not fit (no truncation). */
static inline int device_limit_env_name(char *buf, size_t cap, const char *prefix, int dev) {
    int n = snprintf(buf, cap, "%s%d", prefix, dev);
    if (n < 0 || (size_t)n >= cap)
        return -1;
    return 0;
}

/* Search a null-separated environ buffer for NAME=VALUE; NULL when absent. */
static inline const char *device_limit_env_lookup(const char *buf, size_t len,
                                                  const char *name) {
    size_t name_len = strlen(name);
    const char *end = buf + len;
    const char *p = buf;

    while (p < end) {
        if (strncmp(p, name, name_len) == 0 && p[name_len] == '=')
            return p + name_len + 1;
        p += strlen(p) + 1;
    }
    return NULL;
}

/*
 * Call CB for every per-device limit variable present in a null-separated
 * environ buffer, HIP family first and ascending device index within it. CB
 * returns 0 to keep scanning, non-zero to stop. max_devices bounds the
 * indexes, so HIP_DEVICE_MEMORY_LIMIT_70 is not read as device 7.
 * Returns the number of variables found.
 */
typedef int (*device_limit_env_cb)(const char *name, const char *value, void *ctx);

static inline int device_limit_env_scan(const char *buf, size_t len, int max_devices,
                                        device_limit_env_cb cb, void *ctx) {
    char key[64];
    int found = 0;

    if (buf == NULL || len == 0 || max_devices <= 0)
        return 0;

    for (const char *const *pp = device_limit_env_prefixes; *pp != NULL; pp++) {
        for (int dev = 0; dev < max_devices; dev++) {
            if (device_limit_env_name(key, sizeof(key), *pp, dev) != 0)
                continue;
            const char *val = device_limit_env_lookup(buf, len, key);
            if (val == NULL)
                continue;
            found++;
            if (cb != NULL && cb(key, val, ctx) != 0)
                return found;
        }
    }

    return found;
}

#endif /* DEVICE_LIMIT_ENV_H */
