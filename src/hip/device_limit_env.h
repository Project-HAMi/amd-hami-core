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

typedef int (*device_limit_env_cb)(const char *name, const char *value, void *ctx);

/*
 * Match one environ entry, P up to the NUL at ENTRY_END, as PREFIX<dev>=VALUE
 * with 0 <= dev < max_devices. On a match *NAME_LEN is the length of the
 * PREFIX<dev> part and *VALUE points at the NUL-terminated value, and 1 is
 * returned; 0 otherwise. The suffix parses as a strict non-negative base 10
 * integer: an empty suffix ("_=") or a leading zero ("_00", "_01") is not a
 * device index, so nothing here can be mistaken for device 0 or 1.
 */
static inline int device_limit_env_entry(const char *p, const char *entry_end,
                                         int max_devices, size_t *name_len,
                                         const char **value) {
    for (const char *const *pp = device_limit_env_prefixes; *pp != NULL; pp++) {
        size_t prefix_len = strlen(*pp);
        const char *q;
        size_t digits = 0;
        int dev = 0;

        if ((size_t)(entry_end - p) <= prefix_len || memcmp(p, *pp, prefix_len) != 0)
            continue;

        q = p + prefix_len;
        if (*q < '0' || *q > '9')
            continue;
        if (*q == '0' && q + 1 < entry_end && q[1] >= '0' && q[1] <= '9')
            continue;
        /* Three digits are already past HIP_MAX_DEVICES, so this cannot overflow. */
        while (q + digits < entry_end && digits < 3 &&
               q[digits] >= '0' && q[digits] <= '9') {
            dev = dev * 10 + (q[digits] - '0');
            digits++;
        }
        if (q + digits >= entry_end || q[digits] != '=' || dev >= max_devices)
            continue;
        *name_len = prefix_len + digits;
        *value = q + digits + 1;
        return 1;
    }

    return 0;
}

/*
 * Call CB for every per-device limit variable present in a null-separated
 * environ buffer, in buffer order. CB returns 0 to keep scanning, non-zero to
 * stop. max_devices bounds the indexes, so HIP_DEVICE_MEMORY_LIMIT_70 is not
 * read as device 7. One O(len) pass: every read is bounded by buf + len, and a
 * trailing entry without a NUL terminator is skipped rather than handed out
 * with a value that may run past the buffer. Returns the number of variables
 * found.
 */
static inline int device_limit_env_scan(const char *buf, size_t len, int max_devices,
                                        device_limit_env_cb cb, void *ctx) {
    const char *end;
    const char *p;
    int found = 0;

    if (buf == NULL || len == 0 || max_devices <= 0)
        return 0;

    end = buf + len;
    p = buf;
    while (p < end) {
        const char *nul = memchr(p, '\0', (size_t)(end - p));
        const char *value = NULL;
        size_t name_len = 0;
        char name[64];

        if (nul == NULL)
            break;  /* no terminator: no value to hand out */
        if (device_limit_env_entry(p, nul, max_devices, &name_len, &value) &&
            name_len < sizeof(name)) {
            memcpy(name, p, name_len);
            name[name_len] = '\0';
            found++;
            if (cb != NULL && cb(name, value, ctx) != 0)
                return found;
        }
        p = nul + 1;
    }

    return found;
}

#endif /* DEVICE_LIMIT_ENV_H */
