/*
 * Restoring the per-device memory limits for every device, not only the
 * devices 0 and 1 the old static list named. A TP=4/TP=8 pod sets
 * HIP_DEVICE_MEMORY_LIMIT_<i> for each GPU it binds.
 *
 * Build and run:
 *   gcc -o test_device_limit_env test_device_limit_env.c && ./test_device_limit_env
 */

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/hip/device_limit_env.h"
#include "../src/multiprocess/hip_multiprocess_memory_limit.h"

#define MAX_SEEN 4

struct seen {
    int count;
    char name[MAX_SEEN][64];
    char value[MAX_SEEN][64];
};

/* Same shape as libamvgpu_audit.c's restore callback: collect, keep going. */
static int collect(const char *name, const char *value, void *ctx) {
    struct seen *s = ctx;

    assert(s->count < MAX_SEEN);
    snprintf(s->name[s->count], sizeof(s->name[0]), "%s", name);
    snprintf(s->value[s->count], sizeof(s->value[0]), "%s", value);
    s->count++;
    return 0;
}

/* The production callback in libamvgpu_audit.c: setenv() what is missing. */
static int restore(const char *name, const char *value, void *ctx) {
    int *restored = ctx;

    if (getenv(name) != NULL)
        return 0;
    assert(setenv(name, value, 0) == 0);
    (*restored)++;
    return 0;
}

/*
 * Scan a copy of TEXT that is exactly LEN bytes long, with no NUL of its own
 * past that: the heap allocation ends there, so AddressSanitizer fails the
 * test on any read at or after buf + len.
 */
static int scan_exact(const char *text, size_t len, int max_devices,
                      device_limit_env_cb cb, void *ctx) {
    char *buf = malloc(len > 0 ? len : 1);
    int found;

    assert(buf != NULL);
    if (len > 0)
        memcpy(buf, text, len);
    found = device_limit_env_scan(buf, len, max_devices, cb, ctx);
    free(buf);
    return found;
}

int main(void) {
    char key[64];

    /* The names read_memory_limits() reads for devices 2 and 7, and the
     * CUDA spelling of device 2's limit. */
    assert(device_limit_env_name(key, sizeof(key), "HIP_DEVICE_MEMORY_LIMIT_", 2) == 0);
    assert(strcmp(key, "HIP_DEVICE_MEMORY_LIMIT_2") == 0);
    assert(device_limit_env_name(key, sizeof(key), "HIP_DEVICE_MEMORY_LIMIT_", 7) == 0);
    assert(strcmp(key, "HIP_DEVICE_MEMORY_LIMIT_7") == 0);
    assert(device_limit_env_name(key, sizeof(key), "HIP_DEVICE_MEMORY_LIMIT_",
                                 HIP_MAX_DEVICES - 1) == 0);
    assert(strcmp(key, "HIP_DEVICE_MEMORY_LIMIT_63") == 0);
    assert(device_limit_env_name(key, sizeof(key), "CUDA_DEVICE_MEMORY_LIMIT_", 2) == 0);
    assert(strcmp(key, "CUDA_DEVICE_MEMORY_LIMIT_2") == 0);
    /* A buffer too small for the name is reported, never silently truncated. */
    assert(device_limit_env_name(key, 8, "HIP_DEVICE_MEMORY_LIMIT_", 2) == -1);

    /* The pod environment of a TP=8 container. */
    static const char env[] =
        "PATH=/usr/bin\0"
        "HIP_DEVICE_MEMORY_LIMIT_2=8G\0"
        "HIP_DEVICE_MEMORY_LIMIT_7=16G\0"
        "CUDA_DEVICE_MEMORY_LIMIT_2=8G\0"
        "HIP_DEVICE_MEMORY_LIMIT_70=1G\0"   /* index outside HIP_MAX_DEVICES */
        "HIP_DEVICE_MEMORY_LIMIT_3\0";      /* no '=': not a variable */
    struct seen s = {0};

    assert(device_limit_env_scan(env, sizeof(env) - 1, HIP_MAX_DEVICES,
                                 collect, &s) == 3);
    assert(s.count == 3);
    assert(strcmp(s.name[0], "HIP_DEVICE_MEMORY_LIMIT_2") == 0);
    assert(strcmp(s.value[0], "8G") == 0);
    assert(strcmp(s.name[1], "HIP_DEVICE_MEMORY_LIMIT_7") == 0);
    assert(strcmp(s.value[1], "16G") == 0);
    assert(strcmp(s.name[2], "CUDA_DEVICE_MEMORY_LIMIT_2") == 0);
    assert(strcmp(s.value[2], "8G") == 0);
    /* A callback is optional: the count alone is what a presence check needs. */
    assert(device_limit_env_scan(env, sizeof(env) - 1, HIP_MAX_DEVICES,
                                 NULL, NULL) == 3);

    /* No limit in the pod environment: nothing to restore. */
    static const char none[] = "PATH=/usr/bin\0HOME=/root\0";
    struct seen empty = {0};
    assert(device_limit_env_scan(none, sizeof(none) - 1, HIP_MAX_DEVICES,
                                 collect, &empty) == 0);
    assert(empty.count == 0);

    /* Index boundaries and suffixes: device 0 and device HIP_MAX_DEVICES - 1
     * are read, HIP_MAX_DEVICES is off by one, and a suffix that is not a
     * strict non-negative integer is not a device index. */
    static const char bounds[] =
        "HIP_DEVICE_MEMORY_LIMIT_0=1G\0"
        "HIP_DEVICE_MEMORY_LIMIT_63=2G\0"
        "HIP_DEVICE_MEMORY_LIMIT_64=3G\0"
        "HIP_DEVICE_MEMORY_LIMIT_00=4G\0"
        "HIP_DEVICE_MEMORY_LIMIT_01=5G\0"
        "HIP_DEVICE_MEMORY_LIMIT_1a=6G\0"
        "HIP_DEVICE_MEMORY_LIMIT_=7G\0"
        "HIP_DEVICE_MEMORY_LIMIT=8G\0"
        "CUDA_DEVICE_MEMORY_LIMIT_63=9G\0";
    struct seen b = {0};

    assert(device_limit_env_scan(bounds, sizeof(bounds) - 1, HIP_MAX_DEVICES,
                                 collect, &b) == 3);
    assert(b.count == 3);
    assert(strcmp(b.name[0], "HIP_DEVICE_MEMORY_LIMIT_0") == 0);
    assert(strcmp(b.value[0], "1G") == 0);
    assert(strcmp(b.name[1], "HIP_DEVICE_MEMORY_LIMIT_63") == 0);
    assert(strcmp(b.value[1], "2G") == 0);
    assert(strcmp(b.name[2], "CUDA_DEVICE_MEMORY_LIMIT_63") == 0);
    assert(strcmp(b.value[2], "9G") == 0);

    /* A smaller device count leaves the higher indexes alone. */
    struct seen narrow = {0};
    assert(device_limit_env_scan(bounds, sizeof(bounds) - 1, 8,
                                 collect, &narrow) == 1);
    assert(narrow.count == 1);
    assert(strcmp(narrow.name[0], "HIP_DEVICE_MEMORY_LIMIT_0") == 0);

    /* Degenerate inputs are ignored rather than read past. */
    assert(device_limit_env_scan(NULL, 0, HIP_MAX_DEVICES, collect, &empty) == 0);
    assert(device_limit_env_scan(env, 0, HIP_MAX_DEVICES, collect, &empty) == 0);
    assert(device_limit_env_scan(env, sizeof(env) - 1, 0, collect, &empty) == 0);
    assert(empty.count == 0);

    /*
     * A buffer whose last entry has no NUL terminator: /proc/environ entries
     * are NUL separated, but the value of such an entry runs to the end of the
     * buffer, so it is skipped instead of being handed out as a value that is
     * not terminated. Exact-size heap copies, so ASan proves nothing is read
     * at or past buf + len.
     */
    static const char unterminated[] = "HIP_DEVICE_MEMORY_LIMIT_2=8G";
    static const char partial[] = "HIP_DEVICE_MEMORY_LIMIT_2=8G\0CUDA_DEVICE_MEMORY_LIMIT_1=4G";
    struct seen tail = {0};

    assert(scan_exact(unterminated, sizeof(unterminated) - 1, HIP_MAX_DEVICES,
                      collect, &tail) == 0);
    assert(tail.count == 0);
    assert(scan_exact(partial, sizeof(partial) - 1, HIP_MAX_DEVICES,
                      collect, &tail) == 1);
    assert(tail.count == 1);
    assert(strcmp(tail.name[0], "HIP_DEVICE_MEMORY_LIMIT_2") == 0);
    assert(strcmp(tail.value[0], "8G") == 0);
    /* The same entry with its terminator present is read. */
    static const char terminated[] = "HIP_DEVICE_MEMORY_LIMIT_2=8G\0";
    assert(scan_exact(terminated, sizeof(terminated) - 1, HIP_MAX_DEVICES,
                      collect, &tail) == 1);
    assert(tail.count == 2);

    /* And the restore itself: the child process of a TP=8 pod gets the
     * limits of devices 2 and 7 back, without overwriting one it kept. */
    unsetenv("HIP_DEVICE_MEMORY_LIMIT_2");
    unsetenv("HIP_DEVICE_MEMORY_LIMIT_7");
    unsetenv("CUDA_DEVICE_MEMORY_LIMIT_2");
    setenv("HIP_DEVICE_MEMORY_LIMIT_7", "32G", 1);
    int restored = 0;
    assert(device_limit_env_scan(env, sizeof(env) - 1, HIP_MAX_DEVICES,
                                 restore, &restored) == 3);
    assert(restored == 2);  /* device 7 was already present */
    assert(strcmp(getenv("HIP_DEVICE_MEMORY_LIMIT_2"), "8G") == 0);
    assert(strcmp(getenv("HIP_DEVICE_MEMORY_LIMIT_7"), "32G") == 0);
    assert(strcmp(getenv("CUDA_DEVICE_MEMORY_LIMIT_2"), "8G") == 0);
    /* Index 70 is not a device of this array and must not be restored. */
    assert(getenv("HIP_DEVICE_MEMORY_LIMIT_70") == NULL);
    assert(getenv("HIP_DEVICE_MEMORY_LIMIT_3") == NULL);

    printf("  PASS: device_limit_env (device 2, 7 and CUDA_DEVICE_MEMORY_LIMIT_2 restored)\n");
    return 0;
}
