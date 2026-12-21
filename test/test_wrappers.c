/*
 * The HIP wrappers of libamvgpu_audit.c, called with stubs in place of the
 * runtime.
 *
 * Build and run:
 *   gcc -O2 -pthread -o test_wrappers test_wrappers.c \
 *       ../src/multiprocess/hip_multiprocess_memory_limit.c && ./test_wrappers
 */

#include "../src/hip/libamvgpu_audit.c"

#include <assert.h>

#define MB (1ULL << 20)

/* HIP accepts NULL for either value. */
static hipError_t stub_mem_get_info(size_t *free_mem, size_t *total_mem) {
    if (free_mem != NULL)
        *free_mem = 16384 * MB;
    if (total_mem != NULL)
        *total_mem = 16384 * MB;
    return hipSuccess;
}

static void test_mem_get_info(void) {
    size_t free_mem = 0, total_mem = 0;
    assert(wrap_hipMemGetInfo(&free_mem, NULL) == hipSuccess);
    assert(free_mem == 1024 * MB);
    assert(wrap_hipMemGetInfo(NULL, &total_mem) == hipSuccess);
    assert(total_mem == 1024 * MB);
    assert(wrap_hipMemGetInfo(NULL, NULL) == hipSuccess);
}

int main(void) {
    char cache[] = "/tmp/test_wrappers_XXXXXX";
    int fd = mkstemp(cache);
    assert(fd >= 0);
    close(fd);
    unlink(cache);
    setenv("HIP_DEVICE_MEMORY_SHARED_CACHE", cache, 1);
    setenv("HIP_DEVICE_MEMORY_LIMIT_0", "1024m", 1);
    real_getenv = getenv;
    real_hipMemGetInfo = stub_mem_get_info;

    test_mem_get_info();

    unlink(cache);
    printf("  PASS: wrappers\n");
    return 0;
}
