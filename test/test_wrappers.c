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
#include <sys/wait.h>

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

/* HIP returns success and NULL for a zero size and leaves the pitch unset. */
static hipError_t stub_malloc(void **ptr, size_t size) {
    *ptr = size > 0 ? malloc(1) : NULL;
    return hipSuccess;
}

static hipError_t stub_malloc_pitch(void **ptr, size_t *pitch, size_t width, size_t height) {
    if (width * height > 0)
        *pitch = 256;
    return stub_malloc(ptr, width * height);
}

static hipError_t stub_free(void *ptr) {
    free(ptr);
    return hipSuccess;
}

static void test_zero_size(void) {
    void *ptr = &ptr;
    size_t pitch = 4096 * MB, free_mem = 0;
    assert(wrap_hipMalloc(&ptr, 0) == hipSuccess && ptr == NULL);
    ptr = &ptr;
    assert(wrap_hipMallocPitch(&ptr, &pitch, 0, 4) == hipSuccess && ptr == NULL);

    /* A real allocation is still accounted. */
    assert(wrap_hipMalloc(&ptr, 600 * MB) == hipSuccess && ptr != NULL);
    void *second = NULL;
    assert(wrap_hipMalloc(&second, 600 * MB) == hipErrorOutOfMemory);
    assert(wrap_hipFree(ptr) == hipSuccess);
    assert(wrap_hipMemGetInfo(&free_mem, NULL) == hipSuccess && free_mem == 1024 * MB);
}

/* A worker that sees only GPU 1 is held to the limit of GPU 1. */
static void test_visible_devices(const char *name, const char *value) {
    int status = 0;
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        size_t total_mem = 0;
        setenv(name, value, 1);
        _exit(wrap_hipMemGetInfo(NULL, &total_mem) != hipSuccess || total_mem != 2048 * MB);
    }
    assert(waitpid(pid, &status, 0) == pid);
    assert(status == 0);
}

int main(void) {
    char cache[] = "/tmp/test_wrappers_XXXXXX";
    int fd = mkstemp(cache);
    assert(fd >= 0);
    close(fd);
    unlink(cache);
    setenv("HIP_DEVICE_MEMORY_SHARED_CACHE", cache, 1);
    setenv("HIP_DEVICE_MEMORY_LIMIT_0", "1024m", 1);
    setenv("HIP_DEVICE_MEMORY_LIMIT_1", "2048m", 1);
    unsetenv("HIP_VISIBLE_DEVICES");
    unsetenv("CUDA_VISIBLE_DEVICES");
    unsetenv("ROCR_VISIBLE_DEVICES");
    /* The environment of the pod, as if read from /proc/1/environ. */
    static char pod_env[] = "ROCR_VISIBLE_DEVICES=GPU-a,GPU-b";
    proc1_environ_buf = pod_env;
    proc1_environ_len = sizeof(pod_env);
    proc1_environ_state = 1;
    real_getenv = getenv;
    real_hipMemGetInfo = stub_mem_get_info;
    real_hipMalloc = stub_malloc;
    real_hipMallocPitch = stub_malloc_pitch;
    real_hipFree = stub_free;

    test_visible_devices("HIP_VISIBLE_DEVICES", "1");
    test_visible_devices("ROCR_VISIBLE_DEVICES", "GPU-b");
    test_mem_get_info();
    test_zero_size();

    unlink(cache);
    printf("  PASS: wrappers\n");
    return 0;
}
