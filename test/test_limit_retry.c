/*
 * hip_shrreg_init() retries reading the limits when they show up after the
 * shared region was created. The retry must fire for ANY limit variable
 * read_memory_limits() reads, not only HIP_DEVICE_MEMORY_LIMIT_0: a pod may
 * set just the global HIP_DEVICE_MEMORY_LIMIT, or just the limit of a device
 * other than 0.
 *
 * The retry is guarded by process-wide state, so each scenario runs in its own
 * forked child: the parent never touches the library, so every child starts
 * from the same uninitialized state.
 *
 * Build and run:
 *   gcc -O2 -pthread -o test_limit_retry test_limit_retry.c \
 *       ../src/multiprocess/hip_multiprocess_memory_limit.c && ./test_limit_retry
 */

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "../src/multiprocess/hip_multiprocess_memory_limit.h"

/* The CI runner may export limits of its own; start from an empty set. */
static void clear_limits(void) {
    char name[64];

    unsetenv("HIP_DEVICE_MEMORY_LIMIT");
    for (int i = 0; i < HIP_MAX_DEVICES; i++) {
        snprintf(name, sizeof(name), "HIP_DEVICE_MEMORY_LIMIT_%d", i);
        unsetenv(name);
    }
}

/*
 * Create the region with no limit in the environment (which arms the retry),
 * then export the scenario's limit and check the next init picks it up.
 */
static int run_scenario(const char *scenario) {
    char cache[] = "/tmp/test_limit_retry_XXXXXX";
    int fd = mkstemp(cache);
    assert(fd >= 0);
    close(fd);
    unlink(cache);
    setenv("HIP_DEVICE_MEMORY_SHARED_CACHE", cache, 1);
    clear_limits();

    assert(hip_shrreg_init() == 0);
    assert(hip_get_device_memory_limit(0) == 0);

    if (strcmp(scenario, "global") == 0) {
        /* HIP_DEVICE_MEMORY_LIMIT without _0: the global limit applies to
         * every device. */
        setenv("HIP_DEVICE_MEMORY_LIMIT", "1g", 1);
        assert(hip_shrreg_init() == 0);
        assert(hip_get_device_memory_limit(0) == 1ULL << 30);
        assert(hip_get_device_memory_limit(1) == 1ULL << 30);
        assert(hip_get_device_memory_limit(HIP_MAX_DEVICES - 1) == 1ULL << 30);
    } else if (strcmp(scenario, "device1") == 0) {
        /* Only device 1 has a limit; device 0 stays unlimited. */
        setenv("HIP_DEVICE_MEMORY_LIMIT_1", "2g", 1);
        assert(hip_shrreg_init() == 0);
        assert(hip_get_device_memory_limit(1) == 2ULL << 30);
        assert(hip_get_device_memory_limit(0) == 0);
    } else if (strcmp(scenario, "empty_global") == 0) {
        /* An empty global value must keep the retry armed until a real limit appears. */
        setenv("HIP_DEVICE_MEMORY_LIMIT", "", 1);
        assert(hip_shrreg_init() == 0);
        assert(hip_get_device_memory_limit(0) == 0);
        setenv("HIP_DEVICE_MEMORY_LIMIT", "1g", 1);
        assert(hip_shrreg_init() == 0);
        assert(hip_get_device_memory_limit(0) == 1ULL << 30);
    } else {
        /* An invalid placeholder must leave retry armed until a valid limit appears. */
        assert(strcmp(scenario, "invalid_then_valid") == 0);
        setenv("HIP_DEVICE_MEMORY_LIMIT_2", "bogus", 1);
        assert(hip_shrreg_init() == 0);
        assert(hip_get_device_memory_limit(2) == 0);
        setenv("HIP_DEVICE_MEMORY_LIMIT_2", "3g", 1);
        assert(hip_shrreg_init() == 0);
        assert(hip_get_device_memory_limit(2) == 3ULL << 30);
    }

    unlink(cache);
    return 0;
}

int main(void) {
    const char *scenarios[] = {"global", "device1", "empty_global", "invalid_then_valid"};
    for (size_t i = 0; i < sizeof(scenarios) / sizeof(scenarios[0]); i++) {
        pid_t pid = fork();
        assert(pid >= 0);
        if (pid == 0)
            _exit(run_scenario(scenarios[i]));
        int status = 0;
        assert(waitpid(pid, &status, 0) == pid);
        assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }

    printf("  PASS: limit_retry (global and non-zero device limits both retry)\n");
    return 0;
}
