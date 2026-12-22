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
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "../src/multiprocess/hip_multiprocess_memory_limit.h"

/* Read the process's kernel read-syscall counter (syscr) in one read() call. */
static unsigned long long read_syscr(void) {
    char buf[512];
    int fd = open("/proc/self/io", O_RDONLY);
    assert(fd >= 0);
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    assert(n > 0);
    buf[n] = '\0';
    char *p = strstr(buf, "syscr:");
    assert(p != NULL);
    return strtoull(p + 6, NULL, 10);
}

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
    } else if (strcmp(scenario, "no_proc_reread_creator") == 0) {
        /* Measure the syscr cost of read_syscr() itself, then prove repeated
         * hip_shrreg_init() calls with no limit do zero read() syscalls, and
         * a later environ limit is still picked up without re-reading /proc. */
        unsigned long long s0 = read_syscr();
        unsigned long long s1 = read_syscr();
        unsigned long long self_cost = s1 - s0;

        unsigned long long before = read_syscr();
        for (int i = 0; i < 200; i++)
            assert(hip_shrreg_init() == 0);
        unsigned long long after = read_syscr();
        assert(after - before == self_cost);
        assert(hip_get_device_memory_limit(0) == 0);

        setenv("HIP_DEVICE_MEMORY_LIMIT", "1g", 1);
        before = read_syscr();
        assert(hip_shrreg_init() == 0);
        after = read_syscr();
        assert(after - before == self_cost);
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

/*
 * Attaching to an existing unlimited region must also read /proc at most once
 * in the attaching process, then make zero read() syscalls on repeated calls.
 */
static void test_attacher_no_proc_reread(void) {
    char cache[] = "/tmp/test_limit_retry_attach_XXXXXX";
    int fd = mkstemp(cache);
    assert(fd >= 0);
    close(fd);
    unlink(cache);

    /* Child 1 creates the shared region with no limits. */
    pid_t p1 = fork();
    assert(p1 >= 0);
    if (p1 == 0) {
        setenv("HIP_DEVICE_MEMORY_SHARED_CACHE", cache, 1);
        clear_limits();
        assert(hip_shrreg_init() == 0);
        assert(hip_get_device_memory_limit(0) == 0);
        _exit(0);
    }
    int status = 0;
    assert(waitpid(p1, &status, 0) == p1);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);

    /* Child 2 attaches to the existing unlimited region and checks syscr. */
    pid_t p2 = fork();
    assert(p2 >= 0);
    if (p2 == 0) {
        setenv("HIP_DEVICE_MEMORY_SHARED_CACHE", cache, 1);
        clear_limits();
        assert(hip_shrreg_init() == 0);
        assert(hip_get_device_memory_limit(0) == 0);

        unsigned long long s0 = read_syscr();
        unsigned long long s1 = read_syscr();
        unsigned long long self_cost = s1 - s0;

        unsigned long long before = read_syscr();
        for (int i = 0; i < 200; i++)
            assert(hip_shrreg_init() == 0);
        unsigned long long after = read_syscr();
        assert(after - before == self_cost);

        setenv("HIP_DEVICE_MEMORY_LIMIT_1", "2g", 1);
        before = read_syscr();
        assert(hip_shrreg_init() == 0);
        after = read_syscr();
        assert(after - before == self_cost);
        assert(hip_get_device_memory_limit(1) == 2ULL << 30);
        assert(hip_get_device_memory_limit(0) == 0);
        _exit(0);
    }
    assert(waitpid(p2, &status, 0) == p2);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    unlink(cache);
}

/*
 * A process whose limit is only in /proc/self/environ must apply it when it
 * attaches to an unlimited region, also when the cache path came from /proc.
 */
static void test_attacher_proc_only(char **argv) {
    char cache[] = "HIP_DEVICE_MEMORY_SHARED_CACHE=/tmp/test_limit_retry_proc_XXXXXX";
    char *path = strchr(cache, '=') + 1;
    int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    unlink(path);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        setenv("HIP_DEVICE_MEMORY_SHARED_CACHE", path, 1);
        assert(hip_shrreg_init() == 0);
        _exit(hip_get_device_memory_limit(1) == 0 ? 0 : 1);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);

    pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        char *envp[] = {cache, "HIP_DEVICE_MEMORY_LIMIT_1=2g", "TEST_LIMIT_RETRY_PROC_ONLY=1", NULL};
        execve("/proc/self/exe", argv, envp);
        _exit(1);
    }
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    unlink(path);
}

int main(int argc, char **argv) {
    (void)argc;
    if (getenv("TEST_LIMIT_RETRY_PROC_ONLY") != NULL) {
        unsetenv("HIP_DEVICE_MEMORY_SHARED_CACHE");
        clear_limits();
        assert(hip_shrreg_init() == 0);
        return hip_get_device_memory_limit(1) == 2ULL << 30 ? 0 : 1;
    }
    /* An inherited limit stays in /proc/self/environ after unsetenv(), so
     * start over once without it. */
    if (getenv("TEST_LIMIT_RETRY_CLEAN") == NULL) {
        clear_limits();
        setenv("TEST_LIMIT_RETRY_CLEAN", "1", 1);
        execv("/proc/self/exe", argv);
        assert(!"execv failed");
    }

    const char *scenarios[] = {
        "global",
        "device1",
        "empty_global",
        "invalid_then_valid",
        "no_proc_reread_creator",
    };
    for (size_t i = 0; i < sizeof(scenarios) / sizeof(scenarios[0]); i++) {
        pid_t pid = fork();
        assert(pid >= 0);
        if (pid == 0)
            _exit(run_scenario(scenarios[i]));
        int status = 0;
        assert(waitpid(pid, &status, 0) == pid);
        assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    test_attacher_no_proc_reread();
    test_attacher_proc_only(argv);

    printf("  PASS: limit_retry (global, non-zero device, and once-per-process /proc scan)\n");
    return 0;
}
