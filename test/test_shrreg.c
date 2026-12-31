/*
 * Shared region recovery tests: a slot left by an earlier process with our
 * pid, a forked child, slots of zombies, a reused pid, a signal during the
 * wait for the lock, and a lock whose owner died. The last takes one lock
 * timeout (SEM_LOCK_TIMEOUT_SEC).
 *
 * Build and run:
 *   gcc -O2 -pthread -o test_shrreg test_shrreg.c \
 *       ../src/multiprocess/hip_multiprocess_memory_limit.c && ./test_shrreg
 */

#define _GNU_SOURCE
#include <assert.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include "../src/multiprocess/hip_multiprocess_memory_limit.h"

static void *lock_unlock(void *arg) {
    (void)arg;
    assert(hip_shrreg_lock() == 0);
    hip_shrreg_unlock();
    return NULL;
}

static void *sleeper(void *arg) {
    (void)arg;
    pause();
    return NULL;
}

/* Fork a child that becomes a zombie, or one whose main thread alone exits,
 * and return its pid once /proc shows state Z. */
static pid_t zombie(int keep_thread) {
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        pthread_t t;
        if (!keep_thread)
            _exit(0);
        pthread_create(&t, NULL, sleeper, NULL);
        pthread_exit(NULL);
    }
    char path[64], state = 0;
    snprintf(path, sizeof(path), "/proc/%d/stat", pid);
    for (int i = 0; i < 500 && state != 'Z'; i++) {
        usleep(10000);
        FILE *f = fopen(path, "r");
        assert(f != NULL && fscanf(f, "%*d (%*[^)]) %c", &state) == 1);
        fclose(f);
    }
    assert(state == 'Z');
    return pid;
}

static void on_signal(int sig) {
    (void)sig;
}

int main(void) {
    char cache[] = "/tmp/test_shrreg_XXXXXX";
    int fd = mkstemp(cache);
    assert(fd >= 0);
    assert(ftruncate(fd, sizeof(hip_shared_region_t)) == 0);
    hip_shared_region_t *r = mmap(NULL, sizeof(*r), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    assert(r != MAP_FAILED);
    close(fd);

    /* A region persisted from an earlier process that had our pid and
     * held 512 MiB: none of that usage is ours. */
    memset(r, 0, sizeof(*r));
    assert(sem_init(&r->sem, 1, 1) == 0);
    r->limit[0] = 1ULL << 30;
    r->procs[0].pid = getpid();
    r->procs[0].used[0].data_size = r->procs[0].used[0].total = 512ULL << 20;
    r->proc_num = 1;
    r->initialized_flag = HIP_SHRREG_MAGIC;

    setenv("HIP_DEVICE_MEMORY_SHARED_CACHE", cache, 1);
    assert(hip_shrreg_init() == 0);
    assert(hip_shrreg_lock() == 0);
    assert(hip_get_device_memory_usage(0) == 0);
    hip_shrreg_unlock();

    /* A forked child must leave its parent's slot alone, both when it exits
     * without using the library and when it allocates. _Fork() runs no atfork
     * handlers, like the application's fork() under LD_AUDIT. */
    assert(hip_reserve_device_memory(0, 600ULL << 20) == 0);
    for (int alloc = 0; alloc < 2; alloc++) {
        int status = 0;
        pid_t pid = _Fork();
        assert(pid >= 0);
        if (pid == 0) {
            if (!alloc) {
                hip_shrreg_cleanup();  /* what exit() runs */
                _exit(0);
            }
            hip_release_device_memory(0, 100ULL << 20);
            _exit(hip_shrreg_init() != 0 || hip_reserve_device_memory(0, 100ULL << 20) != 0 ||
                  hip_reserve_device_memory(0, 600ULL << 20) != -1);
        }
        assert(waitpid(pid, &status, 0) == pid);
        assert(status == 0);
        assert(hip_shrreg_lock() == 0);
        assert(hip_get_device_memory_usage(0) == 600ULL << 20);
        hip_shrreg_unlock();
    }
    hip_release_device_memory(0, 600ULL << 20);

    /* A killed worker nobody reaped holds no memory any more, a process whose
     * main thread alone exited still does. */
    for (int keep_thread = 0; keep_thread < 2; keep_thread++) {
        pid_t pid = zombie(keep_thread);
        assert(hip_shrreg_lock() == 0);
        r->procs[1].pid = pid;
        r->procs[1].used[0].data_size = r->procs[1].used[0].total = 512ULL << 20;
        assert(hip_get_device_memory_usage(0) == (keep_thread ? 512ULL << 20 : 0));
        memset(&r->procs[1], 0, sizeof(r->procs[1]));
        hip_shrreg_unlock();
        kill(pid, SIGKILL);
        assert(waitpid(pid, NULL, 0) == pid);
    }

    /* The region outlived its container, and the pid of a killed worker now
     * belongs to another process: the worker's memory is free. */
    pid_t worker = _Fork();
    assert(worker >= 0);
    if (worker == 0)
        _exit(hip_shrreg_init() != 0 || hip_reserve_device_memory(0, 512ULL << 20) != 0);
    int status = -1;
    assert(waitpid(worker, &status, 0) == worker && status == 0);
    usleep(50000);  /* start times count in 10 ms ticks */
    pid_t other = _Fork();
    assert(other >= 0);
    if (other == 0) {
        pause();
        _exit(0);
    }
    assert(hip_shrreg_lock() == 0);
    assert(r->procs[1].pid == worker && r->procs[1].used[0].total == 512ULL << 20);
    r->procs[1].pid = other;
    assert(hip_get_device_memory_usage(0) == 0);
    memset(&r->procs[1], 0, sizeof(r->procs[1]));
    hip_shrreg_unlock();
    kill(other, SIGKILL);
    assert(waitpid(other, NULL, 0) == other);

    /* A signal must not end the wait for the lock. */
    struct sigaction sa = {.sa_handler = on_signal, .sa_flags = SA_RESTART};
    assert(sigaction(SIGUSR1, &sa, NULL) == 0);
    pthread_t waiter;
    assert(hip_shrreg_lock() == 0);
    pthread_create(&waiter, NULL, lock_unlock, NULL);
    for (int i = 0; i < 20; i++) {
        usleep(10000);
        pthread_kill(waiter, SIGUSR1);
    }
    hip_shrreg_unlock();
    pthread_join(waiter, NULL);

    /* The lock holder died without unlocking. Two waiters that both see it
     * dead must recover the semaphore once, not twice. */
    assert(sem_trywait(&r->sem) == 0);
    r->owner_pid = 999999999;
    pthread_t a, b;
    pthread_create(&a, NULL, lock_unlock, NULL);
    pthread_create(&b, NULL, lock_unlock, NULL);
    pthread_join(a, NULL);
    pthread_join(b, NULL);
    int val = -1;
    assert(sem_getvalue(&r->sem, &val) == 0);
    assert(val == 1);

    munmap(r, sizeof(*r));
    unlink(cache);
    printf("  PASS: shrreg (stale slot reset, forked child separate, zombie not counted, reused pid not counted, signal ignored, dead owner recovered once)\n");
    return 0;
}
