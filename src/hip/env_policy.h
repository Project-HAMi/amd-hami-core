/*
 * Which value getenv() hands the HIP/HSA runtime for a variable libamvgpu
 * manages. Kept free of I/O so it can be unit tested (test/test_env_policy.c).
 */
#ifndef ENV_POLICY_H
#define ENV_POLICY_H

#include <string.h>
#include <strings.h>

/*
 * HSA_CU_MASK is the pod's CU slice. ROCr reads it once at init and already
 * clamps later hsa_amd_queue_cu_set_mask/hipExtStreamCreateWithCUMask calls
 * to it, so the only way out of the slice is to change the variable itself
 * (setenv/unsetenv/os.environ before the runtime starts). Pin it to the pod
 * spec value so that does not work. AMD_TASK_PRIORITY is pinned for the same
 * reason: a process that could rewrite it could raise its own priority.
 * HIP_OVERSUBSCRIBE is pinned so a process cannot turn managed memory on or
 * off for itself.
 */
static inline int env_is_pinned(const char *name) {
    return strcmp(name, "HSA_CU_MASK") == 0 || strcmp(name, "AMD_TASK_PRIORITY") == 0 ||
           strcmp(name, "HIP_OVERSUBSCRIBE") == 0;
}

/*
 * process_val: the process's own getenv() result. pod_val: the value in the
 * pod spec (/proc/1/environ), or NULL. tracked: whether name may fall back
 * to the pod spec when the process lost it.
 */
static inline const char *env_resolve(const char *name, const char *process_val,
                                      const char *pod_val, int tracked) {
    if (pod_val && env_is_pinned(name))
        return pod_val;
    if (process_val)
        return process_val;
    return tracked ? pod_val : NULL;
}

/*
 * The GPU behind HIP device DEV of a process with HIP_VISIBLE_DEVICES=LIST. The
 * limits are numbered by GPU of the container, but HIP numbers the devices of a
 * process in LIST order. Parses like HIP: a repeated index counts once, and the
 * list ends at the first entry that is not a plain index. Returns DEV itself
 * when the list does not say. GPU-<uuid> entries are not resolved; that needs
 * the UUIDs of the agents.
 */
static inline int visible_device(const char *list, int dev, int max_devices) {
    unsigned long long seen = 0;
    int left = dev;

    if (max_devices > 64)
        max_devices = 64;  /* bits of seen */
    for (const char *p = list; p != NULL && *p >= '0' && *p <= '9'; p++) {
        int index = 0, digits = 0;
        const char *first = p;
        for (; *p >= '0' && *p <= '9' && digits < 3; p++, digits++)
            index = index * 10 + (*p - '0');
        if ((*p != ',' && *p != '\0') || (*first == '0' && digits > 1) || index >= max_devices)
            break;
        if (!(seen & (1ULL << index))) {
            seen |= 1ULL << index;
            if (left-- == 0)
                return index;
        }
        if (*p == '\0')
            break;
    }
    return dev;
}

/*
 * The GPU of the container behind agent AGENT of a process that narrowed
 * ROCR_VISIBLE_DEVICES to LIST: the place of its GPU-<uuid> in POD_LIST, the
 * list of the pod, which is in the order of the limits. Returns AGENT itself
 * when the lists do not say: a plain index counts in KFD order, not in theirs.
 */
static inline int visible_agent(const char *list, const char *pod_list, int agent) {
    if (list == NULL || pod_list == NULL || agent < 0)
        return agent;
    for (int i = 0; i < agent; i++) {
        list = strchr(list, ',');
        if (list == NULL)
            return agent;
        list++;
    }
    size_t len = strcspn(list, ",");
    if (strncasecmp(list, "GPU-", 4) != 0)
        return agent;
    for (int gpu = 0; pod_list != NULL; gpu++) {
        if (strcspn(pod_list, ",") == len && strncasecmp(pod_list, list, len) == 0)
            return gpu;
        pod_list = strchr(pod_list, ',');
        if (pod_list != NULL)
            pod_list++;
    }
    return agent;
}

#endif /* ENV_POLICY_H */
