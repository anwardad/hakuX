/*
 * hakuX HLE GPU — backend-neutral CPU-visible memory used by the NV2A
 * resource producer. The backend owns and fills these handles.
 */
#ifndef HW_XBOX_HLE_GPU_MEMORY_H
#define HW_XBOX_HLE_GPU_MEMORY_H

#include <stdbool.h>
#include <stdint.h>

#include "hw/xbox/hle/front/arena.h"

typedef struct HleGpuMemory {
    bool guest_ram_zero_copy;
    HleArena *upload_alloc;
    uint8_t *upload_map;
    HleArena *readback_alloc; /* NULL when no dedicated cached landing buffer exists */
    uint8_t *readback_map;
} HleGpuMemory;

extern HleGpuMemory g_hle_gpu_mem;

#endif
