/*
 * hakuX HLE GPU — backend-neutral rendering, completion and readback contract.
 * No Vulkan types; callable from any HLE module.
 */
#ifndef HW_XBOX_HLE_GPU_BACKEND_H
#define HW_XBOX_HLE_GPU_BACKEND_H

#include <stdbool.h>
#include <stdint.h>

/* Capabilities used by the backend-neutral NV2A resource producer. Each
 * backend publishes the formats it can sample directly; the producer expands
 * formats when a native representation is unavailable. */
typedef struct HleGpuCaps {
    bool texture_compression_bc; /* BC1/2/3 can be sampled as compressed textures */
    bool texture_format_4444;    /* A4R4G4B4 can be sampled directly */
} HleGpuCaps;

extern HleGpuCaps g_hle_gpu_caps;

/* Start the selected graphics backend, its resources and its command consumer.
 * 0 = ready; negative = the title must use LLE. The initial implementation
 * is Vulkan; future backends implement this same API without changing the
 * NV2A command producer. */
int hle_back_start(void);
bool hle_back_running(void);
/* Software completion for the experimental GLES command consumer. */
int hle_tl_gles_init(void);
void hle_tl_gles_complete(uint64_t value);
void hle_back_kick(void);
/* The guest blocks on the timeline: pending fence / kick boundaries are
 * submitted at once (vCPU thread). */
void hle_back_urgent(void);

/* Timeline value = GPU time (§5.12). Any thread. */
uint64_t hle_tl_completed(void);
uint64_t hle_tl_submitted(void);
void hle_tl_wait(uint64_t value);
/* The device lost (hle_vk_lose): every value counts as reached, so no
 * thread waits on the GPU any more. */
void hle_tl_lose(void);
/* How long the GPU has been on our work without running out of it (0: it's
 * out now), and a moment of idle GPU asked for: the app's window, on a GPU
 * queue below ours, holds a frame the compositor shows the game's behind
 * (NativeCoreActivity's OverlayPacer). Any thread. */
int64_t hle_tl_busy_ns(void);
void hle_tl_gap(void);
/* len bytes the GPU copies into the arena at arena_off go to guest memory at
 * pa once it reaches value, before any thread sees the value (a readback
 * without zero-copy guest RAM). False if too many wait (nothing queued). */
bool hle_tl_land(uint64_t value, uint32_t arena_off, uint32_t pa, uint32_t len);
/* The back end recorded the copy into arena_off (rows of row bytes, pitch
 * apart): those land (else nothing does). */
void hle_tl_land_copied(uint32_t arena_off, uint32_t pitch, uint32_t row, uint32_t rows);
/* More landings at value, made in the order queued (backend implementation), each
 * reported to done(token, landed) on the thread that lands it, the timeline
 * lock held (no landing queued from it): a target's w x h texels of bpp
 * bytes the GPU packs at off of the landing buffer (the arena without one),
 * swizzled into guest memory at pa (dropped unless the back end recorded
 * the copy, hle_tl_land_copied); rows of row bytes copied in guest memory,
 * spitch / dpitch apart (a 2D blit behind a landing it reads); a note.
 * Queued at a value the landings went through already, made at once.
 * False: too many wait (hle_tl_land_room: whether n more fit; the decode
 * thread queues them all; hle_tl_land_oldest: the lowest value queued, 0 if
 * none, what makes room). */
typedef void (*HleLandDone)(uint32_t token, bool landed);
bool hle_tl_land_room(unsigned n);
uint64_t hle_tl_land_oldest(void);
bool hle_tl_land_swz(uint64_t value, uint32_t off, uint32_t pa, uint32_t w, uint32_t h, uint32_t bpp,
                     HleLandDone done, uint32_t token);
bool hle_tl_land_copy(uint64_t value, uint32_t spa, uint32_t spitch, uint32_t dpa, uint32_t dpitch,
                      uint32_t row, uint32_t rows, HleLandDone done, uint32_t token);
bool hle_tl_land_note(uint64_t value, HleLandDone done, uint32_t token);

typedef struct HleBackStats {
    uint64_t cmds, clears, passes, submits, swaps, readbacks, draws;
    uint64_t ring_hw;
    uint64_t readback_skips;        /* READBACKs not performed (format/zero-copy) */
    uint64_t copies, copy_skips;    /* CopyRects performed / not */
    uint64_t uploads, upload_skips; /* guest texels into surfaces / not (cmd_upload) */
    uint64_t zreads, zread_skips;   /* depth buffers read as colour / not */
    uint64_t nopass;                /* draws dropped: neither target nor depth buffer usable */
    uint32_t last_color, last_rt;   /* last colour clear of the presented surface (M2) */
} HleBackStats;
void hle_back_draw_diag(void);      /* logs the draw-feature counters */

/* Frames the render thread finished in this process (its swaps; after a
 * savestate's load, the frames since it). Any thread. */
uint64_t hle_back_swap_count(void);

/* A run without the app's window (native/run/xboxrun.c) follows the frames:
 * at each swap the render thread calls want(n), n counting this process's
 * swaps from 1. True asks for that frame: got(n) once the GPU finished it,
 * with its picture as the screen would show it (RGBA, top row first, the
 * display's size, the gamma ramp in it unless a consumer applies it), or
 * NULL when the frame had no display image. Set before the game runs; both
 * run on the render thread, which waits for them. */
typedef struct HleFrameHook {
    bool (*want)(uint64_t n, void *opaque);
    void (*got)(uint64_t n, const uint8_t *rgba, uint32_t w, uint32_t h, void *opaque);
    void *opaque;
} HleFrameHook;
void hle_back_set_frame_hook(const HleFrameHook *hook);
/* Render thread (a frame hook): the pipeline cache and the records of the
 * pipelines made written now, for a run that ends in an exit (the process
 * never reaches the GPU's teardown, nor the next periodic write). */
void hle_back_save_caches(void);


#endif
