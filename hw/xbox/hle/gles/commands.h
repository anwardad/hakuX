/*
 * hakuX HLE GPU — GLES command-ring consumer.
 *
 * Runs on the thread that owns the EGL context. This first slice consumes the
 * backend-neutral device/surface/viewport/clear/swap records; draw, texture,
 * readback and timeline commands are added in later stages.
 */
#ifndef HW_XBOX_HLE_GLES_COMMANDS_H
#define HW_XBOX_HLE_GLES_COMMANDS_H

#include <stdbool.h>
#include <stdint.h>

bool hle_gles_commands_init(void);
/* Real-game mode: initialized on the EGL context thread before the Xbox core. */
bool hle_gles_backend_init(void);
bool hle_gles_backend_active(void);
uint32_t hle_gles_backend_front_surface(void);
uint64_t hle_gles_backend_swap_count(void);
uint64_t hle_gles_backend_draw_count(void);
uint32_t hle_gles_backend_bound_render_target(void);
uint32_t hle_gles_backend_solid_debug_surface(void);
bool hle_gles_commands_pump(uint32_t *processed);

#endif
