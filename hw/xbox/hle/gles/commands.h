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
bool hle_gles_commands_pump(uint32_t *processed);

#endif
