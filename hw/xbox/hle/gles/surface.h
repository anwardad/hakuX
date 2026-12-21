/*
 * hakuX HLE GPU — OpenGL ES render-target surface resources.
 *
 * This is the GLES counterpart of vk/surf.c. The command consumer will own
 * these objects on its GL context thread; the API intentionally uses only
 * backend-neutral NV2A surface descriptions.
 */
#ifndef HW_XBOX_HLE_GLES_SURFACE_H
#define HW_XBOX_HLE_GLES_SURFACE_H

#include <stdbool.h>
#include <stdint.h>

#include "hw/xbox/hle/front/cmd.h"

bool hle_gles_surface_init(void);
void hle_gles_surface_reset(void);
bool hle_gles_surface_define(const HleSurfDesc *desc);
void hle_gles_surface_destroy(uint32_t id);
bool hle_gles_surface_bind(uint32_t rt_id, uint32_t ds_id);
bool hle_gles_surface_clear(const HleCmdClear *clear);
uint32_t hle_gles_surface_texture(uint32_t id);
void hle_gles_surface_size(uint32_t id, uint32_t *w, uint32_t *h);
bool hle_gles_surface_has_stencil(uint32_t id);

#endif
