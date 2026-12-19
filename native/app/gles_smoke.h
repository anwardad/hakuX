/*
 * Experimental GLES 3.2 smoke renderer.
 *
 * This is deliberately an app-side test only: it validates shader compilation,
 * vertex input, texture upload/sampling and draw/present on the Android GLES
 * driver without starting the Vulkan-backed Xbox HLE.
 */
#ifndef NATIVE_APP_GLES_SMOKE_H
#define NATIVE_APP_GLES_SMOKE_H

#include <stdbool.h>

bool nc_gles_smoke_init(void);
bool nc_gles_smoke_draw(int width, int height);

#endif
