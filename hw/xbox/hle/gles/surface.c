/*
 * hakuX HLE GPU — OpenGL ES render-target surfaces.
 *
 * First GLES backend slice: allocate Xbox render-target/depth textures, attach
 * them to an ES framebuffer, and execute NV2A clear commands. Texture upload,
 * sampling, readback and draw-state translation are separate follow-up work.
 */
#include "hw/xbox/hle/gles/surface.h"
#include "hw/xbox/hle/tex/xdk.h"

#include <GLES3/gl3.h>
#include <android/log.h>
#include <string.h>

#define LOG_TAG "hakuX-hle-gles"
#define GLES_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#define HLE_GLES_MAX_SURFACES 256

typedef struct HleGlesFormat {
    GLenum internal;
    bool depth;
    bool stencil;
} HleGlesFormat;

typedef struct HleGlesSurface {
    bool alive;
    HleSurfDesc d;
    GLuint texture;
    GLenum target;
    HleGlesFormat format;
} HleGlesSurface;

static HleGlesSurface g_surfaces[HLE_GLES_MAX_SURFACES];
static GLuint g_framebuffer;
static uint32_t g_bound_rt, g_bound_ds;
static uint32_t g_bound_w, g_bound_h;
static bool g_initialized;

static bool format_info(uint32_t xfmt, HleGlesFormat *out)
{
    *out = (HleGlesFormat){0};
    switch (xfmt) {
    case HLE_XFMT_A8R8G8B8: case HLE_XFMT_X8R8G8B8:
    case HLE_XFMT_LIN_A8R8G8B8: case HLE_XFMT_LIN_X8R8G8B8:
    case HLE_XFMT_A8B8G8R8: case HLE_XFMT_B8G8R8A8: case HLE_XFMT_R8G8B8A8:
    case HLE_XFMT_LIN_A8B8G8R8: case HLE_XFMT_LIN_B8G8R8A8:
    case HLE_XFMT_LIN_R8G8B8A8:
        out->internal = GL_RGBA8;
        return true;
    case HLE_XFMT_R5G6B5: case HLE_XFMT_LIN_R5G6B5:
    case HLE_XFMT_R6G5B5: case HLE_XFMT_LIN_R6G5B5:
        out->internal = GL_RGB565;
        return true;
    case HLE_XFMT_A1R5G5B5: case HLE_XFMT_X1R5G5B5:
    case HLE_XFMT_LIN_A1R5G5B5: case HLE_XFMT_LIN_X1R5G5B5:
    case HLE_XFMT_R5G5B5A1: case HLE_XFMT_LIN_R5G5B5A1:
        out->internal = GL_RGB5_A1;
        return true;
    case HLE_XFMT_A4R4G4B4: case HLE_XFMT_LIN_A4R4G4B4:
    case HLE_XFMT_R4G4B4A4: case HLE_XFMT_LIN_R4G4B4A4:
        out->internal = GL_RGBA4;
        return true;
    case HLE_XFMT_L8: case HLE_XFMT_AL8: case HLE_XFMT_LIN_L8:
    case HLE_XFMT_A8: case HLE_XFMT_LIN_A8:
        out->internal = GL_R8;
        return true;
    case HLE_XFMT_G8B8: case HLE_XFMT_R8B8: case HLE_XFMT_LIN_G8B8:
    case HLE_XFMT_LIN_R8B8: case HLE_XFMT_A8L8: case HLE_XFMT_LIN_A8L8:
        out->internal = GL_RG8;
        return true;
    /* GLES has no core R16 UNORM texture format. Keep this unsupported until
     * an extension-backed representation with matching normalization exists. */
    case HLE_XFMT_L16: case HLE_XFMT_LIN_L16:
        return false;
    case HLE_XFMT_D24S8: case HLE_XFMT_LIN_D24S8:
        out->internal = GL_DEPTH24_STENCIL8;
        out->depth = out->stencil = true;
        return true;
    case HLE_XFMT_F24S8: case HLE_XFMT_LIN_F24S8:
        out->internal = GL_DEPTH32F_STENCIL8;
        out->depth = out->stencil = true;
        return true;
    case HLE_XFMT_D16: case HLE_XFMT_LIN_D16:
        out->internal = GL_DEPTH_COMPONENT16;
        out->depth = true;
        return true;
    case HLE_XFMT_F16: case HLE_XFMT_LIN_F16:
        out->internal = GL_DEPTH_COMPONENT32F;
        out->depth = true;
        return true;
    default:
        return false;
    }
}

static HleGlesSurface *surface_get(uint32_t id)
{
    if (!id) {
        return NULL;
    }
    for (unsigned i = 0; i < HLE_GLES_MAX_SURFACES; i++) {
        if (g_surfaces[i].alive && g_surfaces[i].d.id == id) {
            return &g_surfaces[i];
        }
    }
    return NULL;
}

static HleGlesSurface *surface_owner(HleGlesSurface *s)
{
    return s && s->d.parent ? surface_get(s->d.parent) : s;
}

static GLenum surface_image_target(const HleGlesSurface *s)
{
    if (!s) {
        return GL_TEXTURE_2D;
    }
    if (s->d.parent) {
        HleGlesSurface *owner = surface_get(s->d.parent);
        return owner && owner->target == GL_TEXTURE_CUBE_MAP
                   ? GL_TEXTURE_CUBE_MAP_POSITIVE_X + s->d.face
                   : GL_TEXTURE_2D;
    }
    return s->target == GL_TEXTURE_CUBE_MAP
               ? GL_TEXTURE_CUBE_MAP_POSITIVE_X + s->d.face
               : s->target;
}

static GLint surface_level(const HleGlesSurface *s)
{
    return s->d.parent ? (GLint)s->d.level : 0;
}

static void surface_delete(HleGlesSurface *s)
{
    if (s->texture) {
        glDeleteTextures(1, &s->texture);
    }
    memset(s, 0, sizeof(*s));
}

bool hle_gles_surface_init(void)
{
    if (g_initialized) {
        return true;
    }
    glGenFramebuffers(1, &g_framebuffer);
    if (!g_framebuffer) {
        GLES_LOGE("could not create render-target framebuffer");
        return false;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, g_framebuffer);
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        GLES_LOGE("framebuffer initialization GL error 0x%04x", error);
        glDeleteFramebuffers(1, &g_framebuffer);
        g_framebuffer = 0;
        return false;
    }
    g_initialized = true;
    return true;
}

void hle_gles_surface_reset(void)
{
    for (unsigned i = 0; i < HLE_GLES_MAX_SURFACES; i++) {
        surface_delete(&g_surfaces[i]);
    }
    if (g_framebuffer) {
        glDeleteFramebuffers(1, &g_framebuffer);
    }
    g_framebuffer = 0;
    g_bound_rt = g_bound_ds = 0;
    g_bound_w = g_bound_h = 0;
    g_initialized = false;
}

bool hle_gles_surface_define(const HleSurfDesc *desc)
{
    if (!desc || !desc->id || !desc->w || !desc->h || !hle_gles_surface_init()) {
        return false;
    }

    HleGlesSurface *s = surface_get(desc->id);
    if (s && s->d.xfmt == desc->xfmt && s->d.w == desc->w && s->d.h == desc->h &&
        s->d.parent == desc->parent && s->d.levels == desc->levels &&
        s->d.faces == desc->faces && s->d.level == desc->level && s->d.face == desc->face) {
        s->d = *desc;
        return true;
    }
    if (s) {
        surface_delete(s);
    }
    if (desc->parent && !surface_get(desc->parent)) {
        GLES_LOGE("surface %u: parent %u is not defined yet", desc->id, desc->parent);
        return false;
    }

    for (unsigned i = 0; i < HLE_GLES_MAX_SURFACES; i++) {
        if (!g_surfaces[i].alive) {
            s = &g_surfaces[i];
            break;
        }
    }
    if (!s) {
        GLES_LOGE("surface table full while defining %u", desc->id);
        return false;
    }

    HleGlesFormat fmt;
    if (!format_info(desc->xfmt, &fmt)) {
        GLES_LOGE("surface %u: Xbox format 0x%x is not mapped yet", desc->id, desc->xfmt);
        return false;
    }
    s->alive = true;
    s->d = *desc;
    s->format = fmt;
    if (desc->parent) {
        HleGlesSurface *owner = surface_get(desc->parent);
        s->target = owner ? owner->target : GL_TEXTURE_2D;
        return owner != NULL;
    }

    s->target = desc->faces == 6 ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
    glGenTextures(1, &s->texture);
    glBindTexture(s->target, s->texture);
    glTexParameteri(s->target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(s->target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(s->target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(s->target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    uint32_t levels = desc->levels ? desc->levels : 1;
    glTexStorage2D(s->target, (GLsizei)levels, fmt.internal, (GLsizei)desc->w, (GLsizei)desc->h);
    const GLenum error = glGetError();
    if (!s->texture || error != GL_NO_ERROR) {
        GLES_LOGE("surface %u: texture allocation failed (format 0x%x, %ux%u, GL 0x%04x)",
                  desc->id, desc->xfmt, desc->w, desc->h, error);
        surface_delete(s);
        return false;
    }
    return true;
}

void hle_gles_surface_destroy(uint32_t id)
{
    HleGlesSurface *s = surface_get(id);
    if (!s) {
        return;
    }
    for (unsigned i = 0; i < HLE_GLES_MAX_SURFACES; i++) {
        if (g_surfaces[i].alive && g_surfaces[i].d.parent == id) {
            surface_delete(&g_surfaces[i]);
        }
    }
    if (g_bound_rt == id || g_bound_ds == id) {
        hle_gles_surface_bind(0, 0);
    }
    surface_delete(s);
}

bool hle_gles_surface_bind(uint32_t rt_id, uint32_t ds_id)
{
    if (!hle_gles_surface_init()) {
        return false;
    }
    HleGlesSurface *rt = surface_get(rt_id);
    HleGlesSurface *ds = surface_get(ds_id);
    if ((rt_id && (!rt || rt->format.depth)) || (ds_id && (!ds || !ds->format.depth))) {
        GLES_LOGE("invalid render-target binding (colour %u, depth %u)", rt_id, ds_id);
        return false;
    }

    glBindFramebuffer(GL_FRAMEBUFFER, g_framebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, 0, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D, 0, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, 0, 0);

    GLenum draw_buffer = GL_NONE;
    if (rt) {
        HleGlesSurface *owner = surface_owner(rt);
        if (!owner || !owner->texture) {
            return false;
        }
        draw_buffer = GL_COLOR_ATTACHMENT0;
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, surface_image_target(rt),
                               owner->texture, surface_level(rt));
    }
    if (ds) {
        HleGlesSurface *owner = surface_owner(ds);
        if (!owner || !owner->texture) {
            return false;
        }
        GLenum attachment = ds->format.stencil ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT;
        glFramebufferTexture2D(GL_FRAMEBUFFER, attachment, surface_image_target(ds),
                               owner->texture, surface_level(ds));
    }
    glDrawBuffers(1, &draw_buffer);
    glReadBuffer(rt ? GL_COLOR_ATTACHMENT0 : GL_NONE);

    const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if ((rt || ds) && status != GL_FRAMEBUFFER_COMPLETE) {
        GLES_LOGE("framebuffer incomplete for RT %u / DS %u: 0x%04x", rt_id, ds_id, status);
        return false;
    }

    g_bound_rt = rt_id;
    g_bound_ds = ds_id;
    g_bound_w = rt ? rt->d.w : ds ? ds->d.w : 0;
    g_bound_h = rt ? rt->d.h : ds ? ds->d.h : 0;
    if (g_bound_w && g_bound_h) {
        glViewport(0, 0, (GLsizei)g_bound_w, (GLsizei)g_bound_h);
    }
    return glGetError() == GL_NO_ERROR;
}

bool hle_gles_surface_clear(const HleCmdClear *clear)
{
    if (!clear || !g_initialized || (!g_bound_rt && !g_bound_ds)) {
        return false;
    }
    HleGlesSurface *bound_ds = surface_get(g_bound_ds);
    const bool color = (clear->flags & HLE_CLEAR_TARGET) != 0 && g_bound_rt != 0;
    const bool depth = (clear->flags & HLE_CLEAR_ZBUFFER) != 0 &&
                       bound_ds && bound_ds->format.depth;
    const bool stencil = (clear->flags & HLE_CLEAR_STENCIL) != 0 &&
                         bound_ds && bound_ds->format.stencil;
    if (!color && !depth && !stencil) {
        return true;
    }

    const GLfloat rgba[4] = {
        ((clear->color >> 16) & 0xFF) / 255.0f,
        ((clear->color >> 8) & 0xFF) / 255.0f,
        (clear->color & 0xFF) / 255.0f,
        ((clear->color >> 24) & 0xFF) / 255.0f,
    };
    const GLfloat z = clear->z;
    const GLint st = (GLint)clear->stencil;

    /* D3D clears ignore the draw's color/depth/stencil write masks and the
     * current scissor when no explicit rectangles are supplied. Save and
     * restore those states so a clear cannot alter a later draw. */
    GLboolean old_scissor = GL_FALSE, old_depth_mask = GL_TRUE, old_color_mask[4] = {
        GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE
    };
    GLint old_scissor_box[4] = {0}, old_stencil_mask = -1, old_stencil_back_mask = -1;
    glGetBooleanv(GL_SCISSOR_TEST, &old_scissor);
    glGetIntegerv(GL_SCISSOR_BOX, old_scissor_box);
    glGetBooleanv(GL_DEPTH_WRITEMASK, &old_depth_mask);
    glGetBooleanv(GL_COLOR_WRITEMASK, old_color_mask);
    glGetIntegerv(GL_STENCIL_WRITEMASK, &old_stencil_mask);
    glGetIntegerv(GL_STENCIL_BACK_WRITEMASK, &old_stencil_back_mask);

    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glStencilMaskSeparate(GL_FRONT, 0xFFFFFFFFu);
    glStencilMaskSeparate(GL_BACK, 0xFFFFFFFFu);

    const uint32_t nrects = clear->nrects > HLE_CMD_MAX_RECTS ? HLE_CMD_MAX_RECTS : clear->nrects;
    if (!nrects) {
        glDisable(GL_SCISSOR_TEST);
        if (color) glClearBufferfv(GL_COLOR, 0, rgba);
        if (depth) glClearBufferfv(GL_DEPTH, 0, &z);
        if (stencil) glClearBufferiv(GL_STENCIL, 0, &st);
    } else {
        glEnable(GL_SCISSOR_TEST);
        for (uint32_t i = 0; i < nrects; i++) {
            const HleRect *r = &clear->rect[i];
            int32_t x1 = r->x1 < 0 ? 0 : r->x1;
            int32_t y1 = r->y1 < 0 ? 0 : r->y1;
            int32_t x2 = r->x2 > (int32_t)g_bound_w ? (int32_t)g_bound_w : r->x2;
            int32_t y2 = r->y2 > (int32_t)g_bound_h ? (int32_t)g_bound_h : r->y2;
            if (x2 <= x1 || y2 <= y1) {
                continue;
            }
            glScissor(x1, (GLint)g_bound_h - y2, x2 - x1, y2 - y1);
            if (color) glClearBufferfv(GL_COLOR, 0, rgba);
            if (depth) glClearBufferfv(GL_DEPTH, 0, &z);
            if (stencil) glClearBufferiv(GL_STENCIL, 0, &st);
        }
    }

    glColorMask(old_color_mask[0], old_color_mask[1], old_color_mask[2], old_color_mask[3]);
    glDepthMask(old_depth_mask);
    glStencilMaskSeparate(GL_FRONT, (GLuint)old_stencil_mask);
    glStencilMaskSeparate(GL_BACK, (GLuint)old_stencil_back_mask);
    glScissor(old_scissor_box[0], old_scissor_box[1], old_scissor_box[2], old_scissor_box[3]);
    if (old_scissor) glEnable(GL_SCISSOR_TEST);
    else glDisable(GL_SCISSOR_TEST);
    return glGetError() == GL_NO_ERROR;
}

uint32_t hle_gles_surface_texture(uint32_t id)
{
    HleGlesSurface *s = surface_owner(surface_get(id));
    return s ? s->texture : 0;
}

void hle_gles_surface_size(uint32_t id, uint32_t *w, uint32_t *h)
{
    HleGlesSurface *s = surface_get(id);
    if (w) *w = s ? s->d.w : 0;
    if (h) *h = s ? s->d.h : 0;
}

bool hle_gles_surface_has_stencil(uint32_t id)
{
    HleGlesSurface *s = surface_get(id);
    return s && s->format.stencil;
}
