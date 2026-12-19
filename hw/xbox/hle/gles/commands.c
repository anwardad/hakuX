/*
 * hakuX HLE GPU — GLES command-ring consumer.
 *
 * The HLE front end remains the single producer. For now the GLES context
 * thread drains the same ring synchronously; this avoids cross-context GL
 * object sharing and gives the initial backend deterministic ownership.
 */
#include "hw/xbox/hle/gles/commands.h"
#include "hw/xbox/hle/gles/surface.h"
#include "hw/xbox/hle/front/fe.h"
#include "hw/xbox/hle/front/ring.h"

#include <GLES3/gl3.h>
#include <android/log.h>

#define LOG_TAG "hakuX-hle-gles"
#define GLES_LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define GLES_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

static bool g_initialized;
static uint32_t g_bound_rt;
static uint32_t g_last_swap;
static uint64_t g_total_commands;

bool hle_gles_commands_init(void)
{
    if (g_initialized) {
        return true;
    }
    if (hle_fe_init() != 0 || !hle_gles_surface_init()) {
        GLES_LOGE("command consumer initialization failed");
        return false;
    }
    g_initialized = true;
    GLES_LOGI("GLES command consumer ready (front-end ring, context thread)");
    return true;
}

static bool command_device(const HleCmdDevice *c)
{
    if (!c || !hle_gles_surface_init()) {
        GLES_LOGE("invalid device command or surface manager unavailable");
        return false;
    }
    /* DEVICE_RESET does not destroy title-owned resources by itself. The
     * producer's OBJ_DESTROY records retire the old device surfaces. */
    const uint32_t nsurf = c->nsurf > HLE_CMD_MAX_SURF ? HLE_CMD_MAX_SURF : c->nsurf;
    for (uint32_t i = 0; i < nsurf; i++) {
        if (!hle_gles_surface_define(&c->surf[i])) {
            GLES_LOGE("device surface %u (id %u, format 0x%x) could not be created",
                      i, c->surf[i].id, c->surf[i].xfmt);
            return false;
        }
    }
    return true;
}

bool hle_gles_commands_pump(uint32_t *processed)
{
    if (processed) {
        *processed = 0;
    }
    if (!g_initialized) {
        return false;
    }

    HleRing *ring = hle_fe_ring();
    const HleCmdHdr *h;
    uint32_t n = 0;
    while ((h = hle_ring_peek(ring)) != NULL) {
        const uint16_t op = h->op;
        const uint32_t len = h->len;
        const void *payload = hle_cmd_payload(h);
        bool ok = true;
        switch (op) {
        case HLE_OP_DEVICE_CREATE:
        case HLE_OP_DEVICE_RESET:
            ok = command_device((const HleCmdDevice *)payload);
            break;
        case HLE_OP_OBJ_CREATE:
            ok = hle_gles_surface_define(&((const HleCmdObj *)payload)->s);
            break;
        case HLE_OP_OBJ_DESTROY:
            hle_gles_surface_destroy(((const HleCmdObjDestroy *)payload)->id);
            break;
        case HLE_OP_SET_RT: {
            const HleCmdSetRt *c = payload;
            ok = hle_gles_surface_bind(c->rt, c->ds);
            if (ok) {
                g_bound_rt = c->rt;
            }
            break;
        }
        case HLE_OP_VIEWPORT: {
            const HleCmdViewport *c = payload;
            uint32_t target_w = 0, target_h = 0;
            hle_gles_surface_size(g_bound_rt, &target_w, &target_h);
            if (c->w && c->h && target_w && target_h &&
                c->x < target_w && c->y < target_h) {
                const uint32_t w = c->w > target_w - c->x ? target_w - c->x : c->w;
                const uint32_t h = c->h > target_h - c->y ? target_h - c->y : c->h;
                const GLint x = (GLint)c->x;
                const GLint y = (GLint)(target_h - (c->y + h));
                glViewport(x, y, (GLsizei)w, (GLsizei)h);
                if (c->clip) {
                    int32_t x1 = c->cx1 < 0 ? 0 : c->cx1;
                    int32_t y1 = c->cy1 < 0 ? 0 : c->cy1;
                    int32_t x2 = c->cx2 > (int32_t)target_w ? (int32_t)target_w : c->cx2;
                    int32_t y2 = c->cy2 > (int32_t)target_h ? (int32_t)target_h : c->cy2;
                    glEnable(GL_SCISSOR_TEST);
                    glScissor(x1, (GLint)target_h - y2,
                              x2 > x1 ? x2 - x1 : 0, y2 > y1 ? y2 - y1 : 0);
                } else {
                    glDisable(GL_SCISSOR_TEST);
                }
            }
            break;
        }
        case HLE_OP_CLEAR:
            ok = hle_gles_surface_clear((const HleCmdClear *)payload);
            break;
        case HLE_OP_KICK:
            glFlush();
            break;
        case HLE_OP_SWAP: {
            const HleCmdSwap *c = payload;
            glFinish();
            g_last_swap = c->swap_id;
            break;
        }
        /* Not implemented in the first command slice. Leave the commands
         * consumed and report the first occurrence, so the ring cannot jam. */
        case HLE_OP_READBACK:
        case HLE_OP_STATE:
        case HLE_OP_TEX:
        case HLE_OP_DRAW:
        case HLE_OP_VSH:
        case HLE_OP_VIS_BEGIN:
        case HLE_OP_VIS_END:
        case HLE_OP_STATE_PART:
        case HLE_OP_GAMMA:
        case HLE_OP_OVERLAY:
        case HLE_OP_COPY:
        case HLE_OP_ZREAD:
        case HLE_OP_UPLOAD:
        case HLE_OP_ZWRITE:
            break;
        default: {
            static uint32_t warned_ops;
            if (op < 32 && !(warned_ops & (1u << op))) {
                warned_ops |= 1u << op;
                GLES_LOGE("unsupported HLE command opcode %u (len %u)", op, len);
            }
            break;
        }
        }
        hle_ring_consume(ring);
        n++;
        g_total_commands++;
        if (!ok) {
            GLES_LOGE("HLE command %u failed (opcode %u)", n, op);
            if (processed) {
                *processed = n;
            }
            return false;
        }
    }

    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        GLES_LOGE("command pump GL error 0x%04x after %u commands", error, n);
        if (processed) {
            *processed = n;
        }
        return false;
    }
    if (processed) {
        *processed = n;
    }
    if (n) {
        GLES_LOGI("consumed %u HLE command records (total %llu, last swap %u)",
                  n, (unsigned long long)g_total_commands, g_last_swap);
    }
    return true;
}
