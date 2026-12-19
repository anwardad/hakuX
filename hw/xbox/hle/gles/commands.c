/*
 * hakuX HLE GPU — GLES command-ring consumer.
 *
 * The HLE front end remains the single producer. For now the GLES context
 * thread drains the same ring synchronously; this avoids cross-context GL
 * object sharing and gives the initial backend deterministic ownership.
 */
#include "hw/xbox/hle/base.h"
#include "hw/xbox/hle/gles/commands.h"
#include "hw/xbox/hle/gles/surface.h"
#include "hw/xbox/hle/front/fe.h"
#include "hw/xbox/hle/front/ring.h"
#include "hw/xbox/hle/gpu/memory.h"
#include "hw/xbox/hle/shader/vattr.h"

#include <GLES3/gl3.h>
#include <android/log.h>

#define LOG_TAG "hakuX-hle-gles"
#define GLES_LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define GLES_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

#define HLE_GLES_UPLOAD_BYTES (32u << 20)

static bool g_initialized;
static uint32_t g_bound_rt;
static uint32_t g_last_swap;
static uint64_t g_total_commands;
static uint64_t g_draw_count;
static HleArena g_upload_alloc;
static uint8_t *g_upload_map;
static HleCmdState g_draw_state;
static bool g_draw_state_valid;
static GLuint g_draw_program;
static GLuint g_draw_vao;
static GLuint g_draw_vbo[HLE_DRAW_MAX_BIND];
static GLuint g_draw_ibo;

static GLuint draw_shader(GLenum type, const char *source)
{
    GLuint shader = glCreateShader(type);
    if (!shader) return 0;
    glShaderSource(shader, 1, &source, NULL);
    glCompileShader(shader);
    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (ok != GL_TRUE) {
        char log[1024] = "";
        GLsizei written = 0;
        glGetShaderInfoLog(shader, sizeof(log), &written, log);
        GLES_LOGE("basic draw shader compile failed: %s", log);
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

static bool draw_program_init(void)
{
    static const char vs_source[] =
        "#version 320 es\n"
        "precision highp float;\n"
        "layout(location=0) in vec4 a_position;\n"
        "layout(location=2) in vec4 a_color;\n"
        "out vec4 v_color;\n"
        "void main() { gl_Position = a_position; v_color = a_color; }\n";
    static const char fs_source[] =
        "#version 320 es\n"
        "precision highp float;\n"
        "in vec4 v_color;\n"
        "layout(location=0) out vec4 o_color;\n"
        "void main() { o_color = v_color; }\n";
    GLuint vs = draw_shader(GL_VERTEX_SHADER, vs_source);
    GLuint fs = draw_shader(GL_FRAGMENT_SHADER, fs_source);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return false;
    }
    g_draw_program = glCreateProgram();
    glAttachShader(g_draw_program, vs);
    glAttachShader(g_draw_program, fs);
    glLinkProgram(g_draw_program);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint linked = GL_FALSE;
    glGetProgramiv(g_draw_program, GL_LINK_STATUS, &linked);
    if (linked != GL_TRUE) {
        char log[1024] = "";
        GLsizei written = 0;
        glGetProgramInfoLog(g_draw_program, sizeof(log), &written, log);
        GLES_LOGE("basic draw program link failed: %s", log);
        glDeleteProgram(g_draw_program);
        g_draw_program = 0;
        return false;
    }
    glGenVertexArrays(1, &g_draw_vao);
    glGenBuffers(HLE_DRAW_MAX_BIND, g_draw_vbo);
    glGenBuffers(1, &g_draw_ibo);
    return g_draw_vao != 0 && g_draw_ibo != 0;
}

bool hle_gles_commands_init(void)
{
    if (g_initialized) {
        return true;
    }
    if (hle_fe_init() != 0 || !hle_gles_surface_init()) {
        GLES_LOGE("command consumer initialization failed");
        return false;
    }
    /* The Xbox producer writes vertex / texture payloads into this CPU-visible
     * arena. The GLES backend keeps the same offset-based command contract. */
    g_upload_map = hle_memalign(64, HLE_GLES_UPLOAD_BYTES);
    hle_arena_init(&g_upload_alloc, HLE_GLES_UPLOAD_BYTES);
    g_hle_gpu_mem.guest_ram_zero_copy = false;
    g_hle_gpu_mem.upload_alloc = &g_upload_alloc;
    g_hle_gpu_mem.upload_map = g_upload_map;
    g_hle_gpu_mem.readback_alloc = NULL;
    g_hle_gpu_mem.readback_map = NULL;

    if (!draw_program_init()) {
        GLES_LOGE("basic HLE draw program initialization failed");
        return false;
    }
    g_initialized = true;
    GLES_LOGI("GLES command consumer ready (front-end ring, 32 MiB upload arena, context thread)");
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

static GLenum draw_topology(uint32_t prim)
{
    switch (prim) {
    case 0: return GL_POINTS;
    case 1: return GL_LINES;
    case 2: return GL_LINE_STRIP;
    case 3: return GL_TRIANGLES;
    case 4: return GL_TRIANGLE_STRIP;
    case 5: return GL_TRIANGLE_FAN;
    default: return 0;
    }
}

/* The first GLES draw path is deliberately narrow: untextured fixed-function
 * draws with float4 positions and common scalar/vector diffuse encodings.
 * The full NV2A shader generators and texture stages remain separate work. */
static bool draw_vat_gl(uint8_t fmt, GLenum *type, GLboolean *normalized, uint32_t *component_bytes)
{
    switch (hle_vat_type(fmt)) {
    case HLE_VAT_F:
        *type = GL_FLOAT;
        *normalized = GL_FALSE;
        *component_bytes = sizeof(float);
        return true;
    case HLE_VAT_UB_OGL:
        *type = GL_UNSIGNED_BYTE;
        *normalized = GL_TRUE;
        *component_bytes = sizeof(uint8_t);
        return true;
    case HLE_VAT_S1:
        *type = GL_SHORT;
        *normalized = GL_TRUE;
        *component_bytes = sizeof(int16_t);
        return true;
    case HLE_VAT_S32K:
        *type = GL_SHORT;
        *normalized = GL_FALSE;
        *component_bytes = sizeof(int16_t);
        return true;
    default:
        return false;
    }
}

static bool command_draw_basic(const HleCmdDraw *draw)
{
    if (!draw || !draw->count || draw->count > (1u << 20) ||
        draw->vsh || (g_draw_state_valid && g_draw_state.psh) ||
        draw->guest_vb || draw->tex[0] || draw->tex[1] || draw->tex[2] || draw->tex[3] ||
        !draw->nbind || draw->nbind > HLE_DRAW_MAX_BIND) {
        static bool logged;
        if (!logged) {
            logged = true;
            GLES_LOGI("draw skipped: basic GLES slice supports only untextured float-attribute "
                      "draws; Xbox shaders and texture sampling remain pending");
        }
        return true;
    }

    const GLenum topology = draw_topology(draw->prim);
    if (!topology) {
        GLES_LOGE("draw skipped: unsupported primitive topology %u", draw->prim);
        return true;
    }

    const uint8_t pos_fmt = draw->attr[0] & 0xFF;
    const uint8_t color_fmt = draw->attr[2] & 0xFF;
    if (hle_vat_type(pos_fmt) != HLE_VAT_F || hle_vat_count(pos_fmt) != 4) {
        static bool logged_position;
        if (!logged_position) {
            logged_position = true;
            GLES_LOGI("draw skipped: basic GLES path requires float4 position at location 0");
        }
        return true;
    }
    if (hle_vat_count(color_fmt) && hle_vat_count(color_fmt) != 4) {
        return true;
    }
    GLenum color_type = 0;
    GLboolean color_normalized = GL_FALSE;
    uint32_t color_component_bytes = 0;
    if (hle_vat_count(color_fmt) &&
        !draw_vat_gl(color_fmt, &color_type, &color_normalized, &color_component_bytes)) {
        static bool logged_color;
        if (!logged_color) {
            logged_color = true;
            GLES_LOGI("draw skipped: unsupported diffuse vertex format 0x%x", color_fmt);
        }
        return true;
    }

    uint32_t required[HLE_DRAW_MAX_BIND] = {0};
    const unsigned used_locations[] = { 0, 2 };
    for (unsigned i = 0; i < ARRAY_SIZE(used_locations); i++) {
        const unsigned loc = used_locations[i];
        const uint32_t a = draw->attr[loc];
        const uint8_t fmt = a & 0xFF;
        const unsigned count = hle_vat_count(fmt);
        if (!count) continue;
        const uint32_t binding = (a >> 8) & 0xFF;
        if (binding >= draw->nbind) return true;
        GLenum type = 0;
        GLboolean normalized = GL_FALSE;
        uint32_t component_bytes = 0;
        if (loc == 0) {
            type = GL_FLOAT;
            component_bytes = sizeof(float);
        } else {
            type = color_type;
            normalized = color_normalized;
            component_bytes = color_component_bytes;
        }
        const uint32_t end = (a >> 16) + count * component_bytes;
        if (end > required[binding]) required[binding] = end;
    }

    /* The command's count is an index count for indexed draws, not a vertex
     * count. The frontend has rebased the 16-bit indices to the lowest
     * referenced vertex, so the highest index determines the copied range. */
    uint32_t vertex_count = draw->count;
    uint64_t index_bytes = 0;
    const uint16_t *indices = NULL;
    if (draw->ib_off != UINT32_MAX) {
        index_bytes = (uint64_t)draw->count * sizeof(uint16_t);
        const uint64_t index_off = draw->ib_off;
        if ((draw->ib_off & 1u) || index_off > HLE_GLES_UPLOAD_BYTES ||
            index_bytes > HLE_GLES_UPLOAD_BYTES - index_off) {
            GLES_LOGE("draw skipped: invalid 16-bit index range");
            return true;
        }
        indices = (const uint16_t *)(const void *)(g_upload_map + index_off);
        uint32_t max_index = 0;
        for (uint32_t i = 0; i < draw->count; i++) {
            const uint16_t index = hle_lduw_le(g_upload_map + index_off + i * sizeof(uint16_t));
            if (index > max_index) max_index = index;
        }
        vertex_count = max_index + 1;
    }
    if (!vertex_count) return true;

    uint32_t strides[HLE_DRAW_MAX_BIND] = {0};
    glBindVertexArray(g_draw_vao);
    for (unsigned b = 0; b < draw->nbind; b++) {
        if (!required[b]) continue;
        const uint32_t stride = draw->bind_stride[b] ? draw->bind_stride[b] : required[b];
        const uint64_t bytes = (uint64_t)(vertex_count - 1) * stride + required[b];
        const uint64_t off = draw->bind_off[b];
        if (!stride || bytes > HLE_GLES_UPLOAD_BYTES || off > HLE_GLES_UPLOAD_BYTES ||
            bytes > HLE_GLES_UPLOAD_BYTES - off || required[b] > stride) {
            GLES_LOGE("draw skipped: invalid vertex range for binding %u", b);
            return true;
        }
        strides[b] = stride;
        glBindBuffer(GL_ARRAY_BUFFER, g_draw_vbo[b]);
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)bytes, g_upload_map + off, GL_STREAM_DRAW);
    }

    if (indices) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g_draw_ibo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)index_bytes,
                     indices, GL_STREAM_DRAW);
    }

    for (unsigned loc = 0; loc < HLE_DRAW_ATTRS; loc++) {
        glDisableVertexAttribArray(loc);
    }
    for (unsigned loc = 0; loc < HLE_DRAW_ATTRS; loc++) {
        glDisableVertexAttribArray(loc);
    }
    for (unsigned i = 0; i < ARRAY_SIZE(used_locations); i++) {
        const unsigned loc = used_locations[i];
        const uint32_t a = draw->attr[loc];
        const uint8_t fmt = a & 0xFF;
        if (!hle_vat_count(fmt)) continue;
        const uint32_t binding = (a >> 8) & 0xFF;
        GLenum type = GL_FLOAT;
        GLboolean normalized = GL_FALSE;
        uint32_t component_bytes = sizeof(float);
        if (loc == 2) {
            type = color_type;
            normalized = color_normalized;
            component_bytes = color_component_bytes;
        }
        glBindBuffer(GL_ARRAY_BUFFER, g_draw_vbo[binding]);
        glEnableVertexAttribArray(loc);
        glVertexAttribPointer(loc, (GLint)hle_vat_count(fmt), type, normalized,
                              (GLsizei)strides[binding],
                              (const void *)(uintptr_t)(a >> 16));
    }
    /* The basic shader has two inputs. An absent location must have the
     * OpenGL default constant, not an array left enabled by an earlier draw. */
    if (!hle_vat_count(draw->attr[2] & 0xFF)) {
        glVertexAttrib4f(2, 1.0f, 1.0f, 1.0f, 1.0f);
    }

    glUseProgram(g_draw_program);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    if (draw->ib_off == UINT32_MAX) {
        glDrawArrays(topology, 0, (GLsizei)draw->count);
    } else {
        /* pbdraw.c rebases 16-bit indices to the lowest referenced vertex
         * and copies that vertex range to each binding's start. */
        glDrawElements(topology, (GLsizei)draw->count, GL_UNSIGNED_SHORT, NULL);
    }
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        GLES_LOGE("draw GL error 0x%04x (prim %u, count %u)", error, draw->prim, draw->count);
        return false;
    }
    g_draw_count++;
    if (g_draw_count <= 2) {
        GLES_LOGI("HLE draw %llu executed (topology %u, %u elements, %s, %u bindings)",
                  (unsigned long long)g_draw_count, draw->prim, draw->count,
                  draw->ib_off == UINT32_MAX ? "arrays" : "indexed", draw->nbind);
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
        case HLE_OP_STATE:
            g_draw_state = *(const HleCmdState *)payload;
            g_draw_state_valid = true;
            break;
        case HLE_OP_STATE_PART: {
            const HleCmdStatePart *part = payload;
            const uint32_t payload_len = len >= sizeof(*part) ? len - sizeof(*part) : 0;
            if (part->len > payload_len || part->off > sizeof(g_draw_state) ||
                part->len > sizeof(g_draw_state) - part->off) {
                ok = false;
                break;
            }
            memcpy((uint8_t *)&g_draw_state + part->off, part + 1, part->len);
            g_draw_state_valid = true;
            break;
        }
        case HLE_OP_DRAW:
            ok = command_draw_basic((const HleCmdDraw *)payload);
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
        case HLE_OP_TEX:
        case HLE_OP_VSH:
        case HLE_OP_VIS_BEGIN:
        case HLE_OP_VIS_END:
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
