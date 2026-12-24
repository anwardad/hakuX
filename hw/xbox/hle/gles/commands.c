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
#include "hw/xbox/hle/gpu/backend.h"
#include "hw/xbox/hle/mem/barrier.h"
#include "hw/xbox/hle/mem/guestmem.h"
#include "hw/xbox/hle/shader/vattr.h"
#include "hw/xbox/hle/shader/ff.h"
#include "hw/xbox/hle/shader/vsh.h"
#include "hw/xbox/hle/shader/ffhw.h"
#include "hw/xbox/hle/shader/psh.h"
#include "hw/xbox/hle/prop.h"
#include "hw/xbox/hle/tex/xdk.h"

#include <GLES3/gl31.h>
#include <android/log.h>
#include <stdlib.h>

#define LOG_TAG "hakuX-hle-gles"
#define GLES_LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define GLES_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

#define HLE_GLES_UPLOAD_BYTES (64u << 20)
#define HLE_GLES_MAX_TEXTURES 2048
#define HLE_GLES_MAX_VSH 1024
#define HLE_GLES_MAX_VSH_PROGRAMS 512
#define HLE_GLES_VSH_SOURCE_BYTES 65536
#define HLE_GLES_VSH_CONST_BYTES ((HLE_VSH_CONSTANTS + HLE_VSH_CUR_REGS) * 16)

typedef struct HleGlesTexture {
    uint32_t id, xfmt, w, h, levels;
    GLuint object;
} HleGlesTexture;

typedef struct HleGlesVsh {
    uint64_t hash;
    uint32_t nslots;
    uint32_t *tokens;
} HleGlesVsh;

typedef struct HleGlesVshProgram {
    bool alive;
    uint64_t hash;
    HleVshKey key;
    GLuint program;
    GLint tex_loc[HLE_FF_STAGES];
    GLint has_tex_loc[HLE_FF_STAGES];
    bool psh_active;
    bool solid_debug;
    HlePshKey psh_key;
} HleGlesVshProgram;

typedef struct HleGlesAttrib {
    GLenum type;
    GLboolean normalized;
    bool integer;
    uint32_t components;
    uint32_t bytes;
} HleGlesAttrib;

/* Same members as HleFfPush, repacked for a std140 uniform block.
 * bumpl[] and psc[] are uint arrays and therefore require 16-byte std140
 * strides, unlike their tightly packed std430/Vulkan representation. */
typedef struct HleGlesPushStd140 {
    float mvp[16];
    float vp[2];
    uint32_t bump3[2];
    uint32_t tex[4];
    uint32_t tfactor;
    uint32_t _pad0[3];
    uint32_t bumpl[3][4];
    float alpha_ref;
    uint32_t flags;
    float zscale;
    uint32_t fog_color;
    float fog[4];
    uint32_t psc[20][4];
    float scr[4];
    uint32_t bump[4];
} HleGlesPushStd140;

_Static_assert(offsetof(HleGlesPushStd140, bumpl) == 112, "std140 bumpl offset");
_Static_assert(offsetof(HleGlesPushStd140, alpha_ref) == 160, "std140 alpha_ref offset");
_Static_assert(offsetof(HleGlesPushStd140, psc) == 192, "std140 psc offset");
_Static_assert(offsetof(HleGlesPushStd140, scr) == 512, "std140 scr offset");
_Static_assert(offsetof(HleGlesPushStd140, bump) == 528, "std140 bump offset");
_Static_assert(sizeof(HleGlesPushStd140) == 544, "std140 push block size");

static HleGlesTexture g_textures[HLE_GLES_MAX_TEXTURES];
static HleGlesVsh g_vsh[HLE_GLES_MAX_VSH];
static uint32_t g_vsh_count;
static HleGlesVshProgram g_vsh_programs[HLE_GLES_MAX_VSH_PROGRAMS];
static uint32_t g_vsh_program_next;

static bool g_initialized;
static uint32_t g_bound_rt;
static uint32_t g_bound_ds;
static uint32_t g_last_swap;
static uint32_t g_front_surface;
static uint64_t g_swap_count;
static bool g_backend_active;
static bool g_vis_active;
static uint64_t g_total_commands;
static uint64_t g_draw_count;
static uint64_t g_vsh_draw_count;
static uint32_t g_solid_debug_surface;
static HleArena g_upload_alloc;
static uint8_t *g_upload_map;
static HleCmdState g_draw_state;
static bool g_draw_state_valid;
static GLuint g_draw_program;
static GLuint g_draw_vao;
static GLuint g_draw_vbo[HLE_DRAW_MAX_BIND];
static GLuint g_draw_ibo;
static GLuint g_draw_sampler;
static GLuint g_vsh_samplers[HLE_FF_STAGES];
static GLint g_draw_sampler_loc = -1;
static GLint g_draw_use_texture_loc = -1;
static GLint g_draw_mvp_loc = -1;
static GLint g_draw_use_mvp_loc = -1;
static GLuint g_vsh_constants_ubo;
static GLuint g_vsh_push_ubo;

static bool g_psh_debug_mode_checked;
static uint8_t g_psh_debug_mode;

/* Keep the PSH debug views available without forcing them on normal draws.
 * Set debug.hakux.pshdebug to 1..24 before launching the app to select a view. */
static uint8_t psh_debug_mode(void)
{
    if (!g_psh_debug_mode_checked) {
        char value[PROP_VALUE_MAX];
        const int length = hle_prop_get("debug.hakux.pshdebug", value);
        if (length > 0) {
            char *end = NULL;
            const long mode = strtol(value, &end, 10);
            if (end != value && !*end && mode > 0 && mode <= 24) {
                g_psh_debug_mode = (uint8_t)mode;
            }
        }
        g_psh_debug_mode_checked = true;
        if (g_psh_debug_mode) {
            GLES_LOGI("NV2A GLES PSH diagnostic mode %u enabled by debug.hakux.pshdebug",
                      g_psh_debug_mode);
        }
    }
    return g_psh_debug_mode;
}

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
        GLES_LOGE("GLES %s shader compile failed: %s",
                  type == GL_VERTEX_SHADER ? "vertex" : "fragment", log);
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
        "uniform mat4 u_mvp;\n"
        "uniform int u_use_mvp;\n"
        "layout(location=0) in vec4 a_position;\n"
        "layout(location=2) in vec4 a_color;\n"
        "layout(location=4) in vec4 a_texcoord0;\n"
        "out vec4 v_color;\n"
        "out vec2 v_uv;\n"
        "void main() { gl_Position = u_use_mvp != 0 ? u_mvp * a_position : a_position; "
        "v_color = a_color; v_uv = a_texcoord0.xy; }\n";
    static const char fs_source[] =
        "#version 320 es\n"
        "precision highp float;\n"
        "in vec4 v_color;\n"
        "in vec2 v_uv;\n"
        "uniform sampler2D u_texture;\n"
        "uniform int u_use_texture;\n"
        "layout(location=0) out vec4 o_color;\n"
        "void main() { vec4 t = u_use_texture != 0 ? texture(u_texture, v_uv) : vec4(1.0);"
        " o_color = v_color * t; }\n";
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
    glGenSamplers(1, &g_draw_sampler);
    glGenSamplers(HLE_FF_STAGES, g_vsh_samplers);
    g_draw_sampler_loc = glGetUniformLocation(g_draw_program, "u_texture");
    g_draw_use_texture_loc = glGetUniformLocation(g_draw_program, "u_use_texture");
    g_draw_mvp_loc = glGetUniformLocation(g_draw_program, "u_mvp");
    g_draw_use_mvp_loc = glGetUniformLocation(g_draw_program, "u_use_mvp");
    bool stage_samplers_ready = true;
    for (unsigned i = 0; i < HLE_FF_STAGES; i++) stage_samplers_ready &= g_vsh_samplers[i] != 0;
    return g_draw_vao != 0 && g_draw_ibo != 0 && g_draw_sampler != 0 && stage_samplers_ready &&
           g_draw_sampler_loc >= 0 && g_draw_use_texture_loc >= 0 &&
           g_draw_mvp_loc >= 0 && g_draw_use_mvp_loc >= 0;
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
    /* The HLE texture producer expands BC/DXT and A4R4G4B4 to ordinary
     * A8R8G8B8 payloads when these capabilities are false. GLES handles the
     * resulting RGBA/BGRA path; compressed and 4444 sampling are not enabled
     * in this initial backend slice. */
    g_hle_gpu_caps.texture_compression_bc = false;
    g_hle_gpu_caps.texture_format_4444 = false;
    g_hle_gpu_mem.upload_alloc = &g_upload_alloc;
    g_hle_gpu_mem.upload_map = g_upload_map;
    g_hle_gpu_mem.readback_alloc = NULL;
    g_hle_gpu_mem.readback_map = NULL;

    /* Reuse hakuX's existing NV2A GLSL generator, but make its shader interface
     * use an ES 3.2 SSBO for the common push block instead of Vulkan push constants. */
    g_hle_push_ssbo = true;
    g_hle_glsl_zclamp = false;
    g_hle_glsl_zw = false;
    glGenBuffers(1, &g_vsh_constants_ubo);
    glGenBuffers(1, &g_vsh_push_ubo);
    if (!g_vsh_constants_ubo || !g_vsh_push_ubo) {
        GLES_LOGE("could not create NV2A shader constant buffers");
        return false;
    }

    if (!draw_program_init()) {
        GLES_LOGE("basic HLE draw program initialization failed");
        return false;
    }
    g_initialized = true;
    GLES_LOGI("GLES command consumer ready (front-end ring, 64 MiB upload arena, context thread)");
    return true;
}

bool hle_gles_backend_init(void)
{
    if (!hle_gles_commands_init() || hle_tl_gles_init() != 0) {
        GLES_LOGE("GLES game backend initialization failed");
        return false;
    }
    g_backend_active = true;
    GLES_LOGI("GLES game backend ready; Xbox HLE may start without Vulkan");
    return true;
}

bool hle_gles_backend_active(void)
{
    return g_backend_active;
}

uint32_t hle_gles_backend_front_surface(void)
{
    return g_front_surface;
}

uint64_t hle_gles_backend_swap_count(void)
{
    return g_swap_count;
}

uint64_t hle_gles_backend_draw_count(void)
{
    return g_draw_count;
}

uint32_t hle_gles_backend_bound_render_target(void)
{
    return g_bound_rt;
}

uint32_t hle_gles_backend_solid_debug_surface(void)
{
    return g_solid_debug_surface;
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


static HleGlesTexture *texture_find(uint32_t id)
{
    if (!id) return NULL;
    for (unsigned i = 0; i < HLE_GLES_MAX_TEXTURES; i++) {
        if (g_textures[i].id == id) return &g_textures[i];
    }
    return NULL;
}

static GLuint texture_handle(uint32_t id, uint32_t *levels)
{
    GLuint surface = hle_gles_surface_texture(id);
    if (surface) {
        if (levels) *levels = 1;
        return surface;
    }
    HleGlesTexture *t = texture_find(id);
    if (levels) *levels = t ? t->levels : 0;
    return t ? t->object : 0;
}

static void texture_destroy(uint32_t id)
{
    HleGlesTexture *t = texture_find(id);
    if (!t) return;
    if (t->object) glDeleteTextures(1, &t->object);
    memset(t, 0, sizeof(*t));
}

static bool texture_define(const HleCmdTex *c)
{
    if (!c || !c->id || !c->w || !c->h || c->w > 4096 || c->h > 4096 ||
        c->d != 1 || c->faces != 1 || !c->levels || c->levels > 16 ||
        c->arena_off > HLE_GLES_UPLOAD_BYTES || c->arena_len > HLE_GLES_UPLOAD_BYTES - c->arena_off) {
        GLES_LOGE("texture command has unsupported dimensions or storage");
        return true;
    }

    bool bgra = false, opaque = false, rgba = false;
    switch (c->xfmt) {
    case HLE_XFMT_A8R8G8B8: case HLE_XFMT_LIN_A8R8G8B8:
        bgra = true;
        break;
    case HLE_XFMT_X8R8G8B8: case HLE_XFMT_LIN_X8R8G8B8:
        bgra = opaque = true;
        break;
    case HLE_XFMT_A8B8G8R8: case HLE_XFMT_LIN_A8B8G8R8:
        rgba = true;
        break;
    default:
        GLES_LOGI("texture %u skipped: GLES texture slice does not map Xbox format 0x%x yet",
                  c->id, c->xfmt);
        return true;
    }

    uint64_t total = 0;
    for (uint32_t level = 0; level < c->levels; level++) {
        uint32_t w = MAX(c->w >> level, 1u);
        uint32_t h = MAX(c->h >> level, 1u);
        total += (uint64_t)w * h * 4u;
    }
    if (total > c->arena_len || total > HLE_GLES_UPLOAD_BYTES - c->arena_off) {
        GLES_LOGE("texture %u has a truncated arena payload", c->id);
        return true;
    }

    HleGlesTexture *t = texture_find(c->id);
    if (!t) {
        for (unsigned i = 0; i < HLE_GLES_MAX_TEXTURES; i++) {
            if (!g_textures[i].id) {
                t = &g_textures[i];
                break;
            }
        }
    }
    if (!t) {
        GLES_LOGE("GLES texture table full (id %u)", c->id);
        return true;
    }
    if (t->object) glDeleteTextures(1, &t->object);
    memset(t, 0, sizeof(*t));
    glGenTextures(1, &t->object);
    if (!t->object) return false;

    GLint old_unpack = 4;
    glGetIntegerv(GL_UNPACK_ALIGNMENT, &old_unpack);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glBindTexture(GL_TEXTURE_2D, t->object);
    uint32_t pos = c->arena_off;
    for (uint32_t level = 0; level < c->levels; level++) {
        const uint32_t w = MAX(c->w >> level, 1u);
        const uint32_t h = MAX(c->h >> level, 1u);
        const size_t bytes = (size_t)w * h * 4u;
        const uint8_t *src = g_upload_map + pos;
        uint8_t *converted = NULL;
        const uint8_t *pixels = src;
        if (bgra || opaque) {
            converted = malloc(bytes);
            if (!converted) {
                glPixelStorei(GL_UNPACK_ALIGNMENT, old_unpack);
                glDeleteTextures(1, &t->object);
                memset(t, 0, sizeof(*t));
                return false;
            }
            for (size_t p = 0; p < (size_t)w * h; p++) {
                converted[p * 4 + 0] = src[p * 4 + 2];
                converted[p * 4 + 1] = src[p * 4 + 1];
                converted[p * 4 + 2] = src[p * 4 + 0];
                converted[p * 4 + 3] = opaque ? 255 : src[p * 4 + 3];
            }
            pixels = converted;
        } else if (!rgba) {
            glPixelStorei(GL_UNPACK_ALIGNMENT, old_unpack);
            glDeleteTextures(1, &t->object);
            memset(t, 0, sizeof(*t));
            return true;
        }
        glTexImage2D(GL_TEXTURE_2D, (GLint)level, GL_RGBA8, (GLsizei)w, (GLsizei)h,
                     0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
        free(converted);
        pos += (uint32_t)bytes;
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, (GLint)c->levels - 1);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER,
                    c->levels > 1 ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ALIGNMENT, old_unpack);

    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        GLES_LOGE("texture %u upload GL error 0x%04x", c->id, error);
        glDeleteTextures(1, &t->object);
        memset(t, 0, sizeof(*t));
        return false;
    }
    *t = (HleGlesTexture){ .id = c->id, .xfmt = c->xfmt, .w = c->w,
                           .h = c->h, .levels = c->levels, .object = t->object };
    GLES_LOGI("texture %u uploaded (%ux%u, %u mip levels, Xbox format 0x%x)",
              c->id, c->w, c->h, c->levels, c->xfmt);
    return true;
}

static GLenum sampler_address(uint32_t mode)
{
    switch (mode & 7u) {
    case 2: return GL_MIRRORED_REPEAT;
    case 3: case 4: case 5: return GL_CLAMP_TO_EDGE;
    default: return GL_REPEAT;
    }
}

static void sampler_apply(GLuint sampler, const uint32_t *tss, uint32_t levels)
{
    const bool mag_linear = (tss[3] & 7u) >= 2;
    const bool min_linear = (tss[4] & 7u) >= 2;
    const uint32_t mip = tss[5] & 7u;
    GLint min_filter = min_linear ? GL_LINEAR : GL_NEAREST;
    if (levels > 1 && mip) {
        if (mip >= 2) {
            min_filter = min_linear ? GL_LINEAR_MIPMAP_LINEAR : GL_NEAREST_MIPMAP_LINEAR;
        } else {
            min_filter = min_linear ? GL_LINEAR_MIPMAP_NEAREST : GL_NEAREST_MIPMAP_NEAREST;
        }
    }
    glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, min_filter);
    glSamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, mag_linear ? GL_LINEAR : GL_NEAREST);
    glSamplerParameteri(sampler, GL_TEXTURE_WRAP_S, sampler_address(tss[0]));
    glSamplerParameteri(sampler, GL_TEXTURE_WRAP_T, sampler_address(tss[1]));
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


static HleGlesVsh *vsh_find(uint64_t hash)
{
    for (uint32_t i = 0; i < g_vsh_count; i++) {
        if (g_vsh[i].hash == hash) return &g_vsh[i];
    }
    return NULL;
}

static bool vsh_store(const HleCmdVsh *cmd, uint32_t payload_bytes)
{
    if (!cmd || !cmd->hash || cmd->nslots == 0 || cmd->nslots > HLE_VSH_MAX_SLOTS ||
        (uint64_t)cmd->nslots * 16u > payload_bytes) {
        GLES_LOGE("invalid Xbox vertex-program upload (slots %u, bytes %u)",
                  cmd ? cmd->nslots : 0, payload_bytes);
        return false;
    }
    HleGlesVsh *entry = vsh_find(cmd->hash);
    if (entry) return true;
    if (g_vsh_count >= HLE_GLES_MAX_VSH) {
        GLES_LOGE("vertex-program cache full at %u programs", g_vsh_count);
        return false;
    }
    uint32_t *tokens = malloc((size_t)cmd->nslots * 16u);
    if (!tokens) return false;
    memcpy(tokens, cmd + 1, (size_t)cmd->nslots * 16u);
    entry = &g_vsh[g_vsh_count++];
    entry->hash = cmd->hash;
    entry->nslots = cmd->nslots;
    entry->tokens = tokens;
    GLES_LOGI("cached Xbox vertex program %016llx (%u slots)",
              (unsigned long long)cmd->hash, cmd->nslots);
    return true;
}

static bool shader_replace(char *source, size_t cap, const char *from, const char *to)
{
    char *at = strstr(source, from);
    if (!at) return false;
    const size_t old_len = strlen(from), new_len = strlen(to);
    const size_t tail_len = strlen(at + old_len);
    const size_t used = strlen(source);
    if (new_len > old_len && used + (new_len - old_len) + 1 > cap) return false;
    memmove(at + new_len, at + old_len, tail_len + 1);
    memcpy(at, to, new_len);
    return true;
}

static bool shader_make_es(const HleVshKey *key, const uint32_t *tokens,
                           uint32_t nslots, char *source, size_t cap)
{
    size_t written = hle_ffhw_is(tokens, nslots)
        ? hle_ffhw_glsl(tokens, nslots, key, source, cap)
        : hle_vsh_glsl(tokens, nslots, key, source, cap);
    if (!written || written >= cap) {
        GLES_LOGE("NV2A vertex shader translation failed (slots %u)", nslots);
        return false;
    }
    if (!shader_replace(source, cap, "#version 450\n",
                        "#version 320 es\nprecision highp float;\nprecision highp int;\n")) {
        GLES_LOGE("NV2A vertex shader has an unexpected GLSL version header");
        return false;
    }
    if (!shader_replace(source, cap, "layout(set = 1, binding = 0, std140)",
                        "layout(std140, binding = 0)")) {
        GLES_LOGE("NV2A vertex shader constant block layout was not found");
        return false;
    }
    if (!shader_replace(source, cap,
                        "layout(set = 3, binding = 0, std430) readonly buffer Push",
                        "layout(std140, binding = 1) uniform Push")) {
        GLES_LOGE("NV2A vertex shader push block declaration was not found");
        return false;
    }
    return true;
}


static bool shader_make_psh_es(const HlePshKey *key, char *source, size_t cap)
{
    unsigned unsupported = 0;
    const size_t written = hle_psh_glsl(key, source, cap, &unsupported);
    if (!written || written >= cap) {
        GLES_LOGE("NV2A pixel shader translation failed");
        return false;
    }
    if (!shader_replace(source, cap,
                        "#version 450\n#extension GL_EXT_nonuniform_qualifier : require\n",
                        "#version 320 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\nprecision highp samplerCube;\nprecision highp sampler3D;\n")) {
        GLES_LOGE("NV2A pixel shader has an unexpected GLSL version header");
        return false;
    }
    if (!shader_replace(source, cap,
                        "layout(set = 3, binding = 0, std430) readonly buffer Push",
                        "layout(std140, binding = 1) uniform Push") &&
        !shader_replace(source, cap,
                        "layout(push_constant, std430) uniform Push",
                        "layout(std140, binding = 1) uniform Push")) {
        GLES_LOGE("NV2A pixel shader push block layout was not found");
        return false;
    }
    if (!shader_replace(source, cap,
                        "layout(set = 0, binding = 0) uniform texture2D uTex2D[];",
                        "uniform sampler2D uTex2D[4];") ||
        !shader_replace(source, cap,
                        "layout(set = 0, binding = 1) uniform sampler uSmp[];\n", "") ||
        !shader_replace(source, cap,
                        "layout(set = 0, binding = 2) uniform textureCube uTexCube[];",
                        "uniform samplerCube uTexCube[4];") ||
        !shader_replace(source, cap,
                        "layout(set = 0, binding = 3) uniform texture3D uTex3D[];",
                        "uniform sampler3D uTex3D[4];")) {
        GLES_LOGE("NV2A pixel shader texture descriptors could not be adapted to GLES");
        return false;
    }
    while (shader_replace(source, cap,
                          "sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)])",
                          "uTex2D[ti]")) {}
    while (shader_replace(source, cap,
                          "sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[0])",
                          "uTex2D[ti]")) {}
    while (shader_replace(source, cap,
                          "sampler3D(uTex3D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)])",
                          "uTex3D[ti]")) {}
    while (shader_replace(source, cap,
                          "samplerCube(uTexCube[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)])",
                          "uTexCube[ti]")) {}
    while (shader_replace(source, cap, "nonuniformEXT(", "(")) {}
    GLES_LOGI("generated NV2A GLES pixel shader: combiners=%u tex_modes=%05x dot_map=%03x input_tex=%06x unsupported=%x debug=%u",
              key->count & 0xFFu, key->tex_modes, key->dot_map, key->input_tex, unsupported, key->debug);
    if (unsupported) {
        GLES_LOGI("NV2A GLES pixel shader has unsupported texture modes 0x%x", unsupported);
    }
    return true;
}

static GLuint vsh_program_get(uint64_t hash, const HleVshKey *key,
                              const uint32_t *tokens, uint32_t nslots,
                              const HlePshKey *psh_key, bool solid_debug,
                              GLint tex_loc[HLE_FF_STAGES],
                              GLint has_tex_loc[HLE_FF_STAGES])
{
    for (unsigned i = 0; i < HLE_GLES_MAX_VSH_PROGRAMS; i++) {
        HleGlesVshProgram *p = &g_vsh_programs[i];
        if (p->alive && p->hash == hash && p->psh_active == (psh_key != NULL) &&
            p->solid_debug == solid_debug &&
            !memcmp(&p->key, key, sizeof(*key)) &&
            (!psh_key || !memcmp(&p->psh_key, psh_key, sizeof(*psh_key)))) {
            memcpy(tex_loc, p->tex_loc, sizeof(p->tex_loc));
            memcpy(has_tex_loc, p->has_tex_loc, sizeof(p->has_tex_loc));
            return p->program;
        }
    }

    char *vs_source = malloc(HLE_GLES_VSH_SOURCE_BYTES);
    if (!vs_source) return 0;
    if (!shader_make_es(key, tokens, nslots, vs_source, HLE_GLES_VSH_SOURCE_BYTES)) {
        free(vs_source);
        return 0;
    }

    char *fs_source = malloc(HLE_GLES_VSH_SOURCE_BYTES);
    if (!fs_source) {
        free(vs_source);
        return 0;
    }
    if (solid_debug) {
        snprintf(fs_source, HLE_GLES_VSH_SOURCE_BYTES,
            "#version 320 es\n"
            "precision highp float;\n"
            "layout(location=0) out vec4 oColor;\n"
            "void main() { oColor = vec4(1.0, 0.0, 1.0, 1.0); }\n");
        GLES_LOGI("GLES diagnostic: using solid magenta fragment shader for initial VSH draws");
    } else if (psh_key &&
               !shader_make_psh_es(psh_key, fs_source, HLE_GLES_VSH_SOURCE_BYTES)) {
        free(vs_source);
        free(fs_source);
        return 0;
    }
    const char *flat = key->flat ? "flat " : "";
    if (!psh_key && !solid_debug) snprintf(fs_source, HLE_GLES_VSH_SOURCE_BYTES,
        "#version 320 es\n"
        "precision highp float;\n"
        "precision highp int;\n"
        "precision highp sampler2D;\n"
        "layout(location=0) %sin vec4 vDiffuse;\n"
        "layout(location=1) %sin vec4 vSpecular;\n"
        "layout(location=2) in vec4 vTex0;\n"
        "layout(location=3) in vec4 vTex1;\n"
        "layout(location=4) in vec4 vTex2;\n"
        "layout(location=5) in vec4 vTex3;\n"
        "uniform sampler2D uTexture0; uniform sampler2D uTexture1;\n"
        "uniform sampler2D uTexture2; uniform sampler2D uTexture3;\n"
        "uniform int uHasTexture0; uniform int uHasTexture1;\n"
        "uniform int uHasTexture2; uniform int uHasTexture3;\n"
        "layout(location=0) out vec4 oColor;\n"
        "void main() {\n"
        "  vec4 color = vDiffuse;\n"
        "  bool hasColor = dot(color.rgb, color.rgb) > 1.0e-8;\n"
        "  if (uHasTexture0 != 0) { float q=abs(vTex0.w)>1.0e-20?vTex0.w:1.0;"
        " vec4 t=texture(uTexture0,vTex0.xy/q); color=hasColor?color*t:t; hasColor=true; }\n"
        "  if (uHasTexture1 != 0) { float q=abs(vTex1.w)>1.0e-20?vTex1.w:1.0;"
        " vec4 t=texture(uTexture1,vTex1.xy/q); color=hasColor?color*t:t; hasColor=true; }\n"
        "  if (uHasTexture2 != 0) { float q=abs(vTex2.w)>1.0e-20?vTex2.w:1.0;"
        " vec4 t=texture(uTexture2,vTex2.xy/q); color=hasColor?color*t:t; hasColor=true; }\n"
        "  if (uHasTexture3 != 0) { float q=abs(vTex3.w)>1.0e-20?vTex3.w:1.0;"
        " vec4 t=texture(uTexture3,vTex3.xy/q); color=hasColor?color*t:t; hasColor=true; }\n"
        "  oColor = clamp(color + vSpecular, 0.0, 1.0);\n"
        "}\n", flat, flat);
    GLuint vs = draw_shader(GL_VERTEX_SHADER, vs_source);
    GLuint fs = draw_shader(GL_FRAGMENT_SHADER, fs_source);
    free(vs_source);
    free(fs_source);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 0;
    }

    GLuint program = glCreateProgram();
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint linked = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (linked != GL_TRUE) {
        char log[1024] = "";
        glGetProgramInfoLog(program, sizeof(log), NULL, log);
        GLES_LOGE("NV2A GLES program link failed (pixel shader active=%u): %s", psh_key != NULL, log);
        glDeleteProgram(program);
        return 0;
    }

    GLint samplers[HLE_FF_STAGES];
    GLint has_textures[HLE_FF_STAGES];
    if (psh_key) {
        for (unsigned stage = 0; stage < HLE_FF_STAGES; stage++) {
            samplers[stage] = has_textures[stage] = -1;
        }
        glUseProgram(program);
        const GLint tex2d_units[HLE_FF_STAGES] = {0, 1, 2, 3};
        const GLint cube_units[HLE_FF_STAGES] = {4, 5, 6, 7};
        const GLint tex3d_units[HLE_FF_STAGES] = {8, 9, 10, 11};
        GLint loc = glGetUniformLocation(program, "uTex2D[0]");
        if (loc >= 0) glUniform1iv(loc, HLE_FF_STAGES, tex2d_units);
        loc = glGetUniformLocation(program, "uTexCube[0]");
        if (loc >= 0) glUniform1iv(loc, HLE_FF_STAGES, cube_units);
        loc = glGetUniformLocation(program, "uTex3D[0]");
        if (loc >= 0) glUniform1iv(loc, HLE_FF_STAGES, tex3d_units);
    } else {
        char uniform_name[32];
        for (unsigned stage = 0; stage < HLE_FF_STAGES; stage++) {
            snprintf(uniform_name, sizeof(uniform_name), "uTexture%u", stage);
            samplers[stage] = glGetUniformLocation(program, uniform_name);
            snprintf(uniform_name, sizeof(uniform_name), "uHasTexture%u", stage);
            has_textures[stage] = glGetUniformLocation(program, uniform_name);
            if (samplers[stage] < 0 || has_textures[stage] < 0) {
                GLES_LOGE("NV2A GLES program lost stage-%u sampler uniforms", stage);
                glDeleteProgram(program);
                return 0;
            }
        }
    }

    HleGlesVshProgram *slot = &g_vsh_programs[g_vsh_program_next++ %
                                               HLE_GLES_MAX_VSH_PROGRAMS];
    if (slot->alive && slot->program) glDeleteProgram(slot->program);
    *slot = (HleGlesVshProgram){ .alive = true, .hash = hash, .key = *key,
                                 .program = program, .psh_active = psh_key != NULL,
                                 .solid_debug = solid_debug };
    if (psh_key) slot->psh_key = *psh_key;
    memcpy(slot->tex_loc, samplers, sizeof(samplers));
    memcpy(slot->has_tex_loc, has_textures, sizeof(has_textures));
    memcpy(tex_loc, samplers, sizeof(samplers));
    memcpy(has_tex_loc, has_textures, sizeof(has_textures));
    if (psh_key) {
        GLES_LOGI("linked NV2A GLES pixel shader: vsh=%016llx combiners=%u tex_modes=%05x fbfetch=%02x shadow=%02x alpha_test=%u",
                  (unsigned long long)hash, psh_key->count & 0xFFu, psh_key->tex_modes,
                  psh_key->fbfetch, psh_key->shadow, psh_key->alpha_test);
    }
    GLES_LOGI("compiled NV2A GLES vertex program %016llx (slots %u, in=%04x int=%04x cmp=%04x)",
              (unsigned long long)hash, nslots, key->in_mask, key->int_mask, key->cmp_mask);
    return program;
}

static bool vsh_attribute_info(uint8_t fmt, HleGlesAttrib *out)
{
    memset(out, 0, sizeof(*out));
    const unsigned count = hle_vat_count(fmt);
    if (!count || count > 4) return false;
    out->components = count;
    switch (hle_vat_type(fmt)) {
    case HLE_VAT_F:
        out->type = GL_FLOAT; out->bytes = 4 * count; return true;
    case HLE_VAT_UB_D3D:
    case HLE_VAT_UB_OGL:
        out->type = GL_UNSIGNED_BYTE; out->normalized = GL_TRUE;
        out->bytes = count; return true;
    case HLE_VAT_S1:
        out->type = GL_SHORT; out->normalized = GL_TRUE;
        out->bytes = 2 * count; return true;
    case HLE_VAT_S32K:
        out->type = GL_SHORT; out->integer = true;
        out->bytes = 2 * count; return true;
    case HLE_VAT_CMP:
        out->type = GL_UNSIGNED_SHORT; out->integer = true;
        out->components = 2; out->bytes = 4; return true;
    default:
        return false;
    }
}

static GLenum vsh_depth_func(uint32_t func)
{
    switch (func >= 0x200 ? func - 0x200 : func) {
    case 1: return GL_NEVER;
    case 2: return GL_LESS;
    case 3: return GL_EQUAL;
    case 4: return GL_LEQUAL;
    case 5: return GL_GREATER;
    case 6: return GL_NOTEQUAL;
    case 7: return GL_GEQUAL;
    default: return GL_ALWAYS;
    }
}


/* The Vulkan backend keys these same 5659 render states into its draw
 * pipeline. Keep the GLES path on the same D3D state translation rather than
 * forcing opaque, unstencilled, uncullled draws. */
static GLenum vsh_blend_factor(uint32_t factor)
{
    switch (factor) {
    case 0:      return GL_ZERO;
    case 1:      return GL_ONE;
    case 0x300:  return GL_SRC_COLOR;
    case 0x301:  return GL_ONE_MINUS_SRC_COLOR;
    case 0x302:  return GL_SRC_ALPHA;
    case 0x303:  return GL_ONE_MINUS_SRC_ALPHA;
    case 0x304:  return GL_DST_ALPHA;
    case 0x305:  return GL_ONE_MINUS_DST_ALPHA;
    case 0x306:  return GL_DST_COLOR;
    case 0x307:  return GL_ONE_MINUS_DST_COLOR;
    case 0x308:  return GL_SRC_ALPHA_SATURATE;
    case 0x8001: return GL_CONSTANT_COLOR;
    case 0x8002: return GL_ONE_MINUS_CONSTANT_COLOR;
    case 0x8003: return GL_CONSTANT_ALPHA;
    case 0x8004: return GL_ONE_MINUS_CONSTANT_ALPHA;
    default:     return GL_ONE;
    }
}

static GLenum vsh_blend_equation(uint32_t op)
{
    switch (op) {
    case 0x800A: return GL_FUNC_SUBTRACT;
    case 0x800B: return GL_FUNC_REVERSE_SUBTRACT;
    case 0x8007: return GL_MIN;
    case 0x8008: return GL_MAX;
    case 0xF005: return GL_FUNC_REVERSE_SUBTRACT;
    case 0xF006: return GL_FUNC_ADD;
    default:     return GL_FUNC_ADD;
    }
}

static GLenum vsh_stencil_op(uint32_t op)
{
    switch (op) {
    case 0:      return GL_ZERO;
    case 0x1E01: return GL_REPLACE;
    case 0x1E02: return GL_INCR;
    case 0x1E03: return GL_DECR;
    case 0x150A: return GL_INVERT;
    case 0x8507: return GL_INCR_WRAP;
    case 0x8508: return GL_DECR_WRAP;
    default:     return GL_KEEP;
    }
}

static void vsh_apply_raster_state(void)
{
    const uint32_t *rs = g_draw_state.rs;

    /* Colour write mask: the register array stores each D3D channel in a byte. */
    const uint32_t cw = rs[67];
    glColorMask((cw >> 16) & 1u ? GL_TRUE : GL_FALSE,
                (cw >> 8) & 1u ? GL_TRUE : GL_FALSE,
                cw & 1u ? GL_TRUE : GL_FALSE,
                (cw >> 24) & 1u ? GL_TRUE : GL_FALSE);

    /* Alpha blending and the Xbox blend constant. */
    if (rs[59]) {
        glEnable(GL_BLEND);
        glBlendFuncSeparate(vsh_blend_factor(rs[62]), vsh_blend_factor(rs[63]),
                            vsh_blend_factor(rs[62]), vsh_blend_factor(rs[63]));
        glBlendEquation(vsh_blend_equation(rs[74]));
        const uint32_t bc = rs[75];
        glBlendColor(((bc >> 16) & 0xFFu) / 255.0f,
                     ((bc >> 8) & 0xFFu) / 255.0f,
                     (bc & 0xFFu) / 255.0f,
                     ((bc >> 24) & 0xFFu) / 255.0f);
    } else {
        glDisable(GL_BLEND);
    }

    /* D3DCULL_* and D3DFRONTFACE use the same mapping as the Vulkan backend. */
    const uint32_t cull = rs[147], front = rs[146];
    glFrontFace(front == 0x901u ? GL_CCW : GL_CW);
    if (!cull) {
        glDisable(GL_CULL_FACE);
    } else {
        glCullFace(cull == front ? GL_FRONT : GL_BACK);
        glEnable(GL_CULL_FACE);
    }

    /* Depth and stencil are stateful on the NV2A; do not silently discard
     * stencil-tested passes as the first GLES prototype did. */
    if (g_bound_ds && rs[143] != 0) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(vsh_depth_func(rs[57]));
        glDepthMask(rs[64] ? GL_TRUE : GL_FALSE);
    } else {
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
    }

    if (g_bound_ds && rs[144] && hle_gles_surface_has_stencil(g_bound_ds)) {
        glEnable(GL_STENCIL_TEST);
        glStencilFunc(vsh_depth_func(rs[70]), rs[71] & 0xFFu, rs[72] & 0xFFu);
        glStencilOp(vsh_stencil_op(rs[145]), vsh_stencil_op(rs[69]),
                    vsh_stencil_op(rs[68]));
        glStencilMask(rs[73] & 0xFFu);
    } else {
        glDisable(GL_STENCIL_TEST);
        glStencilMask(0xFFu);
    }
}

static bool command_draw_vsh(const HleCmdDraw *draw)
{
    if (draw) {
        static unsigned logged_attempts;
        if (logged_attempts++ < 64) {
            GLES_LOGI("VSH draw attempt %u: hash=%016llx count=%u psh=%u textures=%u/%u/%u/%u rt=%u ds=%u binds=%u guest=%08x state=%u",
                      logged_attempts, (unsigned long long)draw->vsh, draw->count,
                      g_draw_state_valid ? g_draw_state.psh : 0,
                      draw->tex[0], draw->tex[1], draw->tex[2], draw->tex[3],
                      g_bound_rt, g_bound_ds, draw->nbind, draw->guest_vb, g_draw_state_valid);
        }
    }
    if (!draw || !draw->count || draw->count > (1u << 20) || !draw->vsh ||
        draw->guest_vb || !draw->nbind || draw->nbind > HLE_DRAW_MAX_BIND ||
        !g_draw_state_valid) {
        static unsigned logged;
        if (logged++ < 12 && draw) {
            GLES_LOGI("VSH draw unsupported: count=%u vsh=%016llx guest=%08x tex=%u/%u/%u/%u "
                      "binds=%u state=%u", draw->count, (unsigned long long)draw->vsh,
                      draw->guest_vb, draw->tex[0], draw->tex[1], draw->tex[2], draw->tex[3],
                      draw->nbind, g_draw_state_valid);
        }
        return true;
    }

    HleGlesVsh *program = vsh_find(draw->vsh);
    if (!program) {
        GLES_LOGE("draw references missing Xbox vertex program %016llx",
                  (unsigned long long)draw->vsh);
        return true;
    }
    const GLenum topology = draw_topology(draw->prim);
    if (!topology) {
        GLES_LOGE("VSH draw has unsupported topology %u", draw->prim);
        return true;
    }

    HleVshKey key;
    memset(&key, 0, sizeof(key));
    key.flat = g_draw_state.rs[66] == 0x1D00;
    key.spec_off = !g_draw_state.spec;
    key.wbuf = g_bound_ds && g_draw_state.rs[143] == 2;
    key.zfree = !g_bound_ds || g_draw_state.rs[143] == 0;
    key.fog_table = g_draw_state.rs[92] && (g_draw_state.rs[93] & 3u);
    key.zclamp = g_draw_state.zclamp != 0;

    HleGlesAttrib attr[HLE_DRAW_ATTRS];
    bool attr_valid[HLE_DRAW_ATTRS] = {0};
    uint32_t required[HLE_DRAW_MAX_BIND] = {0};
    for (unsigned loc = 0; loc < HLE_DRAW_ATTRS; loc++) {
        const uint32_t a = draw->attr[loc];
        const uint8_t fmt = a & 0xFF;
        if (!hle_vat_count(fmt)) continue;
        const uint32_t binding = (a >> 8) & 0xFF;
        if (binding >= draw->nbind || !vsh_attribute_info(fmt, &attr[loc])) continue;
        attr_valid[loc] = true;
        key.in_mask |= 1u << loc;
        if (hle_vat_type(fmt) == HLE_VAT_S32K) key.int_mask |= 1u << loc;
        if (hle_vat_type(fmt) == HLE_VAT_CMP) key.cmp_mask |= 1u << loc;
        const uint32_t end = (a >> 16) + attr[loc].bytes;
        if (end > required[binding]) required[binding] = end;
    }

    uint32_t vertex_count = draw->count;
    uint32_t max_index = 0;
    uint64_t index_bytes = 0;
    const uint16_t *indices = NULL;
    if (draw->ib_off != UINT32_MAX) {
        index_bytes = (uint64_t)draw->count * sizeof(uint16_t);
        const uint64_t index_off = draw->ib_off;
        if ((draw->ib_off & 1u) || index_off > HLE_GLES_UPLOAD_BYTES ||
            index_bytes > HLE_GLES_UPLOAD_BYTES - index_off) {
            GLES_LOGE("VSH draw has an invalid 16-bit index range");
            return true;
        }
        indices = (const uint16_t *)(const void *)(g_upload_map + index_off);
        for (uint32_t i = 0; i < draw->count; i++) {
            const uint16_t index = hle_lduw_le(g_upload_map + index_off + i * sizeof(uint16_t));
            if (index > max_index) max_index = index;
        }
        vertex_count = max_index + 1;
    }
    if (!vertex_count) return true;

    if (g_vsh_draw_count < 8) {
        const uint32_t pos_attr = draw->attr[0];
        const uint32_t pos_binding = (pos_attr >> 8) & 0xFFu;
        const uint32_t pos_stride = pos_binding < draw->nbind
            ? draw->bind_stride[pos_binding] : 0;
        const uint32_t pos_offset = pos_binding < draw->nbind
            ? draw->bind_off[pos_binding] : 0;
        GLES_LOGI("GLES VSH geometry: draw=%llu prim=%u topology=0x%x count=%u indexed=%u max_index=%u vertices=%u inputs=0x%04x pos_attr=0x%08x pos_binding=%u pos_stride=%u pos_off=%u",
                  (unsigned long long)g_vsh_draw_count, draw->prim, topology,
                  draw->count, indices != NULL, max_index, vertex_count, key.in_mask,
                  pos_attr, pos_binding, pos_stride, pos_offset);
    }

    uint32_t strides[HLE_DRAW_MAX_BIND] = {0};
    glBindVertexArray(g_draw_vao);
    for (unsigned b = 0; b < draw->nbind; b++) {
        if (!required[b]) continue;
        const uint32_t stride = draw->bind_stride[b] ? draw->bind_stride[b] : required[b];
        const uint64_t bytes = (uint64_t)(vertex_count - 1) * stride + required[b];
        const uint64_t off = draw->bind_off[b];
        if (!stride || off > HLE_GLES_UPLOAD_BYTES || bytes > HLE_GLES_UPLOAD_BYTES - off ||
            required[b] > stride) {
            GLES_LOGE("VSH draw vertex range invalid (binding %u off=%u stride=%u vertices=%u)",
                      b, draw->bind_off[b], stride, vertex_count);
            return true;
        }
        strides[b] = stride;
        glBindBuffer(GL_ARRAY_BUFFER, g_draw_vbo[b]);
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)bytes, g_upload_map + off, GL_STREAM_DRAW);
    }

    if (indices) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g_draw_ibo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)index_bytes, indices, GL_STREAM_DRAW);
    }
    for (unsigned loc = 0; loc < HLE_DRAW_ATTRS; loc++) glDisableVertexAttribArray(loc);
    for (unsigned loc = 0; loc < HLE_DRAW_ATTRS; loc++) {
        if (!attr_valid[loc]) continue;
        const uint32_t a = draw->attr[loc];
        const uint32_t binding = (a >> 8) & 0xFF;
        glBindBuffer(GL_ARRAY_BUFFER, g_draw_vbo[binding]);
        glEnableVertexAttribArray(loc);
        if (attr[loc].integer) {
            glVertexAttribIPointer(loc, (GLint)attr[loc].components, attr[loc].type,
                                   (GLsizei)strides[binding], (const void *)(uintptr_t)(a >> 16));
        } else {
            glVertexAttribPointer(loc, (GLint)attr[loc].components, attr[loc].type,
                                  attr[loc].normalized, (GLsizei)strides[binding],
                                  (const void *)(uintptr_t)(a >> 16));
        }
    }

    if (draw->consts_off > HLE_GLES_UPLOAD_BYTES ||
        HLE_GLES_VSH_CONST_BYTES > HLE_GLES_UPLOAD_BYTES - draw->consts_off) {
        GLES_LOGE("VSH draw constant block is outside upload arena");
        return true;
    }
    uint32_t tw = 0, th = 0;
    hle_gles_surface_size(g_bound_rt, &tw, &th);
    if (!tw || !th) {
        GLES_LOGE("VSH draw has no valid render-target dimensions");
        return true;
    }
    const float xs = (float)MAX(g_draw_state.xs, 1u);
    const float ys = (float)MAX(g_draw_state.ys, 1u);
    const float aax = g_draw_state.aa ? xs : 1.0f;
    const float aay = g_draw_state.aa ? ys : 1.0f;
    HleFfPush push;
    memset(&push, 0, sizeof(push));
    memcpy(push.mvp, g_draw_state.mvp, sizeof(push.mvp));
    push.vp[0] = 2.0f * aax / (float)tw;
    push.vp[1] = -2.0f * aay / (float)th;
    push.zscale = draw->zscale;
    push.fog_color = g_draw_state.rs[138];
    memcpy(&push.fog[0], &g_draw_state.rs[94], sizeof(float));
    memcpy(&push.fog[1], &g_draw_state.rs[95], sizeof(float));
    memcpy(&push.fog[2], &g_draw_state.rs[96], sizeof(float));
    HlePshKey psh_key;
    const HlePshKey *active_psh = NULL;
    if (g_draw_state.psh) {
        enum {
            RS_ALPHAFUNC = 58, RS_ALPHATESTENABLE = 60, RS_ALPHAREF = 61,
            RS_SHADEMODE = 66, RS_FOGENABLE = 92, RS_FOGTABLEMODE = 93,
            RS_SPECULARENABLE = 103, RS_POINTSPRITEENABLE = 118,
            RS_TEXTUREFACTOR = 148,
            TSS_ALPHAKILL = 11, TSS_BUMPENVMAT00 = 22, TSS_BUMPENVLSCALE = 26,
        };
        hle_psh_key(g_draw_state.rs, &psh_key);
        psh_key.alpha_test = g_draw_state.rs[RS_ALPHATESTENABLE] != 0;
        psh_key.alpha_func = g_draw_state.rs[RS_ALPHAFUNC] >= 0x200
            ? (g_draw_state.rs[RS_ALPHAFUNC] - 0x200) & 7 : 7;
        psh_key.flat = g_draw_state.rs[RS_SHADEMODE] == 0x1D00;
        psh_key.fog = g_draw_state.rs[RS_FOGENABLE]
            ? (g_draw_state.rs[RS_FOGTABLEMODE] & 3) + 1 : 0;
        psh_key.fog_abs = (g_draw_state.rs[RS_FOGTABLEMODE] >> 8) & 1;
        psh_key.specular = g_draw_state.rs[RS_SPECULARENABLE] != 0;
        psh_key.point_sprite = draw->prim == 0 && g_draw_state.rs[RS_POINTSPRITEENABLE] != 0;
        psh_key.wbuf = key.wbuf;
        for (unsigned stage = 0; stage < HLE_FF_STAGES; stage++) {
            if (draw->tex[stage] && g_draw_state.tss[stage][TSS_ALPHAKILL]) {
                psh_key.alpha_kill |= 1u << stage;
            }
            push.tex[stage] = stage;
            push.flags |= ((draw->tex_lin >> stage) & 1u) << stage;
        }
        push.tfactor = g_draw_state.rs[RS_TEXTUREFACTOR];
        push.alpha_ref = (float)(g_draw_state.rs[RS_ALPHAREF] & 0xFFu) / 255.0f;
        for (unsigned i = 0; i < 8; i++) {
            push.psc[i] = g_draw_state.rs[HLE_PS_C0 + i];
            push.psc[8 + i] = g_draw_state.rs[HLE_PS_C1 + i];
        }
        push.psc[16] = g_draw_state.rs[HLE_PS_FINAL_C0];
        push.psc[17] = g_draw_state.rs[HLE_PS_FINAL_C1];
        for (unsigned stage = 1; stage < HLE_FF_STAGES; stage++) {
            const unsigned mode = (psh_key.tex_modes >> (5 * stage)) & 0x1Fu;
            if (mode == HLE_PST_BUMPENVMAP || mode == HLE_PST_BUMPENVMAP_LUM) {
                const uint32_t *t = g_draw_state.tss[stage];
                uint32_t *mat = stage == 3 ? push.bump3 : &push.bump[2 * (stage - 1)];
                mat[0] = (t[TSS_BUMPENVMAT00] & 0xFFFFu) |
                         ((t[TSS_BUMPENVMAT00 + 1] & 0xFFFFu) << 16);
                mat[1] = (t[TSS_BUMPENVMAT00 + 2] & 0xFFFFu) |
                         ((t[TSS_BUMPENVMAT00 + 3] & 0xFFFFu) << 16);
                if (stage < 3) {
                    push.bumpl[stage - 1] = (t[TSS_BUMPENVLSCALE] & 0xFFFFu) |
                        ((t[TSS_BUMPENVLSCALE + 1] & 0xFFFFu) << 16);
                }
            }
        }
        /* Normal rendering uses the Xbox pixel-shader combiners. Diagnostic
         * views are opt-in so they cannot replace game output in ordinary runs. */
        const uint8_t debug = psh_debug_mode();
        if (debug) {
            psh_key.debug = debug;
            /* A diagnostic view must expose its value even when the game's
             * alpha test / texture alpha-kill would discard the fragment. */
            psh_key.alpha_test = 0;
            psh_key.alpha_kill = 0;
        }
        static unsigned logged_psh_state;
        if (logged_psh_state < 8) {
            GLES_LOGI("PSH state %u: count=%08x tex_modes=%05x rgb_in0=%08x rgb_out0=%08x alpha_in0=%08x alpha_out0=%08x final=%08x/%08x c0=%08x c1=%08x alpha_test=%u func=%u ref=%u spec=%u",
                      logged_psh_state + 1, g_draw_state.rs[HLE_PS_COUNT],
                      g_draw_state.rs[HLE_PS_TEXMODES], g_draw_state.rs[HLE_PS_RGB_IN],
                      g_draw_state.rs[HLE_PS_RGB_OUT], g_draw_state.rs[HLE_PS_ALPHA_IN],
                      g_draw_state.rs[HLE_PS_ALPHA_OUT], g_draw_state.rs[HLE_PS_FINAL_ABCD],
                      g_draw_state.rs[HLE_PS_FINAL_EFG], g_draw_state.rs[HLE_PS_C0],
                      g_draw_state.rs[HLE_PS_C1], psh_key.alpha_test, psh_key.alpha_func,
                      g_draw_state.rs[61] & 0xFFu, psh_key.specular);
            logged_psh_state++;
        }
        active_psh = &psh_key;
    }

    glBindBuffer(GL_UNIFORM_BUFFER, g_vsh_constants_ubo);
    glBufferData(GL_UNIFORM_BUFFER, HLE_GLES_VSH_CONST_BYTES,
                 g_upload_map + draw->consts_off, GL_STREAM_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, g_vsh_constants_ubo);
    HleGlesPushStd140 push_std140;
    memset(&push_std140, 0, sizeof(push_std140));
    memcpy(push_std140.mvp, push.mvp, sizeof(push.mvp));
    memcpy(push_std140.vp, push.vp, sizeof(push.vp));
    memcpy(push_std140.bump3, push.bump3, sizeof(push.bump3));
    memcpy(push_std140.tex, push.tex, sizeof(push.tex));
    push_std140.tfactor = push.tfactor;
    for (unsigned i = 0; i < ARRAY_SIZE(push.bumpl); i++) {
        push_std140.bumpl[i][0] = push.bumpl[i];
    }
    push_std140.alpha_ref = push.alpha_ref;
    push_std140.flags = push.flags;
    push_std140.zscale = push.zscale;
    push_std140.fog_color = push.fog_color;
    memcpy(push_std140.fog, push.fog, sizeof(push.fog));
    for (unsigned i = 0; i < ARRAY_SIZE(push.psc); i++) {
        push_std140.psc[i][0] = push.psc[i];
    }
    memcpy(push_std140.scr, push.scr, sizeof(push.scr));
    memcpy(push_std140.bump, push.bump, sizeof(push.bump));

    glBindBuffer(GL_UNIFORM_BUFFER, g_vsh_push_ubo);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(push_std140), &push_std140, GL_STREAM_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 1, g_vsh_push_ubo);

    GLint tex_loc[HLE_FF_STAGES], has_tex_loc[HLE_FF_STAGES];
    /* PSH diagnostic views must not be hidden by the game's raster state. */
    const bool solid_debug = false;
    const bool psh_diagnostic_debug = active_psh && active_psh->debug != 0;
    GLuint gl_program = vsh_program_get(draw->vsh, &key, program->tokens, program->nslots,
                                        active_psh, solid_debug, tex_loc, has_tex_loc);
    if (!gl_program) {
        if (active_psh) {
            GLES_LOGE("VSH draw skipped: pixel-shader program creation failed (vsh=%016llx)",
                      (unsigned long long)draw->vsh);
        }
        return true;
    }
    glUseProgram(gl_program);
    for (unsigned stage = 0; stage < HLE_FF_STAGES; stage++) {
        const GLuint texture = draw->tex[stage]
            ? texture_handle(draw->tex[stage], NULL) : 0;
        if (!active_psh) {
            glUniform1i(tex_loc[stage], (GLint)stage);
            glUniform1i(has_tex_loc[stage], texture ? 1 : 0);
        }
        glActiveTexture(GL_TEXTURE0 + stage);
        glBindTexture(GL_TEXTURE_2D, texture);
        if (texture) {
            uint32_t levels = 1;
            (void)texture_handle(draw->tex[stage], &levels);
            glBindSampler(stage, g_vsh_samplers[stage]);
            sampler_apply(g_vsh_samplers[stage], g_draw_state.tss[stage], levels);
        } else {
            glBindSampler(stage, 0);
        }
    }
    if (active_psh) {
        for (unsigned stage = 0; stage < HLE_FF_STAGES; stage++) {
            glActiveTexture(GL_TEXTURE0 + 4 + stage);
            glBindTexture(GL_TEXTURE_CUBE_MAP, 0);
            glBindSampler(4 + stage, 0);
            glActiveTexture(GL_TEXTURE0 + 8 + stage);
            glBindTexture(GL_TEXTURE_3D, 0);
            glBindSampler(8 + stage, 0);
        }
        glActiveTexture(GL_TEXTURE0);
    }

    vsh_apply_raster_state();

    if (solid_debug || psh_diagnostic_debug) {
        if (solid_debug && !g_solid_debug_surface) g_solid_debug_surface = g_bound_rt;
        GLint fbo = 0, viewport[4] = {0}, scissor_box[4] = {0}, depth_func = 0;
        GLboolean color_mask[4] = {GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE};
        const GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);
        const GLboolean depth = glIsEnabled(GL_DEPTH_TEST);
        const GLboolean stencil = glIsEnabled(GL_STENCIL_TEST);
        const GLboolean cull = glIsEnabled(GL_CULL_FACE);
        glGetIntegerv(GL_FRAMEBUFFER_BINDING, &fbo);
        glGetIntegerv(GL_VIEWPORT, viewport);
        glGetIntegerv(GL_SCISSOR_BOX, scissor_box);
        glGetIntegerv(GL_DEPTH_FUNC, &depth_func);
        glGetBooleanv(GL_COLOR_WRITEMASK, color_mask);
        if (g_vsh_draw_count < 8) {
            GLES_LOGI("GLES pre-override state: draw=%llu fbo=%d fbo_status=0x%04x rt=%u ds=%u cw=%08x color=%u%u%u%u viewport=%d,%d %dx%d scissor=%u box=%d,%d %dx%d depth=%u func=0x%x stencil=%u cull=%u",
                      (unsigned long long)g_vsh_draw_count, fbo,
                      glCheckFramebufferStatus(GL_FRAMEBUFFER), g_bound_rt, g_bound_ds,
                      g_draw_state.rs[67], color_mask[0], color_mask[1], color_mask[2], color_mask[3],
                      viewport[0], viewport[1], viewport[2], viewport[3],
                      scissor, scissor_box[0], scissor_box[1], scissor_box[2], scissor_box[3],
                      depth, depth_func, stencil, cull);
        }
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_STENCIL_TEST);
        glDisable(GL_CULL_FACE);
        glDisable(GL_BLEND);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDepthMask(GL_TRUE);
    }

    if (indices) glDrawElements(topology, (GLsizei)draw->count, GL_UNSIGNED_SHORT, NULL);
    else glDrawArrays(topology, 0, (GLsizei)draw->count);

    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        GLES_LOGE("NV2A VSH draw GL error 0x%04x (hash %016llx, count %u)",
                  error, (unsigned long long)draw->vsh, draw->count);
        return false;
    }
    g_draw_count++;
    g_vsh_draw_count++;
    if (g_draw_count <= 8) {
        GLES_LOGI("NV2A VSH draw %llu executed: hash=%016llx count=%u textures=%u/%u/%u/%u",
                  (unsigned long long)g_draw_count, (unsigned long long)draw->vsh,
                  draw->count, draw->tex[0], draw->tex[1], draw->tex[2], draw->tex[3]);
    }
    if (active_psh) {
        static unsigned logged_psh_draws;
        if (logged_psh_draws++ < 48) {
            GLES_LOGI("NV2A GLES pixel-shader draw executed: vsh=%016llx count=%u combiners=%u modes=%05x textures=%u/%u/%u/%u",
                      (unsigned long long)draw->vsh, draw->count,
                      active_psh->count & 0xFFu, active_psh->tex_modes,
                      draw->tex[0], draw->tex[1], draw->tex[2], draw->tex[3]);
        }
    }
    if (draw->tex[1] || draw->tex[2] || draw->tex[3]) {
        static unsigned logged_multitexture;
        if (logged_multitexture++ < 32) {
            GLES_LOGI("NV2A GLES multi-texture VSH draw executed: hash=%016llx count=%u textures=%u/%u/%u/%u",
                      (unsigned long long)draw->vsh, draw->count,
                      draw->tex[0], draw->tex[1], draw->tex[2], draw->tex[3]);
        }
    }
    return true;
}

static bool command_draw_basic(const HleCmdDraw *draw)
{
    if (!draw || !draw->count || draw->count > (1u << 20) ||
        draw->vsh || (g_draw_state_valid && g_draw_state.psh) ||
        draw->guest_vb || draw->tex[1] || draw->tex[2] || draw->tex[3] ||
        !draw->nbind || draw->nbind > HLE_DRAW_MAX_BIND) {
        static unsigned logged;
        if (logged < 16 && draw) {
            logged++;
            GLES_LOGI("draw reject %u: count=%u prim=%u vsh=%016llx psh=%u state=%u "
                      "guest_vb=%08x tex=%u/%u/%u/%u nbind=%u fvf=%08x attr0=%08x "
                      "attr2=%08x attr4=%08x",
                      logged, draw->count, draw->prim, (unsigned long long)draw->vsh,
                      g_draw_state_valid ? g_draw_state.psh : 0, g_draw_state_valid,
                      draw->guest_vb, draw->tex[0], draw->tex[1], draw->tex[2], draw->tex[3],
                      draw->nbind, draw->fvf, draw->attr[0], draw->attr[2], draw->attr[4]);
        }
        return true;
    }

    const bool textured = draw->tex[0] != 0;
    uint32_t texture_levels = 0;
    GLuint texture = textured ? texture_handle(draw->tex[0], &texture_levels) : 0;
    if (textured && (!texture || !g_draw_state_valid ||
        g_draw_state.tss[0][12] != 4 || g_draw_state.tss[0][16] != 4)) {
        static bool logged_texture;
        if (!logged_texture) {
            logged_texture = true;
            GLES_LOGI("draw skipped: stage 0 needs a loaded 2D texture and MODULATE color/alpha ops");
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
    const uint8_t tex_fmt = draw->attr[4] & 0xFF;
    const unsigned pos_count = hle_vat_count(pos_fmt);
    if (hle_vat_type(pos_fmt) != HLE_VAT_F || (pos_count != 3 && pos_count != 4)) {
        static bool logged_position;
        if (!logged_position) {
            logged_position = true;
            GLES_LOGI("draw skipped: basic GLES path requires float4 position at location 0");
        }
        return true;
    }
    const bool use_mvp = (draw->fvf & HLE_FVF_XYZRHW) == 0;
    if (use_mvp && !g_draw_state_valid) {
        static bool logged_mvp;
        if (!logged_mvp) {
            logged_mvp = true;
            GLES_LOGI("draw skipped: untransformed XYZ draw arrived before its HLE MVP state");
        }
        return true;
    }
    if (hle_vat_count(color_fmt) && hle_vat_count(color_fmt) != 4) return true;
    if (textured && (hle_vat_type(tex_fmt) != HLE_VAT_F || hle_vat_count(tex_fmt) < 2)) {
        static bool logged_uv;
        if (!logged_uv) {
            logged_uv = true;
            GLES_LOGI("draw skipped: stage-0 texture requires float UVs at attribute location 4");
        }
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
    const unsigned used_locations[3] = { 0, 2, 4 };
    const unsigned used_count = textured ? 3 : 2;
    for (unsigned i = 0; i < used_count; i++) {
        const unsigned loc = used_locations[i];
        const uint32_t a = draw->attr[loc];
        const uint8_t fmt = a & 0xFF;
        const unsigned count = hle_vat_count(fmt);
        if (!count) {
            if (loc == 4 && textured) return true;
            continue;
        }
        const uint32_t binding = (a >> 8) & 0xFF;
        if (binding >= draw->nbind) return true;
        uint32_t component_bytes = sizeof(float);
        if (loc == 2) component_bytes = color_component_bytes;
        const uint32_t end = (a >> 16) + count * component_bytes;
        if (end > required[binding]) required[binding] = end;
    }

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
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)index_bytes, indices, GL_STREAM_DRAW);
    }

    for (unsigned loc = 0; loc < HLE_DRAW_ATTRS; loc++) {
        glDisableVertexAttribArray(loc);
    }
    for (unsigned i = 0; i < used_count; i++) {
        const unsigned loc = used_locations[i];
        const uint32_t a = draw->attr[loc];
        const uint8_t fmt = a & 0xFF;
        if (!hle_vat_count(fmt)) continue;
        const uint32_t binding = (a >> 8) & 0xFF;
        GLenum type = GL_FLOAT;
        GLboolean normalized = GL_FALSE;
        if (loc == 2) {
            type = color_type;
            normalized = color_normalized;
        }
        glBindBuffer(GL_ARRAY_BUFFER, g_draw_vbo[binding]);
        glEnableVertexAttribArray(loc);
        glVertexAttribPointer(loc, (GLint)hle_vat_count(fmt), type, normalized,
                              (GLsizei)strides[binding], (const void *)(uintptr_t)(a >> 16));
    }
    if (!hle_vat_count(draw->attr[2] & 0xFF)) {
        glVertexAttrib4f(2, 1.0f, 1.0f, 1.0f, 1.0f);
    }
    if (!textured) {
        glVertexAttrib4f(4, 0.0f, 0.0f, 0.0f, 1.0f);
    }

    glUseProgram(g_draw_program);
    glUniform1i(g_draw_sampler_loc, 0);
    glUniform1i(g_draw_use_texture_loc, textured ? 1 : 0);
    glUniformMatrix4fv(g_draw_mvp_loc, 1, GL_FALSE, g_draw_state.mvp);
    glUniform1i(g_draw_use_mvp_loc, use_mvp ? 1 : 0);
    if (textured) {
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, texture);
        glBindSampler(0, g_draw_sampler);
        sampler_apply(g_draw_sampler, g_draw_state.tss[0], texture_levels);
    } else {
        glBindSampler(0, 0);
    }
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    if (draw->ib_off == UINT32_MAX) {
        glDrawArrays(topology, 0, (GLsizei)draw->count);
    } else {
        glDrawElements(topology, (GLsizei)draw->count, GL_UNSIGNED_SHORT, NULL);
    }
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        GLES_LOGE("draw GL error 0x%04x (prim %u, count %u)", error, draw->prim, draw->count);
        return false;
    }
    g_draw_count++;
    if (g_draw_count <= 3) {
        GLES_LOGI("HLE draw %llu executed (topology %u, %u elements, %s, texture %u, %u bindings)",
                  (unsigned long long)g_draw_count, draw->prim, draw->count,
                  draw->ib_off == UINT32_MAX ? "arrays" : "indexed", draw->tex[0], draw->nbind);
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
        case HLE_OP_OBJ_CREATE: {
            const HleCmdObj *obj = payload;
            /* An uploaded texture that becomes a render target now has its
             * storage in the surface image, not the old standalone texture. */
            texture_destroy(obj->s.id);
            ok = hle_gles_surface_define(&obj->s);
            break;
        }
        case HLE_OP_OBJ_DESTROY: {
            const uint32_t id = ((const HleCmdObjDestroy *)payload)->id;
            texture_destroy(id);
            hle_gles_surface_destroy(id);
            if (g_front_surface == id) g_front_surface = 0;
            break;
        }
        case HLE_OP_SET_RT: {
            const HleCmdSetRt *c = payload;
            ok = hle_gles_surface_bind(c->rt, c->ds);
            if (ok) {
                g_bound_rt = c->rt;
                g_bound_ds = c->ds;
            }
            break;
        }
        case HLE_OP_VIEWPORT: {
            const HleCmdViewport *c = payload;
            uint32_t target_w = 0, target_h = 0;
            hle_gles_surface_size(g_bound_rt, &target_w, &target_h);
            if (target_w && target_h) {
                /* HLE shaders already map D3D screen coordinates into the
                 * entire render target. Keep the GLES viewport full-size and
                 * apply the D3D viewport/scissor as a GL scissor rectangle,
                 * matching the Vulkan backend's full-target viewport. */
                glViewport(0, 0, (GLsizei)target_w, (GLsizei)target_h);
                int32_t x1 = 0, y1 = 0;
                int32_t x2 = (int32_t)target_w, y2 = (int32_t)target_h;
                if (c->clip) {
                    x1 = c->cx1; y1 = c->cy1; x2 = c->cx2; y2 = c->cy2;
                } else if (c->w && c->h) {
                    x1 = (int32_t)c->x; y1 = (int32_t)c->y;
                    x2 = (int32_t)(c->x + c->w); y2 = (int32_t)(c->y + c->h);
                }
                if (x1 < 0) x1 = 0;
                if (y1 < 0) y1 = 0;
                if (x2 > (int32_t)target_w) x2 = (int32_t)target_w;
                if (y2 > (int32_t)target_h) y2 = (int32_t)target_h;
                if (x2 > x1 && y2 > y1) {
                    glEnable(GL_SCISSOR_TEST);
                    glScissor(x1, (GLint)target_h - y2, x2 - x1, y2 - y1);
                } else {
                    glEnable(GL_SCISSOR_TEST);
                    glScissor(0, 0, 0, 0);
                }
                glDepthRangef(c->minz, c->maxz);
            }
            break;
        }
        case HLE_OP_CLEAR:
            ok = hle_gles_surface_clear((const HleCmdClear *)payload);
            break;
        case HLE_OP_TEX:
            ok = texture_define((const HleCmdTex *)payload);
            break;
        case HLE_OP_STATE:
            g_draw_state = *(const HleCmdState *)payload;
            g_draw_state_valid = true;
            if (g_draw_state.psh) {
                static unsigned logged_psh;
                if (logged_psh < 8) {
                    logged_psh++;
                    GLES_LOGI("pixel shader state %u active: psh=%u", logged_psh, g_draw_state.psh);
                }
            }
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
        case HLE_OP_DRAW: {
            const HleCmdDraw *draw = payload;
            ok = draw->vsh ? command_draw_vsh(draw) : command_draw_basic(draw);
            break;
        }
        case HLE_OP_KICK: {
            const HleCmdFence *c = payload;
            glFlush();
            if (g_backend_active && c->value) hle_tl_gles_complete(c->value);
            break;
        }
        case HLE_OP_SWAP: {
            const HleCmdSwap *c = payload;
            glFinish();
            g_last_swap = c->swap_id;
            g_front_surface = c->surf;
            g_swap_count++;
            if (g_swap_count <= 12) {
                uint32_t w = 0, hgt = 0;
                hle_gles_surface_size(c->surf, &w, &hgt);
                GLES_LOGI("swap %u: surface=%u texture=%u size=%ux%u",
                          c->swap_id, c->surf, hle_gles_surface_texture(c->surf), w, hgt);
            }
            if (g_backend_active && c->value) hle_tl_gles_complete(c->value);
            break;
        }
        /* Not implemented in the first command slice. Leave the commands
         * consumed and report the first occurrence, so the ring cannot jam. */
        case HLE_OP_VSH: {
            const HleCmdVsh *vsh = payload;
            const uint32_t payload_bytes = len >= sizeof(*vsh) ? len - (uint32_t)sizeof(*vsh) : 0;
            ok = vsh_store(vsh, payload_bytes);
            break;
        }
        case HLE_OP_READBACK: {
            const HleCmdReadback *rb = payload;
            /* Readback pixels are not implemented yet, but complete its
             * software fence so the Xbox CPU cannot wait forever. */
            if (g_backend_active && rb->value) hle_tl_gles_complete(rb->value);
            break;
        }
        case HLE_OP_VIS_BEGIN:
            /* Report-only GET_REPORT tests need a completion even though this
             * first GLES slice does not yet expose indexed occlusion results. */
            g_vis_active = true;
            break;
        case HLE_OP_VIS_END: {
            const HleCmdVis *vis = payload;
            /* The Vulkan backend publishes reports only after the submission
             * containing the visibility test has completed. GLES queues draws
             * asynchronously too, so drain them before publishing the guest
             * report or the guest ISR can observe completion ahead of rendering. */
            if (g_vis_active && vis->report) {
                glFinish();
                uint8_t *report = hle_pa_ptr(vis->report, 16);
                if (report) {
                    const uint32_t count = 640u * 480u;
                    hle_stl_le(report, (uint32_t)HLE_VIS_TIMESTAMP);
                    hle_stl_le(report + 4, (uint32_t)(HLE_VIS_TIMESTAMP >> 32));
                    hle_stl_le(report + 8, count);
                    hle_smp_wmb();
                    hle_atomic_set((uint32_t *)(report + 12), 0);
                    hle_barrier_report_written(vis->report);
                }
            }
            if (vis->index != HLE_VIS_NO_INDEX && !vis->report) {
                static bool warned_indexed_visibility;
                if (!warned_indexed_visibility) {
                    warned_indexed_visibility = true;
                    GLES_LOGI("indexed visibility results are not implemented; report-only tests use visible fallback");
                }
            }
            g_vis_active = false;
            break;
        }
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
