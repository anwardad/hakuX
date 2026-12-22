#include "native/app/gles_smoke.h"
#include "native/app/app.h"
#include "hw/xbox/hle/gles/commands.h"
#include "hw/xbox/hle/gles/surface.h"
#include "hw/xbox/hle/front/fe.h"
#include "hw/xbox/hle/front/cmd.h"
#include "hw/xbox/hle/gpu/memory.h"
#include "hw/xbox/hle/tex/xdk.h"
#include "hw/xbox/hle/shader/ff.h"
#include "hw/xbox/hle/shader/vattr.h"

#include <GLES3/gl3.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

static GLuint g_program;
static GLuint g_vao;
static GLuint g_vbo;
static GLuint g_texture;
static GLint g_sampler = -1;
static bool g_ready;

static GLuint compile_shader(GLenum type, const char *source)
{
    GLuint shader = glCreateShader(type);
    if (!shader) {
        return 0;
    }
    glShaderSource(shader, 1, &source, NULL);
    glCompileShader(shader);

    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (ok != GL_TRUE) {
        GLint length = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
        char log[2048] = "";
        if (length > 1) {
            GLsizei written = 0;
            glGetShaderInfoLog(shader, (GLsizei)sizeof(log), &written, log);
        }
        nc_log("hakuX-app", "GLES smoke: shader compile failed: %s", log);
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

bool nc_gles_smoke_init(void)
{
    static const char vertex_source[] =
        "#version 320 es\n"
        "precision highp float;\n"
        "layout(location=0) in vec2 a_position;\n"
        "layout(location=1) in vec2 a_uv;\n"
        "out vec2 v_uv;\n"
        "void main() { v_uv = a_uv; gl_Position = vec4(a_position, 0.0, 1.0); }\n";

    static const char fragment_source[] =
        "#version 320 es\n"
        "precision highp float;\n"
        "in vec2 v_uv;\n"
        "layout(location=0) out vec4 o_color;\n"
        "uniform sampler2D u_texture;\n"
        "void main() { o_color = texture(u_texture, v_uv); }\n";

    /* Interleaved position and UV, triangle strip. */
    static const GLfloat vertices[] = {
        -1.0f, -1.0f, 0.0f, 0.0f,
         1.0f, -1.0f, 1.0f, 0.0f,
        -1.0f,  1.0f, 0.0f, 1.0f,
         1.0f,  1.0f, 1.0f, 1.0f,
    };

    GLuint vs = compile_shader(GL_VERTEX_SHADER, vertex_source);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fragment_source);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return false;
    }

    g_program = glCreateProgram();
    glAttachShader(g_program, vs);
    glAttachShader(g_program, fs);
    glLinkProgram(g_program);
    glDeleteShader(vs);
    glDeleteShader(fs);

    GLint linked = GL_FALSE;
    glGetProgramiv(g_program, GL_LINK_STATUS, &linked);
    if (linked != GL_TRUE) {
        GLint length = 0;
        glGetProgramiv(g_program, GL_INFO_LOG_LENGTH, &length);
        char log[2048] = "";
        if (length > 1) {
            GLsizei written = 0;
            glGetProgramInfoLog(g_program, (GLsizei)sizeof(log), &written, log);
        }
        nc_log("hakuX-app", "GLES smoke: program link failed: %s", log);
        glDeleteProgram(g_program);
        g_program = 0;
        return false;
    }

    g_sampler = glGetUniformLocation(g_program, "u_texture");
    if (g_sampler < 0) {
        nc_log("hakuX-app", "GLES smoke: sampler uniform not found");
        return false;
    }

    glGenVertexArrays(1, &g_vao);
    glBindVertexArray(g_vao);
    glGenBuffers(1, &g_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, g_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (const void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat),
                          (const void *)(2 * sizeof(GLfloat)));

    /*
     * Submit a small real HLE command stream: device creation, target binding
     * and four scissored clears. The GLES command consumer reads the same
     * front-end ring that the Xbox HLE producer writes.
     */
    if (!hle_gles_commands_init()) {
        nc_log("hakuX-app", "GLES smoke: command consumer initialization failed");
        return false;
    }
    const HleSurfDesc target = {
        .id = 1, .xfmt = HLE_XFMT_A8R8G8B8, .w = 128, .h = 128, .levels = 1, .faces = 1
    };
    HleCmdDevice *device = hle_fe_begin(HLE_OP_DEVICE_CREATE, sizeof(*device));
    device->disp_w = 128;
    device->disp_h = 128;
    device->nsurf = 1;
    device->surf[0] = target;

    HleCmdSetRt *set_rt = hle_fe_begin(HLE_OP_SET_RT, sizeof(*set_rt));
    set_rt->rt = 1;

    const HleRect rects[4] = {
        { 0, 0, 64, 64 }, { 64, 0, 128, 64 },
        { 0, 64, 64, 128 }, { 64, 64, 128, 128 }
    };
    const uint32_t colors[4] = {
        0xFF3070FFu, 0xFFFFE030u, 0xFFFF3030u, 0xFF30FF60u
    };
    for (unsigned i = 0; i < 4; i++) {
        HleCmdClear *clear = hle_fe_begin(HLE_OP_CLEAR, sizeof(*clear));
        clear->flags = HLE_CLEAR_TARGET;
        clear->color = colors[i];
        clear->z = 1.0f;
        clear->nrects = 1;
        clear->rect[0] = rects[i];
    }
    /* Three float4 position + float4 diffuse vertices for one HLE_OP_DRAW. */
    typedef struct SmokeVertex {
        float position[4];
        float diffuse[4];
        float texcoord[2];
    } SmokeVertex;
    static const SmokeVertex triangle[3] = {
        { { -0.85f, -0.75f, 0.0f, 1.0f }, { 1.0f, 0.15f, 0.10f, 1.0f }, { 0.0f, 0.0f } },
        { {  0.85f, -0.75f, 0.0f, 1.0f }, { 0.10f, 1.0f, 0.20f, 1.0f }, { 1.0f, 0.0f } },
        { {  0.00f,  0.85f, 0.0f, 1.0f }, { 0.15f, 0.35f, 1.0f, 1.0f }, { 0.5f, 1.0f } },
    };
    const uint32_t vertex_off = hle_arena_alloc(g_hle_gpu_mem.upload_alloc,
                                                 sizeof(triangle), 16, 0);
    if (vertex_off == HLE_ARENA_FULL) {
        nc_log("hakuX-app", "GLES smoke: upload arena allocation failed");
        return false;
    }
    memcpy(g_hle_gpu_mem.upload_map + vertex_off, triangle, sizeof(triangle));
    HleCmdDraw *draw = hle_fe_begin(HLE_OP_DRAW, sizeof(*draw));
    draw->prim = 3; /* triangle list */
    draw->count = 3;
    draw->ib_off = UINT32_MAX;
    draw->fvf = HLE_FVF_XYZRHW | HLE_FVF_DIFFUSE;
    draw->nbind = 1;
    draw->bind_off[0] = vertex_off;
    draw->bind_stride[0] = sizeof(SmokeVertex);
    draw->attr[0] = (4u << 4 | HLE_VAT_F);
    draw->attr[2] = (4u << 4 | HLE_VAT_F) | (16u << 16);

    static const uint16_t triangle_indices[3] = { 0, 1, 2 };
    const uint32_t index_off = hle_arena_alloc(g_hle_gpu_mem.upload_alloc,
                                                sizeof(triangle_indices), 2, 0);
    if (index_off == HLE_ARENA_FULL) {
        nc_log("hakuX-app", "GLES smoke: index upload allocation failed");
        return false;
    }
    memcpy(g_hle_gpu_mem.upload_map + index_off, triangle_indices, sizeof(triangle_indices));
    HleCmdDraw *indexed = hle_fe_begin(HLE_OP_DRAW, sizeof(*indexed));
    indexed->prim = 3;
    indexed->count = 3;
    indexed->ib_off = index_off;
    indexed->fvf = HLE_FVF_XYZRHW | HLE_FVF_DIFFUSE;
    indexed->nbind = 1;
    indexed->bind_off[0] = vertex_off;
    indexed->bind_stride[0] = sizeof(SmokeVertex);
    indexed->attr[0] = (4u << 4 | HLE_VAT_F);
    indexed->attr[2] = (4u << 4 | HLE_VAT_F) | (16u << 16);
    hle_fe_commit();

    static const uint8_t texture_rgba[16] = {
        255, 32, 32, 255, 32, 255, 64, 255,
        32, 96, 255, 255, 255, 224, 32, 255,
    };
    const uint32_t texture_off = hle_arena_alloc(g_hle_gpu_mem.upload_alloc,
                                                  sizeof(texture_rgba), 16, 0);
    if (texture_off == HLE_ARENA_FULL) {
        nc_log("hakuX-app", "GLES smoke: texture upload allocation failed");
        return false;
    }
    memcpy(g_hle_gpu_mem.upload_map + texture_off, texture_rgba, sizeof(texture_rgba));
    HleCmdTex *tex = hle_fe_begin(HLE_OP_TEX, sizeof(*tex));
    tex->id = 2;
    tex->xfmt = HLE_XFMT_A8B8G8R8;
    tex->w = 2;
    tex->h = 2;
    tex->d = 1;
    tex->levels = 1;
    tex->faces = 1;
    tex->arena_off = texture_off;
    tex->arena_len = sizeof(texture_rgba);

    HleCmdState *state = hle_fe_begin(HLE_OP_STATE, sizeof(*state));
    state->tss[0][12] = 4; /* D3DTOP_MODULATE */
    state->tss[0][16] = 4; /* alpha MODULATE */

    HleCmdDraw *textured = hle_fe_begin(HLE_OP_DRAW, sizeof(*textured));
    textured->prim = 3;
    textured->count = 3;
    textured->ib_off = UINT32_MAX;
    textured->fvf = HLE_FVF_XYZRHW | HLE_FVF_DIFFUSE | (1u << HLE_FVF_TEXCOUNT_SHIFT);
    textured->tex[0] = 2;
    textured->nbind = 1;
    textured->bind_off[0] = vertex_off;
    textured->bind_stride[0] = sizeof(SmokeVertex);
    textured->attr[0] = (4u << 4 | HLE_VAT_F);
    textured->attr[2] = (4u << 4 | HLE_VAT_F) | (16u << 16);
    textured->attr[4] = (2u << 4 | HLE_VAT_F) | (32u << 16);
    hle_fe_commit();

    uint32_t processed = 0;
    if (!hle_gles_commands_pump(&processed) || processed != 11) {
        nc_log("hakuX-app", "GLES smoke: expected 11 HLE commands, processed %u", processed);
        return false;
    }
    g_texture = hle_gles_surface_texture(1);
    if (!g_texture) {
        nc_log("hakuX-app", "GLES smoke: render-target texture was not created");
        return false;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, g_texture);

    glUseProgram(g_program);
    glUniform1i(g_sampler, 0);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);

    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        nc_log("hakuX-app", "GLES smoke: initialization GL error 0x%04x", error);
        return false;
    }

    g_ready = true;
    nc_log("hakuX-app", "GLES smoke: GLES 3.2, HLE ring, Xbox RGBA8 FBO, clears, array/indexed draws, RGBA texture upload and stage-0 sampling ready");
    return true;
}


/* Presenter for real Xbox HLE frames. The command consumer owns the
 * render-target textures; this only samples the surface selected by
 * HLE_OP_SWAP into SDL's EGL window framebuffer. */
static GLuint g_game_program;
static GLuint g_game_vao;
static GLuint g_game_vbo;
static GLint g_game_sampler = -1;
static bool g_game_ready;

bool nc_gles_game_init(void)
{
    static const char vertex_source[] =
        "#version 320 es\n"
        "precision highp float;\n"
        "layout(location=0) in vec2 a_position;\n"
        "layout(location=1) in vec2 a_uv;\n"
        "out vec2 v_uv;\n"
        "void main() { gl_Position = vec4(a_position, 0.0, 1.0); v_uv = a_uv; }\n";
    static const char fragment_source[] =
        "#version 320 es\n"
        "precision highp float;\n"
        "in vec2 v_uv;\n"
        "uniform sampler2D u_texture;\n"
        "layout(location=0) out vec4 o_color;\n"
        "void main() { o_color = texture(u_texture, v_uv); }\n";
    static const GLfloat vertices[] = {
        -1.0f, -1.0f, 0.0f, 0.0f,  1.0f, -1.0f, 1.0f, 0.0f,
        -1.0f,  1.0f, 0.0f, 1.0f,  1.0f,  1.0f, 1.0f, 1.0f,
    };

    if (!hle_gles_backend_init()) {
        nc_log("hakuX-app", "GLES game: Xbox HLE backend initialization failed");
        return false;
    }
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vertex_source);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fragment_source);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return false;
    }
    g_game_program = glCreateProgram();
    glAttachShader(g_game_program, vs);
    glAttachShader(g_game_program, fs);
    glLinkProgram(g_game_program);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint linked = GL_FALSE;
    glGetProgramiv(g_game_program, GL_LINK_STATUS, &linked);
    if (linked != GL_TRUE) {
        char log[1024] = "";
        glGetProgramInfoLog(g_game_program, sizeof(log), NULL, log);
        nc_log("hakuX-app", "GLES game: presenter link failed: %s", log);
        glDeleteProgram(g_game_program);
        g_game_program = 0;
        return false;
    }
    g_game_sampler = glGetUniformLocation(g_game_program, "u_texture");
    glGenVertexArrays(1, &g_game_vao);
    glBindVertexArray(g_game_vao);
    glGenBuffers(1, &g_game_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, g_game_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (const void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat),
                          (const void *)(2 * sizeof(GLfloat)));
    if (g_game_sampler < 0 || !g_game_vao || !g_game_vbo || glGetError() != GL_NO_ERROR) {
        nc_log("hakuX-app", "GLES game: presenter resource initialization failed");
        return false;
    }
    g_game_ready = true;
    nc_log("hakuX-app", "GLES game: Xbox HLE command consumer and EGL presenter ready");
    return true;
}

static bool g_game_surface_probe_done;
static GLuint g_game_probe_fbo;

static void probe_game_surface(uint32_t surface, GLuint texture)
{
    uint32_t sw = 0, sh = 0;
    hle_gles_surface_size(surface, &sw, &sh);
    if (!texture || !sw || !sh || (uint64_t)sw * sh > (64u << 20) / 4u) {
        nc_log("hakuX-app", "GLES source probe: invalid surface=%u texture=%u size=%ux%u",
               surface, texture, sw, sh);
        return;
    }

    if (!g_game_probe_fbo) glGenFramebuffers(1, &g_game_probe_fbo);
    if (!g_game_probe_fbo) {
        nc_log("hakuX-app", "GLES source probe: framebuffer allocation failed");
        return;
    }

    GLint old_fbo = 0, old_pack = 4;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &old_fbo);
    glGetIntegerv(GL_PACK_ALIGNMENT, &old_pack);
    glBindFramebuffer(GL_FRAMEBUFFER, g_game_probe_fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, texture, 0);
    const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        nc_log("hakuX-app", "GLES source probe: surface=%u FBO incomplete 0x%04x",
               surface, status);
        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)old_fbo);
        return;
    }

    const size_t pixels = (size_t)sw * sh;
    uint8_t *rgba = malloc(pixels * 4u);
    if (!rgba) {
        nc_log("hakuX-app", "GLES source probe: readback allocation failed");
        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)old_fbo);
        return;
    }
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, (GLsizei)sw, (GLsizei)sh, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    const GLenum error = glGetError();

    if (error == GL_NO_ERROR) {
        uint32_t nonblack = 0, max_rgb = 0;
        for (size_t p = 0; p < pixels; p++) {
            const uint8_t r = rgba[p * 4], g = rgba[p * 4 + 1], b = rgba[p * 4 + 2];
            if (r > 2 || g > 2 || b > 2) nonblack++;
            if (r > max_rgb) max_rgb = r;
            if (g > max_rgb) max_rgb = g;
            if (b > max_rgb) max_rgb = b;
        }
        const size_t center = ((size_t)(sh / 2) * sw + sw / 2) * 4;
        nc_log("hakuX-app",
               "GLES source probe: surface=%u texture=%u size=%ux%u nonblack=%u/%u max_rgb=%u center=%u,%u,%u,%u",
               surface, texture, sw, sh, nonblack, (uint32_t)pixels, max_rgb,
               rgba[center], rgba[center + 1], rgba[center + 2], rgba[center + 3]);

        /* Verify this exact surface texture can be written and read back,
         * independently of the Xbox vertex shader and command geometry. */
        GLboolean old_scissor = GL_FALSE, old_color_mask[4] = {
            GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE
        };
        GLint old_scissor_box[4] = {0};
        glGetBooleanv(GL_SCISSOR_TEST, &old_scissor);
        glGetBooleanv(GL_COLOR_WRITEMASK, old_color_mask);
        glGetIntegerv(GL_SCISSOR_BOX, old_scissor_box);
        glDisable(GL_SCISSOR_TEST);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        const GLfloat probe_color[4] = {1.0f, 0.0f, 1.0f, 1.0f};
        glClearBufferfv(GL_COLOR, 0, probe_color);
        uint8_t probe_pixel[4] = {0};
        glReadPixels((GLint)(sw / 2), (GLint)(sh / 2), 1, 1,
                     GL_RGBA, GL_UNSIGNED_BYTE, probe_pixel);
        const GLenum write_error = glGetError();
        glColorMask(old_color_mask[0], old_color_mask[1],
                    old_color_mask[2], old_color_mask[3]);
        glScissor(old_scissor_box[0], old_scissor_box[1],
                  old_scissor_box[2], old_scissor_box[3]);
        if (old_scissor) glEnable(GL_SCISSOR_TEST);
        else glDisable(GL_SCISSOR_TEST);
        if (write_error == GL_NO_ERROR) {
            nc_log("hakuX-app",
                   "GLES source probe write-test: surface=%u center=%u,%u,%u,%u expected=255,0,255,255",
                   surface, probe_pixel[0], probe_pixel[1], probe_pixel[2], probe_pixel[3]);
        } else {
            nc_log("hakuX-app",
                   "GLES source probe write-test: surface=%u GL error 0x%04x",
                   surface, write_error);
        }
    } else {
        nc_log("hakuX-app", "GLES source probe: surface=%u readback GL error 0x%04x",
               surface, error);
    }
    glPixelStorei(GL_PACK_ALIGNMENT, old_pack);
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)old_fbo);
    free(rgba);
}

bool nc_gles_game_draw(int width, int height)
{
    if (!g_game_ready || width <= 0 || height <= 0) return false;

    uint32_t processed = 0;
    if (!hle_gles_commands_pump(&processed)) {
        static bool logged;
        if (!logged) {
            logged = true;
            nc_log("hakuX-app", "GLES game: HLE command pump reported an unsupported resource or GL error");
        }
    }

    /*
     * The HLE consumer and presenter share one GLES context. Keep the state
     * that the next command batch expects: SET_RT and VIEWPORT are emitted
     * only when those Xbox states change, so leaving framebuffer 0 (or the
     * window-sized viewport) bound here makes later draws land on the window
     * instead of the persistent Xbox render target.
     */
    GLint old_fbo = 0, old_viewport[4] = {0}, old_scissor_box[4] = {0};
    GLint old_program = 0, old_vao = 0, old_active_texture = GL_TEXTURE0;
    GLint old_texture0 = 0, old_sampler0 = 0;
    GLboolean old_scissor = glIsEnabled(GL_SCISSOR_TEST);
    GLboolean old_depth_test = glIsEnabled(GL_DEPTH_TEST);
    GLboolean old_stencil_test = glIsEnabled(GL_STENCIL_TEST);
    GLboolean old_blend = glIsEnabled(GL_BLEND);
    GLboolean old_cull = glIsEnabled(GL_CULL_FACE);
    GLboolean old_color_mask[4] = {GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE};
    GLboolean old_depth_mask = GL_TRUE;
    GLfloat old_clear_color[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &old_fbo);
    glGetIntegerv(GL_VIEWPORT, old_viewport);
    glGetIntegerv(GL_SCISSOR_BOX, old_scissor_box);
    glGetIntegerv(GL_CURRENT_PROGRAM, &old_program);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &old_vao);
    glGetIntegerv(GL_ACTIVE_TEXTURE, &old_active_texture);
    glGetBooleanv(GL_COLOR_WRITEMASK, old_color_mask);
    glGetBooleanv(GL_DEPTH_WRITEMASK, &old_depth_mask);
    glGetFloatv(GL_COLOR_CLEAR_VALUE, old_clear_color);

    glActiveTexture(GL_TEXTURE0);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &old_texture0);
    glGetIntegerv(GL_SAMPLER_BINDING, &old_sampler0);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, width, height);

    /* The presenter must not inherit guest clip/write/test state. */
    glDisable(GL_SCISSOR_TEST);
    glScissor(0, 0, width, height);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glActiveTexture(GL_TEXTURE0);
    glBindSampler(0, 0);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    const uint32_t surface = hle_gles_backend_front_surface();
    const GLuint texture = hle_gles_surface_texture(surface);
    const uint64_t successful_draws = hle_gles_backend_draw_count();
    const uint32_t target_surface = hle_gles_backend_bound_render_target();
    const uint32_t diagnostic_surface = hle_gles_backend_solid_debug_surface();
    if (!g_game_surface_probe_done && successful_draws >= 64) {
        g_game_surface_probe_done = true;
        nc_log("hakuX-app",
               "GLES source probe trigger: successful_vsh_draws=%llu swaps=%llu front=%u target=%u diagnostic=%u",
               (unsigned long long)successful_draws,
               (unsigned long long)hle_gles_backend_swap_count(), surface, target_surface, diagnostic_surface);
        probe_game_surface(surface, texture);
        if (target_surface && target_surface != surface) {
            probe_game_surface(target_surface, hle_gles_surface_texture(target_surface));
        }
        if (diagnostic_surface && diagnostic_surface != surface &&
            diagnostic_surface != target_surface) {
            probe_game_surface(diagnostic_surface, hle_gles_surface_texture(diagnostic_surface));
        }
    }
    if (texture) {
        glUseProgram(g_game_program);
        glBindTexture(GL_TEXTURE_2D, texture);
        glUniform1i(g_game_sampler, 0);
        glBindVertexArray(g_game_vao);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }
    static unsigned logged_present;
    if (logged_present++ < 8) {
        nc_log("hakuX-app", "GLES game: presenting surface %u texture %u (%dx%d)",
               surface, texture, width, height);
    }

    const GLenum present_error = glGetError();

    /* Restore the Xbox command consumer's state before the next batch. */
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)old_fbo);
    glViewport(old_viewport[0], old_viewport[1], old_viewport[2], old_viewport[3]);
    glScissor(old_scissor_box[0], old_scissor_box[1], old_scissor_box[2], old_scissor_box[3]);
    if (old_scissor) glEnable(GL_SCISSOR_TEST); else glDisable(GL_SCISSOR_TEST);
    if (old_depth_test) glEnable(GL_DEPTH_TEST); else glDisable(GL_DEPTH_TEST);
    if (old_stencil_test) glEnable(GL_STENCIL_TEST); else glDisable(GL_STENCIL_TEST);
    if (old_blend) glEnable(GL_BLEND); else glDisable(GL_BLEND);
    if (old_cull) glEnable(GL_CULL_FACE); else glDisable(GL_CULL_FACE);
    glColorMask(old_color_mask[0], old_color_mask[1], old_color_mask[2], old_color_mask[3]);
    glDepthMask(old_depth_mask);
    glClearColor(old_clear_color[0], old_clear_color[1], old_clear_color[2], old_clear_color[3]);
    glUseProgram((GLuint)old_program);
    glBindVertexArray((GLuint)old_vao);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, (GLuint)old_texture0);
    glBindSampler(0, (GLuint)old_sampler0);
    glActiveTexture((GLenum)old_active_texture);

    const GLenum restore_error = glGetError();
    if (present_error != GL_NO_ERROR || restore_error != GL_NO_ERROR) {
        nc_log("hakuX-app",
               "GLES game: present/restore GL error 0x%04x/0x%04x (surface %u, restored FBO %d)",
               present_error, restore_error, surface, old_fbo);
        return false;
    }
    static bool logged_restore;
    if (!logged_restore) {
        logged_restore = true;
        nc_log("hakuX-app",
               "GLES presenter restored Xbox state: framebuffer=%d viewport=%d,%d %dx%d",
               old_fbo, old_viewport[0], old_viewport[1], old_viewport[2], old_viewport[3]);
    }
    return true;
}

bool nc_gles_smoke_draw(int width, int height)
{
    if (!g_ready || width <= 0 || height <= 0) {
        return false;
    }
    glViewport(0, 0, width, height);
    glClearColor(0.055f, 0.12f, 0.20f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(g_program);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, g_texture);
    glBindVertexArray(g_vao);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        nc_log("hakuX-app", "GLES smoke: draw GL error 0x%04x", error);
        return false;
    }
    return true;
}
