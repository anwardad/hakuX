#include "native/app/gles_smoke.h"
#include "native/app/app.h"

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

    /* Four distinct texels make orientation and sampling visible. */
    static const GLubyte pixels[] = {
        255,  48,  48, 255,   48, 255,  96, 255,
         48, 112, 255, 255,  255, 224,  48, 255,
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

    glGenTextures(1, &g_texture);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, g_texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);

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
    nc_log("hakuX-app", "GLES smoke: GLSL ES 3.20 shader, texture and vertex input ready");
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
