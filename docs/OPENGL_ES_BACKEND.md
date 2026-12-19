# OpenGL ES 3.2 backend — isolated development plan

## Branch and safety

This work lives on `gles-experimental`, branched from the working `mali-g71-compat` branch. Do not merge it into `mali-g71-compat` or `master` until it builds and passes device testing. Vulkan remains the default and the known-good path.

## Current baseline

The Vulkan path now starts games on the Galaxy J7 Duo / Mali-G71. The supplied screenshots show Arx Fatalis in-game at about 22 FPS in one scene and about 61 FPS at the title menu. This is the baseline to preserve, not a result of the GLES work.

The existing HLE GPU is not a thin Vulkan wrapper:

- The NV2A front end emits backend-neutral-ish commands in `hw/xbox/hle/front/cmd.h`, but some comments and values are Vulkan-oriented.
- The renderer implementation is deeply Vulkan-specific in `hw/xbox/hle/vk/back.c`, `draw.c`, `vkdev.c`, `swapchain.c`, and related files.
- The current presentation path in `native/app/present.c` calls the Vulkan presenter directly.
- Vertex and pixel shader generators in `hw/xbox/hle/shader/vsh.c` and `psh.c` generate Vulkan GLSL 4.50, including descriptor sets, separate texture/sampler arrays, push constants, non-uniform indexing, and input attachments. The current GLSL compiler compiles that source to SPIR-V; it does not make it directly usable by OpenGL ES.

Therefore GLES support requires a real second renderer backend, not just changing the requested API or swapping the surface API.

## Design constraints

1. Keep the NV2A command producer and Xbox emulation independent of the graphics API.
2. Put backend selection behind one small interface. Vulkan remains the default; GLES is opt-in until proven stable.
3. Keep Vulkan-only types, headers, and synchronization out of the common command/front-end interface.
4. GLES shaders must be generated as GLSL ES 3.20 (or a deliberately lower supported profile), with explicit resource binding. Do not feed Vulkan GLSL 4.50 or SPIR-V directly to GLES.
5. Start with conservative GLES resource handling and explicit copies where Mali extensions for zero-copy AHardwareBuffer import are unavailable. Optimize only after correctness.
6. Preserve the existing Vulkan implementation and its build/test path unchanged wherever possible.

## Implementation stages

### Stage 1 — backend boundary

- Introduce a backend-neutral GPU/presenter contract for initialization, surface attach/detach, command submission, frame presentation, resize, and shutdown.
- Move API-specific selection and lifecycle out of the app's direct Vulkan calls.
- Keep the current Vulkan implementation behind the new contract without changing its rendering behavior.
- Make the default backend remain Vulkan.

### Stage 2 — GLES context and present path

- Create an EGL display/context with an OpenGL ES 3.2 context on Android.
- Bind/unbind the Android native window safely across activity surface recreation.
- Add a simple GLES clear/present smoke test before implementing Xbox draws.
- Check actual runtime extension and limit support; do not assume every GLES 3.2 optional extension exists on Mali-G71.

### Stage 3 — shader and resource model

- Add a separate GLSL ES shader-generation path.
- Replace Vulkan descriptor sets and push constants with GLES-compatible uniform blocks, texture units, and ordinary uniforms.
- Replace separate texture/sampler objects and non-uniform descriptor indexing with GLES-compatible sampler binding and bounded texture-unit selection.
- Replace Vulkan input attachments/subpasses with explicit texture-backed framebuffer passes.
- Compile and link shaders through `glCompileShader` / `glLinkProgram`, and log generated source on failure.

### Stage 4 — rendering implementation

- Implement guest surfaces, render targets, depth/stencil, textures, samplers, vertex/index buffers, and framebuffer objects.
- Implement the fixed-function and programmable shader paths used by the NV2A frontend.
- Reproduce blend, depth/stencil, raster, viewport/scissor, texture addressing/filtering, and render-target conversion behavior.
- Implement readback/snapshot and display gamma paths required by the existing HLE.

### Stage 5 — device validation

- Test on the Mali-G71 device with GLES 3.2 selected explicitly.
- Compare screenshots and game behavior against the Vulkan path.
- Track FPS, frame time, hangs, GL errors, shader compile failures, and memory use.
- Keep GLES experimental until a game reaches stable gameplay; never silently fall back in a way that makes the selected backend ambiguous.

## First implementation milestone

The first code milestone is only the backend boundary plus a no-game GLES context/present smoke test. Do not attempt a full renderer in one patch. This isolates EGL lifecycle and API selection before the much larger NV2A rendering port.
