# P0 - Correctness and stability

- Prevent SSGI temporal history overflow after large exposure changes in `ssgi-temporal.besl`. RGB 2 rescaled by a 16-stop increase produces 117964.8 after blending, exceeding RGBA16F's finite range; infinity persists into later frames. Bound or reject non-finite rescaled history and add an exposure-jump regression.

- Fix the Cube test hang and gate renderer/window integration tests so normal test and `cargo llvm-cov` runs complete.
- Fail a GPU bake whose load never finishes instead of waiting. `load_scene` in `crates/byte-engine/src/rendering/lighting/lightmaps/gpu.rs` and each bake's `prepare` poll with no limit, so a read that never leaves `Pending` hangs the lightmap, impostor, and proxy surface bakes without a word. A process that runs out of Metal I/O threads does exactly that: Metal gives a process 64, each `MTLIOCommandQueue` takes four, and releasing a queue gives none back. The bakes now share the one queue of the bake worker (`crates/byte-engine/src/rendering/baking.rs`), but anything else that makes a `ResourceIoQueue` per use brings it back.
- Give each in-process channel connection its own server salt. `crates/byte-engine/src/network/server/channel.rs` uses `client_salt ^ 0x4254_4550` as the connection id, so the id depends on the client alone.
- Release or present an acquired swapchain image when its extent is `0` or at least 65535. `crates/byte-engine/src/rendering/renderer/core.rs` drops the `PresentKey` and stores `None`, so a minimized window keeps the image acquired and later acquires fail.
- Reject glTF and FBX URIs that escape the asset root. `resolve_gltf_uri` returns absolute paths and `..` joins unchanged (`crates/resource-management/src/asset/handler/implementations/models/gltf/io.rs`), and `read_asset_from_source` opens `base_path.join(url)`. On Unix an absolute URI replaces the base. FBX textures take the same path. Environment maps already reject this.
- Make Vulkan `set_frames_in_flight` grow and shrink without sharing resources or panicking. Lowering the count hits `unimplemented!()` in `crates/ghi/src/backends/vulkan/context/traits.rs`. Raising it extends image and synchronizer chains by one node and does not rebuild dynamic buffers, so two sequences can share one `VkBuffer`. The renderer currently stays at 2, which matches context creation.
- Copy retained bytes on GHI buffer resize, and free Vulkan image memory when an image is resized. `crates/ghi/src/backends/vulkan/context/resources.rs` still has the copy todo, asserts when the buffer has staging, and can delete the old `VkBuffer` after only one sequence fence. Image resize leaves the old `VkDeviceMemory` allocated until the context drops. Metal and DX12 also replace a resized buffer without copying the previous CPU contents.
- Rebuild Metal dynamic resources when the frame count changes. `set_frames_in_flight` in `crates/ghi/src/backends/metal/context/traits.rs` only retires upload slots and resizes `internal_upload_queues`. Descriptor sets, synchronizers, and dynamic buffers stay chained at their old length, so `nth_handle` reuses the last node.
- Add `else` to BESL, then remove the SSGI workarounds for it from `crates/byte-engine/assets/rendering/visibility/ssgi-*.besl`. It needs the parser or lexer, the VM, and the MSL, HLSL, and GLSL backends.
- Remove the GLSL f16 vector conversion helpers (`F16_VECTOR_CONVERSIONS` in `crates/resource-management/src/shader/besl/backends/glsl/generator.rs`) once NVIDIA fixes its Vulkan shader compiler. A vector `OpSpecConstantOp FConvert` from 32- to 16-bit floats crashes pipeline creation on drivers 615.71.09 and 595.44.16; glslang emits it when a specialization constant, such as a material's static color, is narrowed to an f16 vector, so the helpers route the conversion through a function call. Check a new driver with the 15-line repro `e.spvasm` and the `nvrepro` program in `~/tools/nvrepro` on the Linux box; see "Narrow f16 vectors through functions in GLSL" in `docs/develop/besl/compilation.mdx`.
- Return a parse error for a zero-length BESL array. `u32[0]` is accepted, then `Node::array` expects a non-zero size in `crates/besl/src/lexer/ast.rs`.
- Emit `vec3u16` raster I/O as a non-interpolated integer on HLSL, GLSL, and MSL. `is_integer_type` lists the 2- and 4-component forms and omits `vec3u16`, so the stage output is interpolated or the backend compile fails.
- Give the Vulkan and DX12 GHI backends native per-layout descriptor sets, as Metal has. Both take `ghi::ShaderDescriptorSet` and `ghi::DescriptorSetLayout` now, but `create_shader` flattens the used resources into one flat-slot list (`shader::flatten_used_resources`), `create_descriptor_set` ignores its layout, and each pipeline still materializes its own native descriptors from retained flat-slot writes. Create one native set or descriptor table per `DescriptorSetLayout`, share it between pipelines, check writes against the layout, and match bound sets to a pipeline's layouts by `DescriptorSetLayout::identity` (`crates/ghi/src/backends/metal/command_buffer/encoding.rs` is the reference). The GLSL and HLSL BESL backends still emit one flat set or space; they need a set or space per layout, in the order `evaluation::collect_set_nodes` returns, which is also the order of `ShaderInterface::sets`. Vulkan set numbers are shared by a pipeline's stages, so either number sets per pipeline and patch the SPIR-V decorations, or require stages to list their layers in one order. The signature changes in `crates/ghi/src/vulkan` and `crates/ghi/src/dx12` were written without building either backend; compile and run both first.
- Fix the macOS `NSWindow canBecomeKeyWindow` warning.
- Stop the visibility pipeline from panicking past 1,024 resident primitives. `assert!(active_index < MAX_INSTANCES)` in `crates/byte-engine/src/rendering/pipelines/visibility/manager/mod.rs` counts every resident primitive of every ready renderable before culling, so a level of a few hundred multi-primitive props crashes. Cap or grow the instance buffer and report what didn't fit, as lights do.
- Build byte-engine without the `headed` feature again. `crates/byte-engine/src/gameplay/pathfinding/navigation.rs` imports `rendering::debug` unconditionally. Then check that a headless spawner ignores the rendering level kinds.
- Define texture usage semantics for resources consumed by multiple unknown render passes.
- Give UI element paths an identity that cannot repeat between live scopes. `RetainedTree::begin_frame` clears `path_counts`, and `scope_path` assigns the ordinal from that per-frame counter (`crates/byte-engine/src/ui/layout/retained_tree.rs`). Two mounts with the same name under one parent started on different frames share a path, share element ids, and removing one removes the other's elements. Task ownership already uses `ScopeId` and is unaffected.
- Upload only the bytes a frame wrote to a Vulkan dynamic buffer. `Frame::get_mut_dynamic_buffer_slice` in `crates/ghi/src/backends/vulkan/frame.rs` queues a copy of the frame copy's whole staging buffer into its device buffer. The UI primitive, mask, curve, and band buffers are dynamic (`crates/byte-engine/src/ui/render_pass/mod.rs`), so a frame that writes them uploads about 14.7 MB of primitives plus about 4 MB of masks, curves, and bands per sink. Map host-to-device dynamic copies directly so they need no staging copy, or give the UI a smaller per-frame footprint instead, such as a ring suballocation of one buffer that holds only the live primitive count, which also removes the extra 14.7 MB per sink that Metal keeps for the second frame's copy.

# P1 - Runtime performance

## Frame and rendering

- Implement native cross-queue timeline-semaphore / fence synchronization, cross-queue hazard validation, and automatic cross-frame timeline tracking in Vulkan and DX12 `FramePlan` (`crates/ghi/src/backends/vulkan/queue.rs`, `crates/ghi/src/backends/dx12/queue.rs`), matching Metal's `MTLEvent`-backed `FramePlan` (`crates/ghi/src/backends/metal/queue.rs`). Both backends currently fall back to sequential execution on the primary queue.
- Render directly into swapchain images on Vulkan and DX12 without an intermediate proxy image or presentation blit when the requested `Uses` allow it, keeping the proxy fallback when required (e.g., when storage/sampled access is unsupported on native swapchain images). Metal now does this silently based on `Uses` (`swapchain_drawable_policy` in `crates/ghi/src/backends/metal/context/traits.rs` and `crates/ghi/src/backends/metal/presentation/frame.rs`).
- A/B `render.material-evaluation` `pipelines` against `pipeline-tiles`, and both against the build before the list modes moved to 16 x 16 quad workgroups and Morton-ordered blocks, on Quarry at 4K x 0.67 in `model_viewer` (level viewpoint and a grass-heavy one). Sweep `render.material-tiles.threshold` at 1, 16, 32, 48, and 64 under `pipeline-tiles`; 1 lists every tile and no pixel on its own, and 64 only whole tiles, with no slot test or claims. Compare frame `gpu` p50 from interleaved runs and the prepass and evaluation kicks in Metal System Trace. Record the result in `docs/develop/rendering/visibility/material-evaluation.mdx`, and make `pipeline-tiles` the default only if it wins on both views.
- Measure two changes to `pipeline-tiles` below a threshold of 64: let the slot test keep the mesh it loads instead of loading it again for the surface, and let the workgroups after the tiles take their pixels by index, without the claim's atomic, after the pixels the tile workgroups' idle threads claim.
- Let `pipeline-tiles` evaluation read the uber mode's 6 x 6 indirect-diffuse workgroup window (`MATERIAL_EVALUATION_TILE_WINDOW_SOURCE`): each half of a tile workgroup covers one tile there too. It needs a window per tile, with its origin from the list's tile instead of `thread_id`, and the fill and barrier before the slot test. Only the tile's own pixels can read the window; a pixel an idle thread claims lies elsewhere and keeps the global taps. Measure after the A/B above.
- Drive a tile-memory render pass (material, then lighting) from the per-pipeline tile lists of `pipeline-tiles`, drawing each list's tiles as instanced quads.
- Variable rate shading follow-ups (spec: the rendering reference's variable rate shading section).
  - Measure it: A/B `render.shading-rate.enabled` on Quarry and Sponza at 4K x 0.67 in `model_viewer`, still and while the camera turns, with interleaved saved binaries. Compare frame `gpu` p50, `stage.material-evaluation`, `stage.shading-rate`, and `stage.shading-rate-fill`, and check TAA hides the anchor rotation. Record the result in a design note under `docs/develop/rendering/visibility`.
  - Show the rates: add a `shading-rate` debug view that tints each coarse tile by its rates. Material evaluation's views already fill a pass's eight, so the view belongs to another pass, such as the fill.
  - Bind `Hardware Shading Rate` as the transparent phase's forward draws' shading-rate attachment. The `shading-rate` stage writes it on devices that report support, sized by `TargetScale::tiles`, but no device does yet: enable `ghi::device::Features::variable_rate_shading` in `GraphicsDevice::try_new` when `render.shading-rate.enabled` is set, in the same change that binds the image, so no frame writes an image nothing reads. Neither Vulkan nor DX12 has compiled the stage. Before attaching it: split the transparent render pass, so the depth copy, whose shader writes each pixel's depth, runs at full rate, which makes `Transparent Depth` a stored image on devices with support; and make `material_reflection_transparent` write every half-resolution texel its coarse fragment covers, since it now writes only from the first pixel of each 2 × 2 block, which a coarse fragment often isn't. Update the rendering reference's hardware rate rules first, and test on the Windows box. Only transparent surfaces gain, so measure that it pays for the split.
  - Add Yang et al.'s optional hysteresis, thresholds t (1 ± ε), and the limit that neighboring tiles differ by at most a factor of 2, if flicker between rates shows. The paper gives no ε; measure one.
  - Let partial edge tiles take a rate: render targets round a divided extent down, so the rate image has no texel for them and they shade at full rate.
- Decal follow-ups (spec: the rendering reference's decals).
  - Measure the decal block's cost in a scene without decals: A/B `render.decals.enabled` under `pipelines` and `uber` on Quarry and Sponza at 4K x 0.67 in `model_viewer`, with interleaved saved binaries. Compare frame `gpu` p50 and `stage.material-evaluation`, and record the result in the material evaluation design note.
  - Add a decal overlay matrix: a table of which decal materials may overlay which surface materials, so each surface shader holds only the decal arms it can show instead of every decal material's. Today every opaque shader embeds every `Decal` variant (`embedded_domains`), which is M × D arms in the list modes.
  - Measure what decal arms cost: bake time and frame time with 1 and 4 decal materials under `pipelines` and `uber`, with interleaved saved binaries, and record the numbers in the material evaluation design note.
  - Bake the per-material shaders again in development builds when a decal's arm is missing in the list modes, as the uber shaders do, so a decal material added while the application runs draws without a restart.
  - Add a flat normal image to the engine assets and a `normal` image to `byte_engine/rendering/decal.bema`.
  - Check decal materials on Vulkan (generous-worker) and Direct3D 12 (pc-facundo): the DX12 shader variants bake now passes embedded arms to `generate`.
- Deferred material evaluation follow-ups, once its M4 gate (`reports/Deferred material evaluation 4K.md`) shows a net frame-time win over `pipelines`. Spec: the rendering reference's deferred G-buffer.
  - Move screen-space reflections out of the lighting shader into their own high-occupancy pass, at half resolution or over glossy tiles, where a hierarchical trace over the min-depth pyramid can pay off.
  - Give the surface draws a per-pipeline driver if the uber surface shaders limit the gate: Nanite-style material depth (a classify draw writes each pixel's material slot into a memoryless depth attachment) and 8 × 8 tile quads per pipeline with depth `EQUAL`. That needs a depth compare option in raster pipelines and indirect instanced quads.
  - Discard transient attachments on Direct3D 12 at the end of the pass with `DiscardResource`, which `StoreOp::Discard` doesn't record there.
  - Clear `Lit` with the pass's load instead of the lighting shader's zeros at background pixels, if `Lit` becomes a color attachment of the pass.
  - Run the GHI rendering suite, including `render_pass_draws_read_earlier_draws_attachments`, on Vulkan (generous-worker) and Direct3D 12 (pc-facundo), and the deferred mode in an app on both. Both were offline when the backends were written, so neither ran on a GPU; check NVIDIA accepts set-and-binding input attachments mapped onto descriptor heaps, and that the D3D12 debug layer accepts null render-target views in the read slots.

- Measure Quarry mesh loading and LOD residency against a stable baked resource store after the instance-lifecycle startup fix. Check competition between mesh refinements and full texture chains in the four shared loader lanes, the material-readiness gate on LOD demand, and the repeated reads and conversion from one-level-at-a-time refinement. Deferred at the user's request; do not change loading or residency policy as part of the instance-lifecycle fix.

- Cancel mesh requests that still wait in a loader queue once nothing uses the mesh, if a measurement shows it pays off. Today `release_unused_meshes` (`crates/byte-engine/src/rendering/pipelines/visibility/manager/mod.rs`) only restarts the wait of a mesh that isn't resident, so a mesh the camera already left still loads, ahead of newer requests in the same queue.
  - Measure first, on a fast fly-over in the RTS sandbox: count mesh loads that finish after the mesh lost its last use, and how long needed requests wait in the queue. Skip the rest if both are small.
  - Cancel only queued requests. A load that started already took geometry ranges and maybe a staging lease, so let it finish and release its result as today.
  - Send cancelled keys to the lanes through a queue, as `LoaderClient::forget` does, so the render thread never locks the registry. A mesh cancelled and requested again before a lane reaches the old submission must still load, so tell submissions of one key apart, for example with a generation.

- Reuse the fetched taps when ray-traced indirect diffuse reconstruction retries with the triangle-plane normal, without weakening either normal or tangent-plane rejection. The covered-facet fix raises material evaluation from 2.0058125 to 2.1334795 ms (+6.36%) on Sponza's close lion view at 1920 × 1080 on an Apple M4; frame time rises 0.84%, within the runs' spread, so it does not yet meet `AGENTS.md`'s no-regression bar. Keep the three `surfel_reconstruction_*` regressions and repeat the native A/B/B/A timing and square/wide captures after optimizing.
- A/B the directional shadow pyramids' coarse levels on the GPU. `DIRECTIONAL_SHADOW_PYRAMID_LAST_LEVEL` 5 adds one coarse lit sample ahead of the blocker search and one coarse umbra sample ahead of the first-level min-depth probes (`layouts/directional_shadows.besl`). Lit and deep-umbra pixels should get cheaper, while penumbra pixels pay two extra reads, and on Metal each coarse sample is emulated with four reads. Time `sun-visibility-resolve` on the slate quarry at 3840 × 2036 and render scale 0.67 against a build with the last level set equal to the first, and keep the levels only if the frame gets faster.
- Use Metal's native sampler reduction on Apple10 GPUs. A BESL `sampler` with `reduction: min` or `max` always reduces in shader code on Metal (`_besl_downsample_*` in `crates/resource-management/src/shader/besl/backends/msl/emit.rs`), because a baked shader doesn't know its GPU family. On Apple10 a `constexpr sampler(..., reduction::minimum)` reads one texel instead of four at levels above 0, which occlusion culling does for every meshlet. Bake an Apple10 variant, or pick the reduction at pipeline creation with a function constant, and A/B the culling and sun-visibility stage counters.
- Elide redundant barriers in the Vulkan resource tracker as the Metal tracker now does. `MetalResourceTracker::plan` in `crates/ghi/src/backends/metal/resources/synchronization.rs` logs every encoder barrier it hands out, stamps each state with the log length when it was recorded, and skips a same-encoder hazard that a logged barrier already orders: one whose `after` stages hold the state's stages, whose `before` stages hold the use's stages, and, for a read of a write, that carried `Device` visibility. The Vulkan tracker's `vkCmdPipelineBarrier` is issued per hazard the same way, so the interleaved screen-space passes in `crates/byte-engine/src/rendering/pipelines/visibility/render_pass.rs` pay a barrier per stage there. Vulkan needs the equivalent with execution plus memory dependencies, where a logged barrier covers a hazard when its source stages and access hold the state's and its destination stages and access hold the use's. DX12 already skips a UAV barrier between two uses that only read (`unordered_use_needs_barrier` in `crates/ghi/src/backends/dx12/context/transfers/synchronization.rs`). Vulkan can't be verified on this Mac; test with the tracker unit tests ported from the Metal ones, then a GPU run on the Linux box.
- Reuse the slots that `export_image` empties. `ResourceCollection::take` (`crates/ghi/src/submission/frame_resources.rs`) leaves the slot empty and never hands its index out again, so the loader context's image list grows by one entry per loaded image for as long as an application streams. Add a free list with generation-checked handles when image destruction or texture streaming lands.
- Check, on a driver that exposes `VK_EXT_descriptor_heap`, the barrier `Context::expect_shared_buffer_writes` adds to the first use of each shared geometry buffer in a frame. NVIDIA's 615.71 driver on an RTX 3060 exposes the extension, and there `cargo nextest run -p byte-engine-ghi --test rendering --ignore-default-filter` passes with validation and the `retained_work` benchmark runs. Mesa 26.1 RADV still lacks the extension, so no test that creates a pipeline runs there.
- Give GHI factory shaders a retention contract. `Factory.shaders` only grows on Metal (`crates/ghi/src/backends/metal/factory.rs`) and Vulkan, and each development rebake of a shader adds a new native library or module without freeing the old one. On Metal, a closest-hit shader also keeps a binary function for each set of specialization constants a ray tracing pipeline used it with (`Shader::binary_functions` in `crates/ghi/src/backends/metal/pipeline.rs`). `PipelineManagerServer` reuses one handle per prepared shader, so steady-state growth is bounded by the distinct shaders; add `destroy_shader` or content-addressed factory shaders when shaders stream or rebake often.
- Add allocation instrumentation and budgets for steady-state frames, GHI recording, audio callbacks, and BELD peak memory before large optimization work.
- Extend the existing shared frame allocator into GHI for frame-local scratch allocation.
- Add borrowed GHI frame allocators with two lifetime classes: CPU scratch reset after submission and retained frame-slot storage reset only after its `FrameKey` completes.
- Route backend recording scratch through those allocators: Vulkan semaphore/copy/barrier data, Metal resource/binding/attachment/push-constant data, and DX12 pipeline/binding/queue data.
- Keep Metal finished-command-buffer updates, native object ownership, readback state, and completion data out of CPU scratch.
- Change GHI collection-returning APIs such as `transfer_textures` to accept caller-provided storage or allocator-aware output.
- Prefer `SmallVec` for normally tiny GHI collections such as swapchains, command buffers, descriptor sets, present drawables, and semaphores.
- Replace Vulkan command recording's full device state-map clones with immutable base state plus recording-local changes, and clean up the transition implementation. Recordings already plan into vectors they reuse (`PlanningStorage` in `crates/ghi/src/backends/vulkan/command_buffer/transitions.rs`), but every batch that records barriers still allocates its image and buffer barrier vectors, and `PlannedTransitions::update_buffer_state` allocates a new range vector for each buffer it touches.
- Replace render-target linear lookups with direct `(SinkId, ResourceId) -> ImageIndex` maps and per-sink image lists.
- Replace the temporary simple and visibility pipeline renderable-transform maps with proper retained component storage.
- Precompute render-pass resource access and attachment templates instead of rebuilding hash maps and vectors each frame.
- Remove material names from non-debug visibility builds.
- Add reusable or allocator-aware listener draining.
- Replace generated meshlet membership scans with fixed-capacity local storage and a generation-tagged global-to-local lookup, or consistently use meshopt.
- Coalesce visibility instance render calls into one dispatch over a compact instance and meshlet work list.
- Sort visibility and transparent work by camera distance where required.
- Let a shadow view draw a detail level finer than the camera's in `meshlet-task.besl`. A shadow view picks its own level, but only from the camera's level down, so a caster far from the camera still casts a coarse shadow where that shadow lands near the camera. Finer levels need each primitive's whole level table resident or requested for the view, and work items sized for the largest level a view draws; today they follow the camera's level (`crates/byte-engine/src/rendering/pipelines/visibility/geometry/lod.rs`, `mesh_dispatch.rs`).

## UI

- Retire completed physics ray queries and responses from the Inspector catalog, and query scene entities before materializing unrelated diagnostics. NPC sight queries still grow the catalog over time. `DefaultInspector::entities` lists only entities with a `transform` property as a temporary patch, and input actions, which hides other entities without a transform; remove the patch once the catalog retires message handles.
- Reuse UI layout, draw-list, geometry, vertex, index, text, relation, and batch storage instead of rebuilding and cloning it each frame.
- Replace UI layout relation and element scans with an ID index and contiguous parent-to-children adjacency storage.
- Replace hit-test `Vec<Vec<usize>>` buckets with contiguous candidate storage plus per-cell ranges.
- Return references or compact handles for UI primitive shapes instead of cloning them.
- Drive multiple animations concurrently using a single animation driver.

## Physics

- Group contacts by time of impact or use collision substeps so every body is not advanced once per contact.
- Kinematic movement (`crates/byte-engine/src/simulation/physics/dynabit/kinematic.rs`): add a step-up height so characters climb stairs and curbs, and make the walkable slope a `Body` property that also stops a body sliding up steeper slopes; specify both in `docs/reference/physics.mdx` first.
- Kinematic movement: find obstacles through the broad phase instead of scanning every body's bounds for each kinematic body.
- Kinematic movement: let an impulse on a kinematic body with gravity set its fall speed, so a character can jump through physics instead of only in its animation.
- Kinematic movement: push dynamic bodies a kinematic body walks into with an impulse weighted by its mass, instead of leaving them to the overlap correction of a body without mass.
- third_person sandbox: pull the orbit camera in when a wall is between it and the character (spring arm), from a ray or sphere cast.

## Audio and input

- Implement runtime audio output device switching on Windows (`crates/ahi/src/os/win32.rs`): list devices with `IMMDeviceEnumerator`, follow the default through `IMMNotificationClient`, reopen the WASAPI client on `AUDCLNT_E_DEVICE_INVALIDATED`, and implement `output_devices`/`set_output_device` per `docs/reference/audio.mdx`.
- Implement runtime audio output device switching on Linux (`crates/ahi/src/os/linux.rs`): list ALSA PCM hints, reopen the PCM on selection, decide how to follow the default (PipeWire/PulseAudio default sink), and implement `output_devices`/`set_output_device` per `docs/reference/audio.mdx`.
- Resolve named input triggers to handles during action registration and index device classes and triggers by name.
- Decide how modifier keys behave across input sinks: a sink that captures `Ctrl` currently claims it, so a later sink's `Ctrl+S` no longer resolves. Consider modifier-only controls that sinks read without claiming.
- Input bindings: add action sets or contexts with priorities beyond one sink per consumer, composites (four keys to one 2D vector), hold and tap interactions, dead-zone processors, per-seat bindings for local multiplayer, and a warning when two actions in one sink share a trigger.
- Input bindings: give a controls screen a way to read the next pressed trigger without keeping an extra sink that must pull every tick.

## Metal-specific

- Enable macOS Direct-to-Display scanout by keeping `CAMetalLayer.framebufferOnly = true` by default. `crates/byte-engine/src/rendering/renderer/core.rs` unconditionally binds window swapchains with `Uses::Image | Uses::TransferSource`, which makes `swapchain_drawable_policy` (`crates/ghi/src/backends/metal/context/traits.rs`) set `framebufferOnly = false`—disabling lossless framebuffer compression and leaving fullscreen runs composited (`direct_to_display = 0`). Bind swapchains with `Uses::RenderTarget` only by default, routing screenshots, UI backdrop blurs, and debug views through an offscreen target or on-demand fallback only when active, then verify `Direct` scanout via `MTL_HUD_ENABLED=1` / Metal System Trace in native fullscreen (`opaque = true`, no overlapping views).
- Move `CAMetalDisplayLink` onto a dedicated high-priority non-main `NSThread`/`NSRunLoop` rather than `NSRunLoop.mainRunLoop()` (`crates/ghi/src/backends/metal/presentation/display_link.rs`) if AppKit modal loops (menu tracking, titlebar drag, live resize) ever stall the main run loop and delay `needsUpdate:` or `present()`.
- Patch a descriptor set's resource uses when one entry changes instead of building them again. `set_resource_uses` in `crates/ghi/src/backends/metal/command_buffer/encoding.rs` walks the set and `DescriptorUses::new` sorts the result once per changed set and per way a pipeline uses it. With 1,024 different textures that is about 13 µs on an Apple M4 when the textures are already in handle order, and the sort alone takes 28 µs when they are not, for each material variant that binds the table while textures stream in. `Context::resource_to_descriptor` already says which entries name a resource, so the entries of the resources a write touched can be replaced in the sorted table; share one table per large array between the variants that use it the same way.
- Track a large read-only descriptor table as one access. Every encoder that binds a 1,024-texture table plans and records 1,024 reads, about 12 µs on an Apple M4 (`streamed_texture_in_loaded_table_completed` against `streamed_texture_shared_by_pipelines_completed`). Register the table once per encoder in `MetalResourceTracker` and let writes look their resource up in the registered tables.
- Batch pending Metal buffer and texture uploads into one transfer command buffer and blit encoder.
- Avoid cloning Metal texture staging data and pipeline state during upload and descriptor binding.
- Simplify Metal frame-chain handle deduplication if frame counts grow beyond the current small fixed count.

# P1 - Bake and asset performance

- Compile Linux shaders in parallel again. `PlatformShaderCompiler::compile` in `crates/resource-management/src/shader/besl/backends/platform.rs` runs shaderc on the calling thread with the `PlatformToolchain`'s one compiler, because a blocking worker can't borrow it, so a bake compiles its SPIR-V shaders one after another. Give each bake worker its own `shaderc::Compiler`, owned by the worker, if bake times get worse.
- Free idle offline GPU pyramids. `GPUMipProcessor` in `crates/resource-management/src/resources/image/mips/gpu.rs` keeps every pyramid it creates because the GHI has no `destroy_image`/`destroy_buffer`; `GpuProcessor::MAX_BATCH` bounds the count per extent. Add GHI resource destruction, then evict least-recently-used idle slots against a byte budget next to the bake memory budget. Then free the staging buffer `create_lookup_texture` (`crates/byte-engine/src/rendering/shaders/lookup_textures.rs`) creates for each lookup texture once its copy returns.
- Batch environment-map bakes the way material mips are batched. `GPUIBLProcessor` in `crates/resource-management/src/processing/ibl/gpu.rs` records one workload per request in `GpuProcessor::process`; give it per-request scratch and record a batch in one workload, so several HDR images share one submission and one wait.
- Replace asset-handler tuple results with an allocator-backed or borrowed `BakedAsset` payload that storage can consume before arena reset.
- Redesign `MeshProcessorSession` as a two-pass packer that computes offsets and writes directly into one final allocation.
- Let glTF parsing borrow GLB and external BIN data instead of copying whole buffers.
- Flatten glTF traversal into one caller-owned primitive record buffer rather than separate tree and primitive collections.
- Bake each unique glTF material once, resolve primitive material references concurrently, and reuse generated resources.
- Move generated glTF and FBX material factors (base color, metallic, roughness, emission, normal scale, occlusion strength) out of the BESL source into per-material GPU data, so materials that differ only in factors share one compiled shader. Generated shaders are already shared per graph (`store_generated_shaders`), but factors are still written into the program as literals. Specialization constants can carry them, but each distinct value still compiles its own pipeline; a factor array in the visibility `Material` struct, filled from variant variables, would let them share one.
- Extract independent glTF primitive attributes concurrently before constructing the mesh source.
- Run independent BEMA shader loading/compilation and material/variant variable resolution concurrently while preserving order.
- Make a `.bemx` or `.bema` edit reach the screen faster than about 1 s in debug runs. Each material's shader carries the engine's whole shading program, about 117 KB of MSL, so BESL lowering (about 150 ms, 114 ms with BESL and resource management optimized) and the offline `metal` compile (about 380 ms, 267 ms of it parsing and checking) scale with engine code, not with the material. Compile the engine's shading code once and link each material's evaluation function against it, for example with Metal function linking, so an edit compiles only the material's own code. The watcher's 250 ms debounce adds a quarter of that; keep it, since some editors save in bursts.
- Compress generated image mip levels concurrently after mip-chain generation.
- Drain BELD's buffered task stream directly instead of collecting unit results.
- Replace formatted mip stream names with typed stream identifiers or prefix-plus-index metadata.
- Replace ad-hoc per-call `std::thread::scope` worker spawns in asset/resource processors (terrain decode, planning, and node building in `crates/resource-management/src/processing/processors/terrain*` and `asset/handler/implementations/models/terrain.rs`, plus LUT and flipbook processors) with a shared compute/worker pool owned by `AssetManager` / the task system so concurrent bakes never oversubscribe or spawn redundant threads.
- Add optional fast analytical grid sub-LODs inside terrain node meshes (e.g. 128→64→32 with stitched locked borders, without `meshopt::simplify`) so shadow cascades and progressive base-block streaming can draw coarser levels within a single terrain node while keeping bake time and disk size low.
- Add lazy on-demand terrain node baking in development builds: baking `<terrain>.terrain.bead` stores the `Terrain` tree metadata (including `skirt_depths`) immediately in <1 s, and individual `<terrain>#nodes/<level>/<column>/<row>` meshes bake on demand as the camera streams them (caching or window-reading the height map instead of re-reading and re-planning the whole map per node); `beld bake` still bakes the full node tree.

# P2 - Platform and feature completeness

- Add AccessKit's Windows and Unix adapters to `ghi`. `App::update_accessibility` drops updates in `crates/ghi/src/platform/window/os/win32.rs` and `wayland/lifecycle.rs`, and neither platform reports `AccessibilityEvents`, so Narrator and Orca read nothing. `accesskit_windows` subclasses the HWND like the macOS adapter; `accesskit_unix` talks to AT-SPI over D-Bus and needs an executor. Update the platform table in `docs/use/ghi/screen-readers.mdx`.
## GHI and windows

- Add stencil to raster and screen pipelines. GHI has no stencil formats, pipeline state, or attachments on any backend. It needs a depth-stencil format, load, store, and clear operations for the stencil aspect, compare and pass, fail, and depth-fail operations with read and write masks in `raster::Builder` and `screen::Builder`, and a reference value set on the render pass, on Metal, Vulkan, and DX12. The `.pipeline` assets need the same fields for both kinds.
- Implement Vulkan standalone command-buffer execution.
- Add a CPU fallback for `dstorage-gdeflate` textures when the DirectStorage runtime is missing. The loader logs that native I/O is unavailable, and GPU-encoded textures then fail to load (`crates/byte-engine/src/rendering/resources/loading/loader.rs`). Decode the blocks with the DirectStorage codec's `DecompressBuffer` (or a portable GDeflate decoder) into the staging arena instead, using the block table in `ResourceGpuBacking::blocks`.
- Measure DirectStorage texture streaming against staged CPU-compressed textures on a real scene and tune `gpu_payload::MAXIMUM_BLOCK_DECODED_SIZE` and the loader's queue capacity from the results.
- Compile and run the Vulkan side of the shared ray tracing checks. `crate::rt` and `crate::pipelines::ray_tracing` now hold the rules Metal, Vulkan, and DX12 repeated, and the Vulkan backend calls them, but that code was written on the Mac and never compiled. Run `cargo check -p byte-engine-ghi --all-targets` and the ray tracing tests in `crates/ghi/tests/rendering/ray_tracing.rs` on the Linux box. The `CounterKind` change to `create_counter` in `crates/ghi/src/backends/vulkan/context/traits.rs` is uncompiled too.
- Reuse Vulkan shader binding table buffers and compaction query pools. Each `write_shader_binding_table` creates a dedicated buffer and retires the one it replaces (`crates/ghi/src/backends/vulkan/context/ray_tracing.rs`), and each batch of bottom-level builds creates and destroys a query pool (`crates/ghi/src/backends/vulkan/command_buffer/operations/acceleration_structures.rs`). Surfel GI rewrites its table whenever materials change and builds bottom levels while meshes stream, so keep retired buffers and pools until their frame completes and reuse one that fits.
- Add bottom-level acceleration structures that refit, for skinned meshes. Every bottom-level structure is built once with `PreferFastIntersection` and then compacted (`primitive_descriptor` in `crates/ghi/src/backends/metal/resources/acceleration_structures.rs`). Skinned geometry needs a structure that prefers fast builds, skips compaction, and refits from the skinned positions every frame.
- Compact bottom-level acceleration structures on contexts that never start a frame. Compaction advances only in `start_frame` (`advance_acceleration_structures` in `crates/ghi/src/backends/metal/context/resources/acceleration_structures.rs`), so structures built by recordings outside frames keep their built size until a frame starts on that context.
- Build bottom-level acceleration structures on the loading timeline. Builds run on the render context within a per-frame triangle budget, because acceleration structures cannot move between contexts: that needs export and intern for them, as images have, and a loader queue that can run builds.
- Decide how GHI should handle potentially unused staging buffers.
- Keep resource I/O files open across streaming steps. The loader opens a texture's native file for each load and closes it when that load's reads finish (`finish_reads` in `crates/byte-engine/src/rendering/resources/loading/loader.rs`), so a texture that loads its coarse mips and then its full chain opens the file twice, and finer streaming would open it more. Keep a bounded cache of open `ResourceIoFileHandle`s keyed by path, 128 or so to stay well under the 256-file default, that reuses an open handle and closes the least recently used one only while no read of it is in flight.
- Implement macOS cursor visibility and confinement.
- Wire real platform input seats across X11, Wayland, Win32, and the byte-engine input collector.

## Engine systems

- Start sequence audio sections on the audio clock. The `audio` track spawns a section's graph in the simulation step that crosses its start (`crates/byte-engine/src/sequence/tracks.rs`), so a sound can start up to a step late. Schedule the start sample from the section's time instead.
- Mark a placement on the transform update itself instead of the separate `PlaceTransformation` message that `ShownTransforms` joins by handle (`crates/byte-engine/src/rendering/scene/shown_transforms.rs`). A placement whose transform never arrives stays queued and can place a later, unrelated update. Let physics' kinematic mover read the same fact, so gameplay teleports place too.
- Blend a sequenced clip inside the graph player, as an override layer, instead of replacing the pose where `UpdatePose` is sent (`crates/byte-engine/src/animation/system.rs`). Bone anchors and other pose readers follow the graph, not the cutscene clip, until then.
- Sample only a clip-node transform track's ancestor chain. `ClipNode` in `crates/byte-engine/src/sequence/tracks.rs` samples the clip's whole local pose each step; expose a per-track sampler from `crates/byte-engine/src/animation/skeletal.rs`.
- Remove the per-step name allocation of the `material_parameter` sequence track: `SetMaterialParameter` takes an owned `Cow<'static, str>` (`crates/byte-engine/src/rendering/shaders/material_parameter.rs`); a resolved parameter handle would avoid it.
- Spawn a shot's setups ahead of its cut. A setup activates on the step its shot starts, and what it spawns renders a frame or two later, so the first frames of a shot miss its props (frames 138 and 140 of `third_person`'s intro). Specify a preroll in `docs/reference/sequences.mdx` (for example, activate the setups of the next shot a fixed time before its start, hidden until the cut), then implement it in `crates/byte-engine/src/sequence/system.rs`.
- Add a mesh visibility component and a sequence track that drives it, so a shot can hide a prop without deleting it.
- Add blended shot transitions to sequences. Shots only cut (`update_shot` in `crates/byte-engine/src/sequence/system.rs`); a transition would blend two cameras' transforms and lenses over a duration, specified in `docs/reference/sequences.mdx` first.
- Keep sequence players in sync between host and guests: replicate the `SequencePlayer` creation and send a corrective `SequenceControl::Seek` when a guest's time drifts from the host's.
- Show sequence players in the inspector with a scrub control that sends `SequenceControl::Seek`, `Pause`, and `Resume`.
- Let an `animation` section of a sequence apply its clip's root displacement (`root_motion`), from where the target stood at the section's start. Sequenced poses post the identity root motion (`crates/byte-engine/src/animation/system.rs`), so a transform track places the target today.
- Inertialize a sequenced pose back into the graph when an `animation` section ends, instead of the weight blend `blend_out` gives (`crates/byte-engine/src/animation/sequenced.rs`), using `PoseInertializer`.
- Keep the order of setups and cameras that `SequenceBuilder` adds. It builds a `serde_json::Map`, which sorts names without the `preserve_order` feature, so code-built sequences index setups and cameras alphabetically while files keep their order.

- Store resources that a game bakes at runtime, in release builds too. Add a writable per-user resource store layered over the shipped read-only one, with `ResourceManager` reading the writable layer first, so requests never need to know which store answered. Keep it under the application's `cache.path` or a sibling data directory. Deferred at the user's request when asset mounts were added.
- Move the DX12 shader caches (`shader-dxil-cache/` and `shader-pdbs/`) from beside the executable into `cache.path`, which may be read-only in an installed build. `Device::hlsl_dxil_cache_path` and `Device::shader_debug_hlsl_path` in `crates/ghi/src/backends/dx12/context/initialization.rs` use `current_exe`. Passing the directory through `ghi::device::Features` makes it lose `Copy`, which every backend relies on, so give GHI another way to take it, and compile the Vulkan and DX12 backends after the change.
- Split static vs. dynamic shadow cascade caching (`crates/byte-engine/src/rendering/pipelines/visibility/shadows/shadow_updates.rs` and `render_pass/lighting/shadows.rs`): keep a cached static depth map per cascade and only re-rasterize moving or deformed casters (such as Quarry's 31 wind-displaced shrubs) on top when the cascade view is unchanged (`UpdateTier::Current`).
- Skip the render targets of visibility features a project leaves out. With `VisibilityFeatures` turning off SSGI or contact shadows, `create_ssgi_targets` (`crates/byte-engine/src/rendering/pipelines/visibility/render_pass/indirect/ssgi.rs`) and the contact trace target in `create_sun_visibility_targets` are still allocated per sink.
- Light the first frames after launch with surfel GI on. Since `08a64beec`, a pixel that no surfel lit and that no light on the screen reaches gets none, so every surface the sun doesn't reach is exactly black for the first 26 to 90 frames (measured in the Sponza model viewer on 2026-11-01, raw `Lit` on the shaded floor; it settles near 0.1 and stays there). Bringing back the environment's unoccluded irradiance as a fallback would return the white flash that commit removed, so find a fill that is safe in enclosed rooms: for example, hold presentation or the GI's contribution until the first surfels have their rays, or weigh a fallback by an occlusion estimate. Measure the launch frames and that commit's 60° gallery turn before and after.
- Decide whether the fitted ACES paths stay. The `aces2-color-grading` pass (`crates/byte-engine/assets/rendering/color-grading/aces2.besl`) now renders the official ACES 2.0 Rec.709-D65 100-nit sRGB-piecewise transform from tables computed offline by `scripts/generate-aces2-tables.py`, and agrees with OpenColorIO within 0.002. The `aces` tone mapper and the `aces-color-grading` pass still use Hill's fit. Retire them, or move them onto the ACES 2.0 transform, and validate against the Academy's golden images, which haven't been run.
- Support self-overlapping and intersecting transparent surfaces with forward per-fragment shading or OIT.
- Implement sampled UI colors, the remaining UI layout branch, primitive style access, and non-box bounding boxes.
- Spawn and despawn a server-side client entity when BETP reports `ClientConnected` and `ClientDisconnected`. `network::Server::drain_events` reports both, and nothing creates an entity for them yet.
- Make the HTTP inspector opt-in. `HttpInspectorServer::new` starts with every headed application and accepts unauthenticated loopback requests. `POST /messages` can move or delete entities and trigger actions, and `DELETE /` closes the process.
- Add a starburst and a lens dirt texture to the screen-space lens flare in `crates/byte-engine/src/rendering/render_passes/camera_effects/lens_flare.rs`. The starburst should rotate with the camera's orientation from `Sink::view`, and the dirt texture should modulate the flare, and optionally the bloom, at composite time. Both need texture assets loaded by the pass.
- Build the CPU animation graph, evaluate imported glTF and FBX clips into `VisibilitySceneManager::write_skinned_pose`, apply retained rigid primitive nodes, and provide animation-safe bounds so posed meshlet culling can be re-enabled.

- Send controller outputs to Xbox controllers on Windows. The Xbox driver's HID collection offers no output reports, so `Gamepad.LowFrequencyRumble` and `Gamepad.HighFrequencyRumble` reach them only through `XInputSetState` or GameInput. Add that path beside the HID writer in `crates/byte-engine/src/input/devices/gamepad.rs`.
- Read and rumble Xbox controllers over Bluetooth. Their HID input report `0x01` (16-bit sticks first) isn't the layout `parse_xbox_360` decodes, and output report `0x03` (enable mask, trigger and main motors 0 to 100, duration, delay, repeat) isn't encoded.
- Add DualSense adaptive triggers and audio-driven haptics, and Switch Pro Controller rumble and player lights, as more `Gamepad.*` device outputs.
- Give `ActionEvent` the device that caused it, so feedback can go to that controller alone instead of every device in its seat. Outputs sent to a seat reach every controller of the class today, since only the stub seat exists.
- Add an HRTF microphone kind for headphones: on a stereo output, convolve each positioned playback with a public HRIR set (such as MIT KEMAR) so front, back, and elevation can be heard. `Microphone::binaural` is an ear pair that pans across the speakers today (`crates/byte-engine/src/audio/microphone.rs`), and elevation isn't heard.
- Give positioned playbacks their own attenuation: a reference distance, rolloff factor, and maximum distance per sound or per `.audiograph` file. Every positioned playback uses OpenAL 1.1's defaults today (`crates/byte-engine/src/audio/spatial.rs`).
- Add Doppler shift and occlusion for positioned playbacks, and a send to the 5.1 LFE channel, which nothing plays on. Occlusion and bounces read baked hull sets (docs/reference/assets/hulls.mdx): add a `sound_barrier` level kind that names a set, usually a coarser one than collision uses, and test the segment from each ear to each positioned playback against its pieces off the audio thread, with a stated cost per playback and per piece before it lands.
- Add a 7.1 output layout. `ahi::audio_hardware_interface::ChannelLayout` stops at 5.1, which the platforms map onto larger layouts.
- Reopen the audio device when the default device or its layout changes, such as headphones plugged in. The layout and the mix buffers are fixed when the device opens; only the Windows backend reopens a lost endpoint, in the same layout.
- Give audio channels a hierarchy and per-channel effects, such as a `voice` channel ducking `music`. Every channel feeds `master` directly, and volumes are folded into each playback's speaker gains (`crates/byte-engine/src/audio/audio_system.rs`), so there are no per-channel buffers yet.
- Keep the player's audio channel volumes between runs and connect them to a settings menu. `AudioChannel` volumes last only as long as the application; `audio.speakers` is a startup parameter, not a `Setting` the console can change.
- Move positioned playbacks with every tick, not only the ticks that render. The router reads shown transforms (`crates/byte-engine/src/audio/routing.rs`), which move only when a frame resolves them, so a sound follows a moving entity only while the application renders.
- Skip rendering audio graphs that have processors while they're unheard, such as a pitch-shifted positioned playback in a scene without a microphone or on a channel at volume 0: they resample and process every period, then mix nothing (`crates/byte-engine/src/audio/audio_system.rs`, `AudioGraphPlayer::render_as`). Advancing them like muted graphs drops processor continuity across the silence, so reset processor state when they're heard again. Hand finished players' processors back to the loader to free there too; the audio thread frees a pitch shift's per-channel state today.
- Open audio devices in 32-bit float by default, so the float streams take the mix without a conversion pass. `HardwareParameters::new` asks for 16-bit; stereo would still convert, because `StereoFloat32` frames are `(f32, f32)` and the mix writes `[f32; 2]`.
- Add sound volume shapes beyond the cuboid, such as a sphere, a capsule, and a convex hull or spline for rivers and coastlines. `SoundVolume::cuboid` is the only shape (`crates/byte-engine/src/audio/sound_volume.rs`); add the shape as a field when the second one lands, and its distance function next to the cuboid's in `Ear::hears_volume` (`crates/byte-engine/src/audio/routing.rs`).
- Give sound volumes a direction from outside: past the surface they keep the inside directions and only fade (docs/reference/audio.mdx, Volumes). Hearing them from the closest point, with a spread that narrows with distance as Wwise's and FMOD's size spread does, would let a harbor sound from the harbor's side.
- Trim the steady cost the sound volumes added to point sources: `positioned_mono_on_5_1` went from about 84 ns to 88 ns per 256-frame period, because every player's `Pan` and `PeriodTaps` grew to hold a volume's five and eight taps. Keeping volume taps in their own storage would give point sources their two-tap layout back.
- Check 5.1 output on a 5.1 device on macOS, Windows, and Linux. The CoreAudio channel layout, the WASAPI channel mask, and the ALSA channel map were written against the APIs; only stereo built-in output was heard.
- Check controller outputs on hardware: DualSense and DualShock 4 over USB and Bluetooth on macOS, Linux, and Windows, Xbox One and 360 controllers over USB, and Xbox One and Series controllers over Bluetooth. Only the report encoders are tested, and the Linux hidraw writer was written on the Mac without compiling.

- Run the sandbox `vr` app on an HTC Vive: through Monado's real compositor on Linux, and through SteamVR on Windows, where the DX12 XR path (`crates/ghi/src/backends/dx12/context/xr.rs`) has only been cross-compiled from the Mac. Check stereo depth, floor height, the hand cubes, trigger vibration, and that the runtime's 90 Hz holds.
- Send depth to the XR runtime with `XR_KHR_composition_layer_depth`, so it can reproject frames; `docs/reference/xr.mdx` says depth isn't sent.
- Render both XR views in one pass through multiview and an array swapchain, instead of one sink per view.
- Show XR displays on Metal. `crates/ghi/src/backends/openxr.rs` needs a `Binding` for a Metal graphics binding, or another runtime behind the same `ghi::platform::xr` types.
- Suggest bindings for more controllers (Valve Index, Oculus Touch, Windows Mixed Reality) in `Actions::new`, adding control names to the XR reference instead of new value types.
- Report hand tracking through `XR_EXT_hand_tracking` as joint poses on the hand device classes.

- Release streamed meshes while ray tracing. `SceneAccelerationStructures` builds a BLAS per mesh and never releases one, so `VisibilityPipelineManager::release_unused_meshes` (`crates/byte-engine/src/rendering/pipelines/visibility/manager/mod.rs`) releases no mesh while the pipeline traces rays, and a long trip through a streamed world or over a large terrain keeps every mesh it visited. Destroy a mesh's BLAS once no frame in flight reads it, reuse its hit records, and then drop the early return.
- Pass terrain entities' material parameters to their node renderables. `SetMaterialParameter` on a `RenderableTerrain` entity reaches no node, since each node draws from a handle of its own; forward the entity's parameters to every node instance as `TerrainStreams` adds it, and update the terrain rules in `docs/reference/rendering.mdx#terrains`.
- Give terrains height queries for physics and gameplay, such as placing RTS units on the ground. The `Terrain` resource keeps no heights; store the height field as a payload stream, or a coarser copy of it, and specify how a query interpolates it in `docs/reference/assets/terrain.mdx`.
- Give terrain node meshes lightmap UVs when the bake builds lightmaps in. Each node could use its terrain-wide `UV` scaled to the node's square, since the surface never overlaps itself.

- Give skinned primitives detail levels once animation-safe bounds exist. `MeshProcessorSession` keeps them at full detail because simplification error is measured in the bind pose and the instance sphere is the rest pose, so the renderer could not tell when a coarser level is safe.

- Record emission in baked proxy surfaces. `proxy-transfer-hit.uber` evaluates a hit's emission and drops it, so a lit window or sign goes dark where its cell's proxy draws. Add a fourth texture only for proxies whose sources emit, and specify it in `docs/reference/assets/levels.mdx#baked-surfaces`.
- Reuse a proxy surface bake's setup between proxies. The bakes share the bake worker's device and run one after another, but `bake` in `crates/byte-engine/src/rendering/proxies/bake.rs` still makes a context, a `Loader`, geometry buffers, and a ray tracing pipeline for each proxy. In a development build, 20 proxies of a small level take about 30 s. Caldera has about 9,000 cells. Keep the loader and the loaded sources between proxies, and reuse the pipeline of proxies whose sources draw with the same materials.
- Measure baked proxy surfaces on Caldera's `whole.usda`: triangles and primitives per proxy, store size, and bake time, with `proxy.surface = baked` against `proxy.surface = source`, then pick the default `proxy.resolution`. Three BC7 textures of 512 texels a side with their smaller levels take about 1 MiB a proxy before a sparse cell's side shrinks.
- Fill empty proxy texels faster. `resolve` in `crates/byte-engine/src/rendering/proxies/surface.rs` fills with `dilate_tile`, which makes a pass over the whole texture for each ring of texels, slow at 4,096 texels a side, and it runs once for each of the three textures over the same mask. Fill once and replay the result for the other two, and use a jump flood, which fills in a fixed number of passes.
- Share a proxy's closest-hit shader between proxies. `bake_surface` in `crates/resource-management/src/asset/proxy.rs` assembles it under `<proxy>/shaders/`, so two cells with the same materials each generate, compile, and store the same shader. Store it under a prefix all proxies share, keyed by its cache key, and give `surface_producer` a rule for that ID. This is what lets proxies reuse a pipeline.
- Move what the GPU bakes share out of the lightmap module. `TracedScene`, `BakeLoad`, `load_scene`, `mesh_capacity`, and `upload` live in `crates/byte-engine/src/rendering/lighting/lightmaps/gpu.rs`, and `TexelRaster` and `LightmapTexel` beside it, though the impostor and proxy surface bakes use them too. Move them under `crates/byte-engine/src/rendering/baking`, and give the texel a name and a BESL layout of its own so `proxy-transfer.besl` stops importing the lightmap bake's.
- Give the asset manager one open set of bakers. `AssetManager` holds an impostor baker and a proxy surface baker, each with its own field, setter, `BakeContext` getter, and identity setting, so a third baker repeats all four.
- Measure the memory of cell proxies around a moving viewpoint in a world larger than one district. The 60 smallest proxies of Caldera's `map_ruins` hold 1.8M triangles, 88 bytes each in the store with their detail levels, and a ring of cells can hold two to three times as many. If that's too much, let the renderer unload their finer detail levels sooner, or store their vertices smaller.
- Spread a large segment level's arrival and departure over several ticks, or keep cells small enough. On an M4 in an optimized build, a level of 38,025 meshes, the size of Caldera's largest 128 m cell, makes ticks of 38 to 54, 36 to 40, and 17 to 22 ms in a row when it arrives and one of 33 to 37 ms when it leaves, against 10 ms otherwise. Spawning takes 13 to 20 ms of the first and `SceneGraph::cascade` 23 to 26 ms of the last; the rest is the renderer taking in the instances.
- Load streamed worlds faster in development builds. Every root request advances the epoch in `crates/resource-management/src/asset/manager.rs`, so it checks its sources again, and a cell or proxy is an output of its whole stage's bake, whose inputs are every layer. The view over Caldera's `map_ruins` and `st_e` takes about 30 seconds to settle on an M4, against 4 with `AssetManager::verify_once` and 2 to 4 in a release build. Find a rule that keeps "the next request finds a change the watcher missed" without checking a whole stage for each cell.
- Let a newly loaded mesh take room from finer detail levels. `GeometryBuffers::append_mesh` rejects a mesh whose coarsest levels don't fit, and the renderer never draws it, while a load of finer levels in the same position releases unwanted ones and tries again (`MeshResidencies::without_room`). With 12.6M vertices, indices, and triangles, two views over Caldera's `map_ruins` and `st_e` now miss no mesh. They missed 25 and 213 while each mesh stored a vertex for every face, so a denser view can still run out.
- Load large meshes without a large staging arena. `ResourcePlan` in `crates/byte-engine/src/rendering/pipelines/visibility/geometry/prepare.rs` prepares a whole mesh in one lease, and a load of finer levels reads each level's streams for the whole mesh, even for one primitive. `STAGING_BYTE_COUNT` in `crates/byte-engine/src/rendering/resources/loading/loader.rs` is 256 MiB so the ground of a Caldera terrain tile fits, which took about 250 MB more memory in that scene. Preparing one primitive (or a few) per lease fits any mesh, since primitives hold at most 65,536 vertices, and lets the arena shrink again.
- Read `UsdGeom.Camera` prims as a level kind, so a stage opens on its own cameras instead of a hand-converted `viewpoint` in a side `.level`.

## Surfel global illumination

- Light a frame with surfel GI on Vulkan in an application, and compare it with Metal. The visibility and surfel shaders compile for Vulkan, GHI traces rays and draws task and mesh pipelines there with validation on an RTX 3060, and the `cube` example starts with `--render.ghi.features.mesh-shading=true --render.surfel-gi.enabled=true` and presents frames without a validation error. That example bakes no assets and draws no scene, so no visibility or surfel pass has run on Vulkan yet. Bake the engine's assets on Linux with `render.surfel-gi.enabled` set to `true` (`beld bake --force`), render Sponza in the model viewer, check the `VisibilityPipelineManager.surfels` and `VisibilityPipelineManager.surfel-coverage` debug views, and fix what validation reports.
- Let rays hit skinned meshes, and let surfels follow moving instances. The top level places only unskinned geometry (`crates/byte-engine/src/rendering/pipelines/visibility/geometry/acceleration_structures.rs`), so characters neither block bounce light nor reflect it, and surfels keep the world position they spawned at. `surfel-validate` votes out a surfel whose surface moved away within 8 frames, and `surfel-integrate` one that geometry now covers, so the light on a moving object lags behind it while new surfels spawn and converge. Skinned meshes need the refitting bottom levels above; moving instances need surfels stored relative to their instance, which the grid then lists at the instance's current transform.
- Read only the lights that matter at a surfel ray's hit. `surfel_direct_light` in `crates/byte-engine/assets/rendering/visibility/surfel-shade.besl`, like `probe_direct_light`, loops over the whole light table and traces a shadow ray for each light within reach, so the shade pass's cost grows with the lights around the hits. Read the light clusters at the hit, or keep a short list of the brightest lights per grid cell, or pick one light per hit by its expected contribution and weigh it by that probability. Then run the model viewer's night scene, which surfel GI left black before hits read the light table; only the VM test `surfel_shade_lights_a_hit_with_the_scenes_lights_unless_something_hides_them` covers point and cone lights so far.
- Test alpha against masked primitives in surfel rays, with any-hit functions. Masked and blended primitives stay out of the bottom levels, so rays pass through foliage and glass. Add one generic any-hit function that reads the material's coverage texture and alpha cutoff, run it through an intersection function buffer at the same record indices as the hit groups, and mark the geometries without one opaque. Rebuild a mesh's bottom level when a material's alpha mode changes on reload; the build reads the modes only once.
- Record the frame-wide surfel stages on an asynchronous compute queue. The first sink records them before its raster passes, so the GPU runs them alongside those passes, which saved 0.27 ms on Sponza, but only until a later barrier waits for all earlier compute work; on a queue of their own, the grid, the trace, and the integrate pass could overlap any pass that doesn't read their results.
- Give every sink its own surfel grid, or center the grid between the sinks' cameras. The grid follows the first sink's camera (`SurfelGiParameters::grid_origin`), so a second sink far from it reads coarse cascades or no surfels at all.
- Rename `SSGI History` and `SSGI Normals` to names that cover both sources of indirect diffuse light, now that surfel GI writes them too, and update the targets table in `docs/reference/rendering.mdx`.
- Cut the rest of the surfel resolve's radial depth test, about 0.3 ms of `screen-space` on Sponza at 1024 × 1024 on an Apple M4. Each surfel's clearance (`surfel_moment_clearance` in `crates/byte-engine/assets/rendering/visibility/layouts/surfel_gi.besl`) is the minimum over its 16 cells, so a wall in any direction makes every pixel around the surfel map its direction and read four cells. On the stage E7b shaders, the three extra cell reads cost 0.15 ms and the four-moment solve 0.04 ms; the rest is each pixel and surfel pair's setup and first read. Try clearances per quadrant of the surfel's plane, where most of the pixels it lights lie, or loading each tile's surfels and their cells into workgroup memory.
- Prototype a final gather for surfel GI and evaluate sample reuse, the review items deferred from the kajiya comparison. Trace one short ray per half-resolution pixel, or per pixel of a checkerboard, that reads the surfels where it hits, and compare its noise and cost with the surfel lookup at the same total. Then try reusing the surfels' ray samples between neighbors that face the same way, as kajiya's restir-meets-surfel branch reuses its rays through reservoirs.
- Bring back the first frames of surfel GI's response to a large light change. When the sun turns on Sponza, 84% of the change remains after 15 frames, against 66% before the temporal pass and the ray classes, though the tail settles sooner: 2% after 120 frames against 9%. The light also starts about 4% below its final mean 25 frames after the view appears. Feed each surfel's inconsistency, or its priority class, into the history's confidence cut (`surfel_temporal_accumulate` in `crates/byte-engine/assets/rendering/visibility/layouts/surfel_temporal.besl`), or shorten `SURFEL_MEMORY_FRAMES` while a surfel's inconsistency stays high, and measure with raw `SSGI History` captures at a pinned view.
- Snap each surfel grid cascade to whole cells of its own. The grid origin snaps to whole cells of cascade 0 (`SurfelGiParameters::grid_origin`), so a coarser cascade's cells move by a fraction of themselves as the camera walks, and which of its cells list a surfel changes with them. The irradiance cache of kajiya scrolls each cascade by whole cells of that cascade.
- Tune surfel GI's defaults on scenes larger than Sponza: the surfel capacity, the ray budget, the 64 surfels a pixel reads, the priority class's three quarters of the budget, and the shares of the pool that surfels spawned by hits may take (`SURFEL_BOUNCED_SHARE`, `SURFEL_HIT_SPAWN_SHARE` in `crates/byte-engine/assets/rendering/visibility/layouts/surfel_gi.besl`). Sponza settles at about 1,500 surfels, about 400 of them spawned by hits, and young surfels keep the default budget of 16,384 rays a frame full; the default capacity of 32,768 surfels takes about 24 MiB.
- Trace webgiya's depth probe rays: one ray for a quarter of the surfels each frame, in a depth cell picked in turn, which updates only the radial depth. Guided rays visit dark directions rarely, so their depth cells go stale while the scene changes.
- Light enclosed rooms evenly and sooner. In Sponza's gallery, most diffuse light is bounce light spread from the few surfels whose rays found the sunlit courtyard, about one ray in several thousand: with no surfel light at hits, 88% of the deep gallery goes black. Its light spans a factor of 6 to 9 between the 10th and 90th percentile of pixels, and three guided runs read a third of an unguided run's level 600 frames after the view was pinned (1.7–1.9e-5 against 5.6e-5 pre-exposed), while runs captured later all read 4–6e-5. The build-up also dominates what a turn shows: after a 60° snap turn into the gallery, the revealed pixels' `SSGI History` reads 0.85–0.9 of its level 1,200 frames later, with a mean |log2| error of about 0.55 over frames 10–45, 0.4 at frame 60, 0.14 at 230, and 0.04 at 460, while young surfels' bright spots (above four times the later level) cover only 0.5% of the pixels. Measure the build-up at matched surfel ages first, then try sharing estimates between neighboring surfels that face the same way, and more rays for surfels whose light comes from rare bright hits; the 512-ray warm-up of young surfels is a first step.

## Baked lightmaps

The basic lightmap bake (`crates/byte-engine/src/rendering/lightmaps`) leaves these for later:

- Read authored second UV sets, glTF `TEXCOORD_1` and FBX `UVSet1`, instead of always unwrapping.
- Replace the dominant-axis unwrapper with an xatlas-quality one: chart growth by normal cone, seam-aware packing, and per-chart texel density.
- Pack the atlas tighter. Sponza fills about a quarter of its 2,048² image, because the row packer's square rounds up to the next power of two; try non-square images or a skyline packer.
- Store directional lightmaps (L1 spherical harmonics) so normal maps shape baked light.
- Denoise the traced light (an edge-aware filter over position and normal), so fewer samples give smooth light.
- Sort hits by material before shading them in the bake, as surfel GI does, instead of shading in ray order.
- Light the primitives a lightmap leaves out (masked foliage such as the slate quarry's ~62,600 grass instances, blended surfaces, and moving objects) with a baked irradiance volume: a sparse grid of 4³ bricks of L1 spherical harmonics traced from the same paths, as in Unreal's Volumetric Lightmaps, read by material evaluation's `lightmap_slot == 0` branch instead of the environment's light alone.
- Compress lightmap pages to BC6H and give them mips, so a level far from the camera reads less; alpha, the environment visibility, then needs a channel or image of its own, since BC6H holds RGB only.
- Stream lightmap pages by distance for levels larger than the slate quarry, instead of keeping every page of the resident lightmap loaded.
- Free a lightmap page slot's image when its lightmap is replaced or removed, instead of when another page takes the slot; that needs a way to unbind an element of a texture array.
- Light dynamic objects in lightmapped scenes, for example with probes baked from the same paths.
- Let masked materials occlude the bake's rays with an any-hit alpha test.
- Apply IES profiles to point and cone lights in the bake.
- Reduce the per-texel noise lightmaps show on large floors at 128 samples, before or with the denoiser above.
- Learn ray guides with one invocation per texel instead of per group. Learning batches run about 1.6 times longer than guided ones because a group's texels trace in turn; float atomics in BESL (or a per-texel cell buffer) would remove that, and then more paths could learn.
- Guide more than the first bounce, and weight the learning and guided paths' estimates by their variance instead of averaging them; at three bounces the later, cosine-weighted bounces hold most of the remaining noise.
- Importance-sample the environment at each hit (an environment CDF with MIS), so sharp skies and small openings stop needing the first bounce's guide to find them.

## Shader behavior

- Implement Metal interpolation and metadata-driven push-constant mapping without hardcoded backend conventions.
- Add a BEMX `surface.displacement` input that moves vertices, so water, cloth or terrain can ripple. The visibility mesh, shadow, material-evaluation prefix and BLAS stages all read the resident vertex streams, so evaluate the displacement once per frame in a compute pass that writes an instance-owned vertex range, the way skinning does, and point every stage at that range. Deferred from the water-material plan: the slate quarry's still pit doesn't need it.

## MaterialX conversion

- Reduce MaterialX scattering closures onto a BEMX `Surface`, so a `<surface>` node built from `oren_nayar_diffuse_bsdf`, `dielectric_bsdf`, `conductor_bsdf`, `layer` and `mix` converts instead of reporting an unsupported shading model. This is most of the MaterialX pbrlib test suite and the pbrlib-native way to write a surface.
- Add BEMX nodes for the MaterialX procedural and colour-conversion nodes the standard library defines with source code rather than node graphs, and map them in `materialx::bemx`: `noise2d`, `noise3d`, `fractal3d`, `cellnoise2d`, `worleynoise2d`, `flake2d`, `flake3d`, `hsvtorgb`, `rgbtohsv` and `blackbody`.
- Give platform input seats real handles. The window, gamepad, and action-cancel paths record every input with `SeatHandle::stub()` (`crates/byte-engine/src/input/devices/gamepad.rs`, `crates/byte-engine/src/application/graphics/mod.rs`), so local multiplayer can't tell players apart.
- Cross-fade level-of-detail takeovers with a dither (Brucks 2018) instead of a hard switch; impostor takeovers switch hard today (`docs/reference/rendering/impostors.mdx`).

# P2 - BESL architecture

- Add explicit interpolation syntax and a generic texture/sampler resource model.
- Complete MSL lowering for all declared intrinsics and reconcile `fetch_u32`, `image_atomic_or`, and `image_load_u32`.
- Add 3D compute built-ins and address-space semantics.
- Add missing control flow, boolean and numeric types, typed textures, matrix shapes, and structured array support.
- Represent threadgroup size, matrix layout, function constants, and other MSL compile options in shader metadata.
- Analyze each BESL graph once with visited-node tracking and keyed binding deduplication, sharing results across generation, reflection, and opacity evaluation.
- Write GLSL/MSL directly into capacity-estimated output strings instead of creating repeated temporary formatted strings.
- Let two BESL modules declare the same struct or constant name, and the same function with the same parameter types. `check_unique_names` in `crates/besl/src/modules.rs` rejects them because backends emit every declaration by its bare name. Give each module declaration an emitted name built from its module path when it would collide, keeping the bare name for root declarations that reflection and engine bindings match by name, then drop the rule from the Modules section of `docs/reference/besl/language.mdx`.
- Fold the descriptors, push constant block, and tile targets a BESL shader declares itself into an implicit layer, so every set comes from a layer and `collect_set_nodes` in `crates/resource-management/src/shader/besl/evaluation/reflection.rs` orders only layers. Today they form the shader's own set, last.
- Number a BESL layer's bindings implicitly, in declaration order, once the GLSL and HLSL backends emit a set or space per layout (see the Vulkan and DX12 per-layout sets item). `binding` numbers stay explicit and unique across a shader's layers only because those backends emit one flat set.
- Give the engine's shaders signatures where several share a parameter list. The migrated shaders list their layers in `main`'s parameters; the material evaluation and hit shaders, which the generator builds, are the first candidates (`MATERIAL_EVALUATION_LAYERS` in `crates/byte-engine/src/rendering/pipelines/visibility/materials/shader_generator.rs`).
- Add `pub` visibility to BESL modules. Every module declaration is reachable by path today, so a module can't keep helpers private.

# P3 - Tests and tooling

- Add one smoke rendering path per supported backend to CI.
- Test rendering a frame with no elements.
- Fix or replace the ignored Vulkan WSI tests in `crates/ghi/tests/rendering.rs`.
- Add targeted GHI backend tests or fakes for device, context, resource, and command lifecycle behavior.
- Add focused window tests, including macOS keyboard consumption, cursor visibility, and confinement.
- Test that glTF and FBX URI resolution stays inside the asset root, including absolute paths and `..` segments.
- Extend BETP and raw-datagram fuzzing past canonical packets. The current targets do not cover the UDP adapters, a lost challenge response, or two clients on one socket.
- Add UI tests for sampled colors, remaining layout behavior, primitive styles, and non-box bounds.
- Bring third_person under message-driven gameplay tests, as isometric is (`docs/reference/gameplay-testing.mdx`). Split its tick into one step function that both the tick and tests call, and give its gameplay state headless constructors, so a test makes a world, attaches the NPC and player behaviors, publishes the situation, and pumps without a window.
- Turn buggy's controls into messages, so a test drives the vehicle by sending them instead of through an input device, then test its handling under the gameplay test rules.

- Color mesh thumbnails by material. `ThumbnailRequest::Mesh` draws every primitive in one gray (`crates/resource-management/src/processing/thumbnail/gpu.rs`); use each primitive's material base color, then update the Mesh shading row of the Thumbnails section in `docs/reference/assets.mdx`.
- Run the GPU thumbnail tests on Vulkan and DX12. The mesh thumbnail's GLSL and HLSL shaders in `crates/resource-management/src/processing/thumbnail/gpu.rs` were only compiled and run through Metal.

# P3 - Conditional optimizations

- Avoid formatted shader-stage strings while hashing shader descriptors if shader-cache profiling identifies meaningful churn.
- Evaluate BEMX `displacement` inline where vertices are read once dense foliage runs out of geometry vertex capacity. The displacement pass (`crates/byte-engine/src/rendering/pipelines/visibility/displacement.rs`) gives every displaced instance its own copy of its finest level's vertices, so a field of grass costs vertices times instances. Inline evaluation, as Unreal's World Position Offset does, needs no copy: per-material arms in the five mesh shaders, in the attribute reconstruction of material evaluation, velocity, and the hit shaders, and the previous frame's time for velocity. See "Vertices move in a pre-pass, like skinning" in `docs/develop/rendering/visibility/displacement.mdx`. Deferred when displacement was added; measure capacity on the isometric RTS's foliage first.

# P2 - Architecture and module cohesion

- Give the remaining shared state one owner. Clippy bans `Arc`, `Rc`, `Cell`, `RefCell`, `OnceCell`, `OnceLock`, `LazyLock`, `LazyCell` and `UnsafeCell` (`clippy.toml`), and every module that used them when the ban started carries `#![expect(clippy::disallowed_types, reason = "Not given one owner yet; ...")]`; `rg 'Not given one owner yet'` lists them. The largest are the message bus and its listeners and channels, the inspector, pipeline compilation, the loading lanes and upload staging, the GPU worker, the UI layout engine and fonts, the editor's `Rc` callbacks, and the benches' `LazyLock` fixtures. Move each module's state into its owner, lend borrows or handles, and delete the module's `expect`.
- Move the entity handle counter into its owner. `COUNTER` in `crates/byte-engine/src/core/factory.rs` is a process-wide static that `Handle::new` and `Handle::run` take identities from, because no single owner creates every factory and message-backed component. Give the world, or whatever creates them, the counter and hand identities out through `&mut`. Gameplay tests need this to compare two runs in one process by handle: today they compare by content (`docs/reference/gameplay-testing.mdx#repeated-runs`), and an exact replay of a recorded session needs the same handles too.

## Visibility rendering

- Give `PipelineManager` the shape render passes have: a scene feature that holds what every sink shares and builds one pass per sink, which borrows the feature, as `RenderFeature` and `RenderPass<F>` do (`crates/byte-engine/src/rendering/render_pass/mod.rs`). Today each manager keeps its sinks' state inside itself. Deferred from the render feature split; see [render features and passes](/docs/develop/rendering/render-features).

- Split `rendering/pipelines/visibility/mod.rs` into focused modules for bindings, limits, GPU data layouts, and visibility, shadow, and material shader sources.
- Split `rendering/pipelines/visibility/render_pass.rs` so visibility, shadow, material-count, material-offset, pixel-mapping, GTAO, and material-evaluation passes each own their resources, preparation logic, and tests.
- Split the visibility resource manager into request/completion protocol, worker lifecycle, resource loading, texture upload, pipeline compilation, and reusable resource-state modules.
- Move visibility production definitions and imports before test modules so tests remain the final section of each source module.
- Replace high-argument visibility pipeline and render-pass construction with operation-specific configuration and resource structs.

## Application and input

- Move input trigger and evaluation documentation beside the implementation that owns those rules.

## Assets and resource processing

- Split glTF importing into document loading, mesh extraction, material generation, image loading, and URI resolution modules.
- Introduce a focused glTF import context to replace repeated long parameter lists without creating a generic dependency bag.
- Split image processing into source-format conversion, mip-chain generation, BC compression, and image-layout modules.
- Keep processor tests beside the conversion or compression module they verify.
- Separate mesh source models and normalization from final mesh stream packing in `mesh_processor`.
- Lock only the vertices that mesh primitives share when simplifying detail levels. `lods.lock_borders` locks every open border, which also stops open sheets from simplifying; finding the shared ones needs a pass over all primitives before `MeshProcessorSession` packs the first.
- Let authored detail levels change material, so a Megascans plant's last file, a billboard card with its own `Billboard` material, can be its coarsest level. `lods.authored` ends the chain at a file whose materials differ, because a primitive has one material for every level.
- Weld positions before simplifying detail levels, or use meshopt's `Permissive` option, for meshes whose vertices are split per face. Every vertex of such a mesh is an attribute seam, so `simplify_levels` stalls at once and the mesh keeps full detail only; `Suzanne.gltf` in the model viewer is one.
- Weigh UVs in detail level simplification without letting tiling UVs inflate the stored error. `simplify_levels` passes normals only, so a level can stretch a texture across a flat region and still report no error.

## BESL and shader generation

- Move generic AST traversal and shader emission helpers from resource management into the BESL crate.
- Keep resource management responsible for compiled shader resources, platform compilation, and persistence rather than language-level emission.
- Split the MSL backend into type/expression emission, bindings, raster stages, compute stages, and mesh stages.
- Apply the same shared emitter structure to GLSL and HLSL so backend differences remain explicit and duplicated formatting logic is removed.

## Graphics hardware interface

- Define and enforce Vulkan instance/device/context/factory ownership so contexts and detached resources cannot outlive their native parents. Rendering tests currently keep the primary device alive explicitly; replace this caller-enforced lifetime with a solid ownership model.

- Split each large backend context implementation into resources, descriptors, pipelines, synchronization, transfers, and acceleration-structure modules while keeping the public context type in `context/mod.rs`.
- Move GHI handles, resource descriptions, and behavioral traits into their existing domain modules instead of declaring most contracts in `graphics_hardware_interface.rs`.
- Reduce `graphics_hardware_interface.rs` to compatibility re-exports or remove it after callers migrate to domain modules.
- Honor the swapchain present interval (`Context::set_present_interval`) natively on Vulkan and DX12. Both currently sleep in `pace_present` before acquisition, which is not phase-locked to vblank and can alternate between one and three refresh periods when the slot lands near a boundary. Use `VK_EXT_present_timing` (or `VK_GOOGLE_display_timing`) on Vulkan and a waitable swapchain with `SetMaximumFrameLatency` on DX12, the way Metal uses `presentAfterMinimumDuration`. Verify with `--max-frame-rate=30` on a 60 Hz display: deltas should sit at 33.3 ms as they do on Metal.
- Drive Metal presentation with `CAMetalDisplayLink` (macOS 14+). It hands out the drawable together with a `targetPresentationTimestamp` per frame, so the swapchain acquisition can report the time the frame will be shown instead of only the time the previous one was, and it replaces the manual `presentAfterMinimumDuration` cap with `preferredFrameRateRange` (which also matters on ProMotion displays) and `preferredFrameLatency`. Keep the engine's pull loop: run the link on a dedicated run-loop thread, hand each update over a channel, and let `acquire_swapchain_image` block on that channel instead of `nextDrawable`. Fall back to `nextDrawable` on older systems. `NSView.displayLink(target:selector:)` is the lighter alternative if only the timing is wanted.

## Cross-cutting layout

- Keep every `#[cfg(test)] mod tests` at the end of its production module.
- Split production files once they contain multiple independently testable responsibilities, rather than using line count alone.
- Prefer operation-specific context structs for cohesive long argument lists; do not replace them with broad service-locator-style bags.
- Keep tests in the new owning submodules instead of retaining large centralized test sections.
- Avoid creating additional crates until module-level splits show a stable dependency boundary that needs independent compilation or ownership.
- Prioritize the visibility pipeline refactor first because it combines the greatest file size, dependency breadth, duplicated shader contracts, and constructor complexity.

## Levels (deferred)

`.level` files and `gameplay::Spawner` (`crates/byte-engine/src/gameplay/level.rs`) place a flat list of entities. Left out of the first version:

- Let the designer choose which level new entities are saved in. The first level spawned takes them all.
- Move a placed prefab as one object in the editor, and save the move. Only the prefab's own entities can be selected, and moving one of them isn't saved. A personal prefab has the same gap: once the editor closed and opened again, it can't be switched to shared or deleted as a whole.
- Save edits to levels that merge placements or are cut into cells, whose entities don't match their file's one to one. The bake would have to store each entity's position in the file.
- Notice a level file that was reordered outside the editor before saving into it. Only the entity count is compared.
- Per-entity overrides of a prefab instance's payloads. Parameters cover the authored contract today; an override would name a prefab entity by id and replace one kind's payload.
- Respawn prefab instances when their prefab rebakes in debug builds, as for levels below.
- Let the inspector list a prefab's parameters with their defaults, so an editor can show them.
- Place world-space payloads other than `transform` with their spawn: `navigation_area` extents, `merged` mesh placements, and anything else that holds world positions ignores a prefab's placement today.
- Light the prefabs a level places when baking its lightmap. `collect_level` spawns the level alone, so a level with instances fails the lightmap bake.
- Engine kinds the sandbox's prefabs need, such as an animator and a navigation agent, so `third_person`'s NPC can move to a `.prefab`.
- Respawn a level when its resource rebakes in debug builds. `ResourceManager::resource_updates` reports the level's ID; deleting the root and spawning again is correct but loses runtime state.
- Spawn levels larger than the message pool across ticks. A spawn publishes one message per entity and per component in one call; past `messages.capacity` the publisher waits for listeners that run later on the same thread.
- Warn when a spawned kind has no listener. A kind no system follows is published and dropped silently; channels can't report how many listeners they have.
- Give level entities identities that survive across processes, from their file ids, so a server and its clients agree on placed entities without replicating handles.
- Import a level from a glTF or FBX scene's nodes. The glTF handler flattens a whole scene into one mesh resource.
- Let the inspector spawn kinds and list them with their payload shapes, as a base for an editor.
- Add triangle-mesh and heightfield colliders, so a `body` can collide as level geometry that no set of convex pieces follows well. A `body` takes baked convex hull sets today (docs/reference/assets/hulls.mdx).
- Generate multi-piece hull sets from a mesh: a `hulls.<set> = decompose` sidecar value beside `convex` (`crates/resource-management/src/asset/hull.rs`, `GeneratedHull`), with a published convex decomposition such as CoACD or V-HACD and its own constants. Concave shapes need hand-modeled hull nodes today.
- Bake hull sets from USD: `guide`-purpose mesh prims named `hull.<set>`, stored as `<layer>#hulls/<set>` in the stage's space. The stage walk drops `guide` prims today (`crates/resource-management/src/asset/handler/implementations/models/usd/stage.rs`), and a level baked from a stage places no bodies to name a hull.
- Give navigation footprints from hull sets: let a `navigation_area` name a hull set and project its pieces onto the ground plane as walkable or obstacle polygons, with clearance from a parameter instead of hand-inflated rectangles (`crates/byte-engine/src/gameplay/pathfinding/navigation.rs`).
- Give a hull set a tree over its pieces. `Placement::near_parts` tests the bounding balls of every pair of parts (`crates/byte-engine/src/simulation/physics/dynabit/body.rs`), which is fine for tens of pieces and not for a level-sized set.
- Remove internal edges between the pieces of a hull set. Every hull's edges are rounded by its margin (`MARGIN`, 2 cm, in `crates/byte-engine/src/simulation/physics/convex_hull.rs`), so two flush pieces leave a shallow groove: a body that lands on the seam gets one contact per piece, tilted about 4 degrees either way, and the solver doesn't balance them in its iterations. In the sandbox's `hulls` scene a sphere dropped on a tile seam leaves sideways at 8% of its impact speed; one that rolls over a seam or rests on it is fine. Use internal-edge removal across the pieces, as Jolt's enhanced internal edge removal does for compound shapes, in `hull_set_contacts` (`crates/byte-engine/src/simulation/physics/dynabit/body.rs`), and measure the narrow phase before and after.
- Convert `third_person`'s arena walls in the sandbox to hull sets as a worked example. The sandbox's `hulls` app is the test scene for hull sets.
- Share one `Arc<str>` per distinct mesh ID within a spawn. The `mesh` kind allocates its ID twice per entity, about 40 ns of the 47 ns a mesh costs to spawn.

## Editor resource explorer (deferred)

Cmd+E explores the game's resources: material graphs open on the canvas and textures show in a preview panel. Left out:

- Preview a mesh from Cmd+E. Render images, isolated scenes (`GraphicsApplication::create_scene`), and GPU images in UI `image` elements now exist; what's left is the preview itself: stage the mesh in its own scene, orbit its camera, and show the render image in the explorer. Deferred on 2026-11-16.
- Preview baked textures in builds without sources. Baked images are BC7; decoding needs the BC7 decoder in `resources/mips/bc7.rs` and a way to read a resource's binary streams through the inspector.
- Import files from outside the assets folder, such as by dragging one from Finder onto the editor. The palette lists only what's already in the folder. Deferred on 2026-12-21.

## Editor keyboard transforms (deferred)

- Scale the selection with the keyboard, as G moves it and R rotates it. Blender uses S, which flies the editor camera backward, so it needs a key or a way for both to share it. The user is deciding. Deferred on 2026-12-26.

## Editor levels (deferred)

- Load the level the palette's New level command creates, in place of the running one, so the editor edits it. The command only writes an empty `.level` source today.
- Name a new level as it's created. Today it's `untitled.level`, numbered when taken.

## Clipboard (deferred)

`ghi::platform::window::App::set_clipboard_text` puts text on the clipboard on macOS and Windows only; the editor's Alt-click on a material name uses it. Deferred on 2026-11-17:

- Wayland: offer a `wl_data_source` with `text/plain;charset=utf-8` through `wl_data_device::set_selection` with the last input serial, and write the text to each `send` request's descriptor from the event loop while it owns the selection.

## Ownership cleanup (deferred)

- Replace the process-wide `COUNTER` in `crates/byte-engine/src/core/factory.rs` with an id counter owned by the world or message bus and passed to the factories. Deferred on request during the Rc/Arc and globals cleanup.

## GPU counters (deferred)

- Measure pipeline statistics on Vulkan. `CounterKind::PipelineStatistics`, `Context::counter_statistics`, and `supports_pipeline_statistics` exist, and DX12 fills them (`crates/ghi/src/backends/dx12/context/counters.rs`); Vulkan reports `false` and `None`. It needs the `pipelineStatisticsQuery` feature, and `meshShaderQueries` for the mesh counts, one query slot per span through `Counters::begin_statistics`, with begin and end in the same command buffer and inside the same render pass instance or both outside it. Metal 4 counter heaps hold only timestamps, so Metal always reports `None`.
- Let counters record in detached recordings (loader contexts, the resource-management GPU worker). Timing counters are frame-only because slots are owned per frame sequence; detached recordings would need per-recording slot pages released on synchronizer completion, like texture readbacks.
- Grow the counter slot pool instead of capping a frame at 512 counters, if a frame ever needs more.

## OS dialogs (deferred)

- Route dialogs from byte-engine: let UI and gameplay code request an OS dialog and receive its `ghi::platform::window::DialogResult`. The renderer owns `ghi::platform::window::App` today, so nothing outside it can call `App::open_dialog`.
- Attach Linux portal dialogs to their parent window: export the toplevel with `zxdg_exporter_v2` and pass `wayland:<handle>` as the portal's parent window. Today they open on their own.
- Offer message boxes on Linux, which has no portal for them; `App::open_dialog` returns `DialogError::Unsupported` there.
- Compile and run the Wayland portal backend (`crates/ghi/src/platform/window/os/wayland/dialogs.rs`) on Linux: it was written on the Mac and never compiled.

## Subsurface scattering (deferred)

- Bake local thickness offline so meshes get transmission through ears and nostrils without an authored map: cast rays inward from each vertex or texel at mesh bake, or bake inverted ambient occlusion (Barré-Brisebois and Bouchard, GDC 2011), and expose it to BEMX graphs as a `thickness` source. Deferred on 2026-11-13 in favor of the authored `thickness` input.
- Convert MaterialX `standard_surface` subsurface inputs to BEMX: `subsurface_radius × subsurface_scale` to `subsurface_radius`, gated by `subsurface` weight. `docs/reference/assets/materialx.mdx` still lists them as not converted.
- Dispatch the subsurface pass only over subsurface pixels, through the material pixel lists or tiles marked during material evaluation, instead of over the whole screen, and skip it in frames that draw no subsurface material.
- Shade subsurface materials in surfel and probe GI hits; `material_hit_body` only reads albedo and emission.

## Temporal antialiasing (deferred)

- Raise the reactive mask from particles: their generated draw pipelines write only `main` and `depth`, so particles reproject with the surface behind them. Add a `Reactive` attachment with max blending to the particle draw bake, writing `min(α, 0.9)`.
- Let a material override its reactive value, as FSR does, such as 1 for sparks and UV-scrolling surfaces, through a BEMX output that transparent evaluation writes instead of `min(α, 0.9)`.
- Add FSR 3.1 (FidelityFX SDK) as a `ghi::upscaler` backend for Vulkan and DX12, and an `fsr` technique of the `taa` pass. Vulkan: record it like `blit_image_to_image` in `vulkan/command_buffer/recording.rs` (consume the inputs and output, record the SDK call, consume the post-state), then reset `bound_pipeline`, `descriptor_heaps_bound`, and `descriptor_bindings_dirty`. DX12: move the images into layouts compatible with legacy resource states before the call, update `image_states` to what the SDK leaves, and rebind the descriptor heaps, root signature, and pipeline (`dx12/context/transfers/synchronization.rs`). Deferred on 2026-11-20 so MetalFX shipped first.
- Add DLSS (through NVIDIA Streamline) and XeSS behind the same `ghi::upscaler` interface, picked by GPU vendor on Vulkan and DX12.
- Dynamic resolution: allocate render-extent targets at the largest scale and vary `ghi::upscaler::Inputs::content_extent` per frame from a GPU-time budget. Every pass before the upscaler would then have to render into a viewport of its targets.
- Skinned instances posed for the first time, and instances that reuse a freed slot, read stale previous positions or a stale previous model for one frame. Mark those instances so the velocity stage treats them as standing still.
- Try k-DOP history clipping (Ikkala et al., 2024) if AABB variance clipping still lets ghosts through.

## Virtual shadow maps (deferred)

- Sample the virtual shadow map for transparent receivers and the fog march; both get no sun shadow under `virtual` today. Fog and transparent receivers also need pages marked, or a fallback to the nearest coarser level that holds one.
- Mark pages from every sink's receivers, not only the first sink's, so a second camera's shadows don't depend on what the first one sees.
- Free pages under skinned instances every frame they receive a pose; today a pose leaves the pages drawn with an earlier one.
- Alpha-test masked casters in the page draw; they cast as if opaque.
- Report a metric per page pass inside `stage.virtual-shadow-maps`.
- Read the penumbra filter's texels in 4 × 4 blocks with gathers when a block lies inside one page, as the cascades do; the resolve fetches each texel through its page (about 3 ms against 1.4 ms for cascades in the quarry, debug build).
- Cut the page draw's fixed cost: 1.5 ms in the quarry with a still camera, nearly all the task stage testing every instance against 16 levels. Skip levels with no dirty page, or raise `MAX_TASK_VIEWS` to 16 so one dispatch covers every level.
- Shadow more than one directional light, with page table layers per light.
- Quantize the sun direction that shadows use: a slowly turning sun frees every page each frame, as in the chapter.
- Cone and point lights on the page pool, using the thesis's mip chains.
- Detail levels finer than the camera's for the page draw; each level already draws the coarsest level its texels show, from the camera's level down.

## UI fit sizing (deferred)

- Minimum and maximum constraints on a fit axis, such as `Sizing::fit().max(..)`, so a menu stops growing and scrolls.
- Move editor panels, menus, and toolbars from pixel sizes to `Sizing::fit()`, and animate their resizes through `logical_size_change`.
- A fused wait for `Watch` changes, so a component can `select!` over a watch and a size change without `.fuse()`.

## UI memory footprint (deferred)

Deferred on 2026-11-19 from a UI CPU and GPU memory report.

- Shrink `UiPrimitive` (`src/ui/render_pass/data.rs`) from 112 bytes: move the gradient axis and end color into a table and pack the kind and mask slot into one `u32` (80 bytes), or store both colors as adjacent FP16 vectors (96 bytes). Keep positions and curve coordinates in f32. Changes the BESL layout in `assets/rendering/ui/layouts/ui.besl`; check visual precision. Lowering the buffer's capacity may be a cheaper first step.
- Write slug glyphs straight into painter order instead of staging them in `UiTextGeometry` and copying them in `geometry.rs`.
- Store each distinct inherited clip mask once in the layout engine's visual state and carry 32-bit indices, keeping mask identity across incremental updates (160 to 72 bytes per tree slot).
- Patch retained damage footprints in place on incremental renders when membership and indices are stable, instead of resizing and refilling the scratch array (`layout/engine.rs`).

## UI linear-light blending (deferred)

- Blend the UI layer in linear light instead of display values. A half-covered edge pixel now lands midway in display values, which gives off less than half the light, so antialiased curves look dimmer than straight runs on whole pixels. The editor's selected-row outline shows it: its corners give off about 10 percent less light than its straight parts, though their coverage is right. Every translucent color shifts, so retune the editor's glass, tints, hairlines, and shadows (`crates/byte-engine/src/editor/kit/theme.rs`), check text weight, and compare before and after screenshots. Don't correct the coverage of strokes alone: the shader doesn't know what lies behind a pixel, so a correction that suits a light line on a dark panel is wrong for a dark hairline.

## Set layout sharing (deferred)

Deferred on 2026-11-24 from the review of surviving `Arc`s.

- `SetLayout` holds `Arc<SetInterface>` (`crates/byte-engine/src/rendering/shaders/set_layout.rs`). `SetLayout::merged` deep-clones the whole interface, layout name and every binding name, only to OR the `used` mask when two stages share a layout. Options discussed: split `used` out of the shared schema (`SetLayout { schema: Arc<LayoutSchema>, used: u64, layout }`, merging allocates nothing, the schema Arc survives with a comment), or a set-layout table with ids. Decide with the user, then give any surviving Arc its AGENTS.md comment.

## UI materials (deferred)

Deferred on 2026-11-21 from the first UI material, the editor's graph grid.

- `time` in the UI domain: carry the frame clock to material fills, and redraw an element whose material reads it every frame.
- `image` in the UI domain: bind a UI material's `Texture2D` parameters to the UI pass's `textures` slots.
- `screenposition` in the UI domain: the fragment stage has the laid-out pixel but not the turned screen position.
- Paint with a `.bema` variant, not only a root material, so a variant's values are the element's defaults.
- Materials on strokes, curves, and paths, which today are skipped with a warning.
- Move the animation graph's clip binding out of `AnimationGraph` and into the `AnimationPool` that makes the clips resident, keyed by graph ID. The graph then holds only its definition, and the player reads bindings from the pool it already samples, which breaks the graph-to-player tangle that `.deslop-please.allow` keeps (`binding.rs` holds the `impl AnimationGraph` that binds).
- Split the bake-facing services out of `AssetManager` (trace, settings, storage, image processor, program generators and transform, interceptor, BESL builtins, shader compiler) into one struct the manager owns and `BakeContext` borrows, so a bake no longer names the manager. A bake that hosts a nested manager still ties back through `ResourceManager`; that tangle stays allowed until nested bakes take a separate host.

## Impostor self-shadowing (deferred)

- Remove the dark dashes impostor canopies show in sunlight. Every surface map is clean; only sun visibility darkens them, and it comes from the impostor shadowing itself in two ways. The frame blend in `sources/impostor.rs` (`IMPOSTOR_FRAME_SOURCE`) takes one parallax step per frame, so where a frame's depth changes fast the reconstructed surface is stair-stepped, with steps a frame texel wide. And the camera blends the three frames nearest its direction while the shadow pass blends the three nearest the sun's, so the canopy the camera sees is not the one the shadow map holds. Where the camera's surface lies behind the sun's, the shadow-map test shadows the canopy with itself; the contact-shadow march in `sun-visibility.besl` hits the depth steps next to the pixel. Confirmed in a scratch scene of 216 trees forced to impostors: forcing sun visibility to 1 removes the dashes; impostor casting off leaves them (contact shadows); casting and contact shadows both off removes them; a 2048 atlas halves their size against a 1024 one. Two candidate fixes, undecided: (1) replace the single step with a relief-mapping search per frame, linear steps then a binary refinement (Policarpo, Oliveira, Comba, "Real-Time Relief Mapping on Arbitrary Polygonal Surfaces", I3D 2005), so every view reconstructs the baked surface and both shadow methods agree, at more fetches per pixel; spec it in `docs/reference/rendering/impostors.mdx` first. (2) Engine design: skip contact shadows on impostor pixels and bias impostor receivers by the impostor's parallax error; cheaper, but it hides the mismatch.

## Editor kit (deferred)

Deferred on 2026-12-16 while moving the editor onto its kit of primitive components (`crates/byte-engine/src/editor/kit`), to analyze what makes them hard to componentize.

- Move the toast stack (`editor/shell/toasts.rs` over `editor/views/toasts.rs`) into the kit. Its model, `Toasts`, lives in `Shell`, and every card reads and writes it as it changes: its placement, whether the pointer holds the stack open, its measured height, and its dismissal. The stack also looks up its badges in the editor's icon registry, which is `Shell` state too. A generic stack would need accessor functions into the application context, one to read and one to write, because a component can't own state the application writes into, and the UI context offers no way to hand a component a model of its own.

## Parallax (deferred)

Deferred on 2026-12-18 while adding the BEMX `parallax` node.

- Silhouette parallax, which clips the outline and writes depth. Agreed direction: a `parallaxdepth` node that shares the `parallax` march and returns the hit's depth, or -1 where the ray leaves the relief; a graph masks with it through `opacity`, so the masked coverage shaders discard the misses. It needs the tangent frame and view (the light's in shadow passes) in `CoverageStage`; curvature quadrics after Oliveira and Policarpo, "An Efficient Representation for Surface Details" (2005), to bend the ray, with the coefficients taken per triangle from its vertex normals (engine design; the paper fits them per vertex); a `depth_offset` surface input in meters, which needs the triangle's texture density; and a conservative depth output in BESL. Depth is reversed, so relief only lowers it and the output is the `less` form. Evaluation marches again; measure that against rebuilding the hit from the written depth. Extruded prisms were turned down for their triangle count and grown bounds.
- Tatarchuk's approximate soft self-shadows, and her fade to the flat coordinate by mip level, which would skip the march far away.

## Vector fields (deferred)

Deferred on 2026-12-19 while adding application-driven vector fields (`crates/byte-engine/src/rendering/fields`).

- Destroy a deleted field's image. `Fields::remove` frees the slot, but the GHI destroys no image yet, so the image stays allocated.
- Scope field names by scene. Names are global: every scene and sink reads the same field under a name.
- Let an update shader read other fields. Its set holds `update`, `previous`, and `field` only; binding the `Fields` layer beside it needs the pass to take a second set.
- Field formats other than RGBA16F, such as a two-component format for 2D flow.
- Hand `Fields` to post-scene passes. Only `PipelineManager::prepare` receives it; `RenderPass::prepare` and `RenderPassBuilder` don't.
- A renderer-level test of `Fields::prepare` (clear, upload, and update dispatch order) against a GHI device.
- Compile the 3D storage image path on Vulkan and DirectX 12; only Metal has run it.

## Standalone editor builds (deferred)

Deferred on 2026-12-30 while packaging a standalone portable editor application (`sandbox/scene_editor`).

- Gate live asset management (`AssetManager`, `ResourceManager::hosted`, `ThumbnailAssetHandler`, asset import, and `.level` saving) behind an explicit Cargo feature instead of `#[cfg(debug_assertions)]`. Today a fast editor bundle (`[profile.editor]` inheriting `release` with `debug-assertions = true`) keeps debug assertions and integer overflow checks live across the dependency graph on designer machines, and `crates/ghi/src/backends/dx12/device.rs` keeps DRED auto-breadcrumbs enabled whenever `cfg!(debug_assertions)` is set even if `render.debug = false`.
- Suppress or defer the harmless frame-0 `UI font 'editor-values' isn't loaded, so its text uses the default font` warning while `editor::install`'s fonts are still loading asynchronously on the loading thread (`crates/byte-engine/src/editor/kit/theme.rs`).

## Billboard imports (deferred)

- Add billboard support for Megascans assets. Match billboard textures to their billboard geometry and keep them separate from the mesh material.

## Project-specific base materials (deferred)

- Let a project choose its own base material for imported mesh variants. Keep the engine-provided universal material as the default.
