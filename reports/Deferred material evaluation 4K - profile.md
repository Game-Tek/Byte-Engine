# Deferred material evaluation at 4K: hardware profile

Extends [Deferred material evaluation 4K.md](Deferred%20material%20evaluation%204K.md) on Apple M4 (Mac mini), release builds (`viewer-branch-release`), 3840 × 2036 native resolution (`scale = 1.0`, no MetalFX), debug views off. No engine code was modified.

## 1. Real GPU phase times (Metal System Trace, `xctrace`)

### Sponza (`sponza.level`, Surfel GI, uninstrumented: `--render.ghi.features.counters=false --render.debug.labels=true`)

Two interleaved rounds (6 captures, 3 s each, GPU in `Maximum` performance state >99 % of every trace; ~49–50 complete Render command buffers per trace). Every run is listed in execution order (`deferred → uber → pipelines → pipelines → uber → deferred`):

| run | mode | vis early V+F | depth pyr + cull | slot `[6]` (cull + prepass) | shadow V+F | pre-mat compute `[10]` | deferred pass F `[11]` | post-mat compute `[12]` | merged compute `[9]` | Render CB sum |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r1 | `deferred` | 0.479 ms | 1.138 ms | 0.602 ms | 0.355 ms | 14.368 ms | **8.190 ms** | 0.483 ms | — | 26.637 ms |
| r1 | `uber` | 0.476 ms | 1.133 ms | 0.600 ms | 0.424 ms | — | — | — | **21.290 ms** | 24.926 ms |
| r1 | `pipelines` | 0.478 ms | 1.131 ms | **1.669 ms** | 0.352 ms | — | — | — | **20.949 ms** | 25.556 ms |
| r2 | `pipelines` | 0.477 ms | 1.133 ms | **1.671 ms** | 0.424 ms | — | — | — | **20.969 ms** | 25.660 ms |
| r2 | `uber` | 0.482 ms | 1.135 ms | 0.600 ms | 0.430 ms | — | — | — | **21.234 ms** | 24.859 ms |
| r2 | `deferred` | 0.478 ms | 1.135 ms | 0.602 ms | 0.427 ms | 14.328 ms | **8.184 ms** | 0.484 ms | — | 26.671 ms |

*Note: `deferred`'s vertex stage (`0.020 / 0.019 ms`, 3 fullscreen triangles) overlaps completely with shadow raster `[8]`. `Render CB sum` excludes the async `Present Resolve` compute buffer (`~0.60 ms`, executed on a separate command buffer). Control passes agree to within `0.006 ms` across all 6 runs.*

Derived real unoverlapped GPU cost of each material-evaluation phase on Sponza (using `deferred`'s isolated non-material compute baseline `14.348 + 0.484 = 14.832 ms`):

| mode | material prepasses | opaque evaluation (real GPU) | total material phase | vs `uber` | runtime spills/frame (`graphics-compiler-spill-events`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `uber` | 0.00 ms | **6.43 ms** (`6.46 / 6.40`) | **6.43 ms** | baseline | +1 × `64 B` (`material-evaluation-opaque.uber`) |
| `pipelines` | **1.07 ms** (`1.07 / 1.07`) | **6.13 ms** (`6.12 / 6.14`) | **7.20 ms** | +0.77 ms | +1 × `64 B`, +1 × `32 B`, +1 × `16 B` |
| `deferred` | 0.00 ms | **8.19 ms** (`8.19 / 8.18`) | **8.19 ms** | **+1.76 ms (+27.3 %)** | +1 × `80 B` (`material-lighting.uber`), `0 B` surface |

Inside `deferred`'s `8.19 ms` render pass (`gpudebug` per-draw cost attribution from §2, where `Deferred Surface` is **44.6 %** and `Deferred Lighting` is **55.4 %** of the pass):

- **Deferred surface draw(s):** ~**3.65 ms** (44.6 % of the pass; 13.52 % of frame in SSGI `gpudebug` replay).
- **Deferred lighting draw:** ~**4.54 ms** (55.4 % of the pass; 16.82 % of frame in SSGI `gpudebug` replay).

Because Apple M4 is a tile-based deferred renderer (32 × 32 tiles) and both draws live inside one render pass (`re3`), `Deferred Surface` (`24.21–35.76 ms`) and `Deferred Lighting` (`24.23–35.77 ms`) interleave per tile across GPU cores rather than running as sequential full-screen passes.

---

## 2. Occupancy and hardware limiters (`gpudebug`, SSGI mode)

One warmed-up 4K frame each captured with `MTL_CAPTURE_ENABLED=1` + `gpucapture` on `viewer-branch-release` with `--render.gi.technique=ssgi --render.surfel-gi.enabled=false --render.debug-views.enabled=false --render.debug.labels=true`, then replayed and profiled headlessly with `gpudebug ... profile run --gpu-state high`.

### Per-draw / per-dispatch summary (high-state replay)

| pass / draw | active window | frame cost | dynamic insts | ALU insts | ALU inefficiency | static regs / spill / insts |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `uber` (`comp17`, `material-evaluation-opaque.uber`) | 23.18–32.82 ms (**9.64 ms**) | **23.07 %** | 1,222.9 M | 1,031.5 M | 13.95 % | 96 / 64 B / 5,303 |
| `deferred` (`re3` total, 32 × 32 tiles) | 24.21–35.77 ms (**11.56 ms**) | **30.34 %** | 1,301.1 M | 1,060.7 M | — | — |
| — `Deferred Surface` (`draw1` / `frag3`) | 24.21–35.76 ms (~5.15 ms) | **13.52 %** | 509.9 M | 412.6 M | 0.07 % | 61 / 0 B / 716 |
| — `Deferred Lighting` (`draw0` / `frag4`) | 24.23–35.77 ms (~6.41 ms) | **16.82 %** | 791.2 M | 648.1 M | **22.74 %** | 96 / 80 B / 3,886 |

*Full replay GPU frame: `34.68 ms` (`uber`) vs `37.78 ms` (`deferred`). `deferred` executes +6.4 % more dynamic instructions (`+78.2 M`) than `uber` for G-buffer packing/unpacking and duplicated depth/view reconstruction.*

### Hardware counters (apples-to-apples steady-state timeline + `re3` exact encoder counters)

| counter | `uber` compute (`25–32 ms` pure) | `deferred` `re3` (timeline `24.5–33 ms`) | `deferred` `re3` (exact encoder avg) | `deferred` worst L1 window (`30–33 ms`) | `Sun Visibility` control (`uber` / `deferred`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Occupancy Manager Target** | **34.87 %** | **30.69 %** | **30.68 %** | **21.66 %** | 33.9 % / 34.4 % |
| **Active Shader Occupancy** (`Kernel` / `FS`) | **30.56 %** | **25.07 %** (FS) | **28.30 %** (FS) | **20.01 %** (FS) | 33.9 % / 33.9 % |
| **L1 Eviction Rate** | **30.69** | **94.39** | **100.00** | **99.74** | 0.6 / 1.8 |
| **L1 Total Residency** | 67.50 % | 70.20 % | 58.54 % | 84.02 % | 38.5 % / 39.8 % |
| **L1 Register Residency** | **8.52 %** | **21.18 %** | **32.68 %** | 8.22 % | 9.8 % / 9.6 % |
| **L1 Imageblock Residency** (G-buffer tiles) | **0.00 %** | **27.11 %** | **22.62 %** | **23.49 %** | 0.0 % / 0.0 % |
| **L1 Buffer Residency** | **50.96 %** | **19.85 %** | **1.06 %** | 50.73 % | 13.5 % / 15.4 % |
| **Register L1 Read / Write Accesses** | 6.16 % / 7.67 % | 10.19 % / 13.16 % | **16.07 % / 19.39 %** | 3.50 % / 4.68 % | 8.4 % / 8.2 % |
| **Stack L1 Read / Write Accesses (spills)** | **1.23 % / 3.39 %** | **2.37 % / 6.83 %** | **2.15 % / 6.24 %** | **2.87 % / 8.39 %** | 4.1 % / 4.0 % |
| **Instruction Throughput Limiter** (util) | 37.56 % (15.09 %) | 45.37 % (16.34 %) | 54.38 % (18.84 %) | 34.63 % (13.50 %) | 57.3 % / 55.3 % |
| **F32 Limiter** (util) | 35.07 % (26.31 %) | 39.76 % (30.23 %) | 47.61 % (35.40 %) | 32.30 % (25.58 %) | 45.8 % / 43.9 % |
| **Texture Read Limiter** | 24.79 % | 21.50 % | 24.25 % | 20.26 % | 20.0 % / 19.2 % |
| **Texture Read Cache Limiter** | 30.59 % | 28.22 % | 31.20 % | 25.60 % | 26.0 % / 24.9 % |
| **Last Level Cache Limiter** | 20.26 % | 16.53 % | 18.64 % (54.2 % miss) | 16.71 % | 8.1 % / 8.8 % |
| **GPU Read / Write Bandwidth (GB/s)** | 36.85 / 29.60 | 26.16 / 21.44 | 21.10 / 15.46 | 32.98 / 27.88 | 10.5 / 11.7 |

Additional `re3` L1 bandwidth breakdown from `gpudebug`: register L1 read/write `130.4 / 157.3 GB/s`, stack spill L1 read/write `17.5 / 50.6 GB/s`, imageblock L1 read/write `30.4 / 30.4 GB/s` (7 attachments × 32 B/px = 32 KiB per 32 × 32 tile).

---

## 3. Lighting shader (`material-lighting.uber`) register ablation ranking

Intercepted `material-lighting.uber#shaders/1afa54fbecf800ad.msl` via `viewer-beld --dry-run --intercept '*.msl'`, compiled ablated scratch copies with `xcrun -sdk macosx metal -std=metal4.1 -x metal -include-pch <prelude>`, and measured with `pipeline_statistics --tile-formats rgba8srgb,r32u,rg11b10f,r32u,r32f,rgba16f,rgba8`. Baseline recompilation matches the baked metallib identically (`96` temp regs, `96` constant-phase regs, `80 B` spilled, `3,886` instructions, `17` spills / `51` reloads in regalloc remarks).

### Single-region and combination ablations

| variant | temp regs | const-phase regs | spilled | insts | Δ insts | tex reads | dev loads | spills / reloads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **baseline (`material-lighting.uber`)** | **96** | 96 | **80 B** | 3,886 | 0 | 52 | 35 | 17 / 51 |
| `-indirect_diffuse` (`sample_screen_space_indirect_diffuse`) | 96 | 89 | 80 B | 3,335 | −551 | 42 | 35 | 17 / 47 |
| `-ssr` (`trace_screen_space_reflection`) | 96 | 92 | 80 B | 3,449 | −437 | 43 | 34 | 20 / 68 |
| `-ssr` + `-indirect_diffuse` | 96 | 69 | 80 B | 2,863 | −1,023 | 33 | 34 | 16 / 42 |
| `-sun_loop` (directional lights) | 96 | 96 | 80 B | 3,633 | −253 | 51 | 27 | 16 / 55 |
| `-point_shadow` only (`sample_point_shadow`) | 96 | 96 | 80 B | 2,759 | −1,127 | 42 | 32 | 18 / 39 |
| `-cone_shadow` only (`sample_cone_shadow`) | 96 | 96 | 64 B | 3,386 | −500 | 36 | 28 | 13 / 36 |
| `-ies` (`sample_ies_profile`) | 96 | 96 | 80 B | 3,771 | −115 | 51 | 31 | 20 / 44 |
| `-spec_occ_bent` (bent normal + cone spec occ) | 96 | 96 | 80 B | 3,777 | −109 | 51 | 35 | 16 / 52 |
| `-env_ibl` (environment diffuse + specular) | 96 | 93 | 64 B | 3,694 | −192 | 48 | 35 | 12 / 52 |
| `-translucency_sss` | 96 | 94 | 48 B | 3,672 | −214 | 52 | 35 | 10 / 25 |
| `-ao_combine` (`ao.read` + `traced_light_occlusion`) | 96 | 96 | 80 B | 3,890 | +4 | 51 | 35 | 18 / 68 |
| `[[noinline]]` on `sample_point_shadow` & `sample_cone_shadow` | 96 | 96 | 80 B | 3,886 | 0 | 52 | 35 | 17 / 51 |
| `sink_pos_deriv` (recompute `dP/dx, dP/dy` inside local shadow `if`) | 96 | 96 | 144 B | 3,958 | +72 | 52 | 35 | 47 / 164 |
| **`-point_cone_shadows` (remove BOTH point & cone shadows)** | **69** | 96 | **0 B** | **2,527** | **−1,359** | 27 | 32 | **0 / 0** |
| **`-local_lights` (remove entire local-light loop)** | **62** | 92 | **0 B** | **1,776** | **−2,110** | 25 | 10 | **0 / 0** |
| `-local_lights` + `-ssr` | 61 | 87 | 0 B | 1,332 | −2,554 | 16 | 9 | 0 / 0 |
| `-local_lights` + `-indirect_diffuse` | 59 | 91 | 0 B | 1,218 | −2,668 | 15 | 10 | 0 / 0 |
| `-point_cone_shadows` + `-ssr` | 70 | 90 | 0 B | 1,667 | −2,219 | 17 | 21 | 0 / 0 |
| `-point_cone_shadows` + `-indirect_diffuse` | 68 | 89 | 0 B | 1,559 | −2,327 | 16 | 22 | 0 / 0 |
| `-local_lights` + `-ssr` + `-indirect_diffuse` | **55** | 60 | **0 B** | 670 | −3,216 | 6 | 7 | 0 / 0 |
| `-local_lights` + `-ssr` + `-indirect_diffuse` + `-sun_loop` | **37** | 57 | **0 B** | 465 | −3,421 | 5 | 1 | 0 / 0 |

### Standalone register footprint of each region (with only G-buffer unpack + `lit_map.write`)

| isolated region | temp regs | const-phase regs | spilled | insts | spills / reloads |
| --- | ---: | ---: | ---: | ---: | ---: |
| **1. Local-light loop (both shadows)** | **96** | 47 | **32 B** | 2,298 | 4 / 51 |
| — **Point shadow filter alone** (`sample_point_shadow`) | **96** | 47 | **16 B** | 1,811 | 6 / 21 |
| — **Cone shadow filter alone** (`sample_cone_shadow`) | **96** | 47 | **32 B** | 1,139 | 4 / 30 |
| — Local-light loop *without* shadows (clusters + IES + GGX) | 56 | 45 | 0 B | 555 | 0 / 0 |
| **2. Indirect-diffuse upsample** (`sample_screen_space_indirect_diffuse`) | **55** | 69 | 0 B | 824 | 0 / 0 |
| **3. Screen-space reflections** (`trace_screen_space_reflection`) | **48** | 87 | 0 B | 595 | 0 / 0 |
| **4. Directional sun loop** | **47** | 40 | 0 B | 398 | 0 / 0 |
| **5. G-buffer unpack + world pos only** | **22** | 30 | 0 B | 126 | 0 / 0 |

### Register-heavy region ranking

1. **Local-light shadow filters (`sample_point_shadow` + `sample_cone_shadow`) — the sole regions pinning `material-lighting.uber` to the 96-register cap.** Each shadow filter hits 96 registers and spills *even when compiled alone*. Extracting **both** drops the lighting shader immediately from **96 regs / 80 B spill → 69 regs / 0 B spill** (`−1,359` instructions); extracting the entire clustered local-light loop drops it to **62 regs / 0 B spill** (`−2,110` instructions).
2. **Indirect-diffuse upsample (`sample_screen_space_indirect_diffuse`)** — 55 regs standalone (`−551` insts). Removing it (even together with SSR) leaves the shader pinned at 96 regs / 80 B spill while local shadows remain.
3. **Screen-space reflections (`trace_screen_space_reflection`)** — 48 regs standalone (`−437` insts).
4. **Directional sun loop** — 47 regs standalone (`−253` insts).
5. **Environment IBL (`−192` insts), translucency/subsurface (`−214` insts), bent-normal specular occlusion (`−109` insts), IES (`−115` insts).**

---

## 4. Quarry 4K (`quarry-bench.level`)

Camera `125.126,5.225,-5.564`, look `0.8295,-0.2521,0.4984`, EV100 `12.5`, 3840 × 2036 native (`scale = 1.0`). All three stores (`deferred`, `uber`, `pipelines`) were APFS-cloned from the existing Quarry store and brought to identical `debug-views=false` shaders via `viewer-beld`. Zero runs hit `MTL4CommandQueueErrorTimeout`.

### Interleaved GPU frame metrics (`--render.ghi.features.counters=true`, 2 rounds = 6 runs)

| run | mode | ticks | GPU frame p50 | `stage.material-evaluation` | `stage.material-prepasses` | `stage.visibility-early` | `stage.screen-space` | `stage.shadow-maps` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r1 | `deferred` | 267 | **52.308 ms** | 6.531 ms | 0.000 ms | 11.191 ms | 15.855 ms | 2.805 ms |
| r1 | `uber` | 273 | **51.334 ms** | 5.831 ms | 0.000 ms | 11.214 ms | 15.483 ms | 2.802 ms |
| r1 | `pipelines` | 268 | **52.335 ms** | 4.800 ms | 1.139 ms | 11.190 ms | 15.536 ms | 2.797 ms |
| r2 | `pipelines` | 266 | **52.340 ms** | 4.801 ms | 1.138 ms | 11.264 ms | 15.574 ms | 2.801 ms |
| r2 | `uber` | 270 | **51.728 ms** | 5.880 ms | 0.000 ms | 11.349 ms | 15.671 ms | 2.773 ms |
| r2 | `deferred` | 267 | 51.682 ms\* | 6.540 ms | 0.000 ms | 11.219 ms | 15.610 ms | **0.698 ms\*** |

*\*In `r2 deferred`, `stage.shadow-maps` ran at `0.698 ms` instead of `2.805 ms` (fewer updated cascades/different shadow cache hit); `stage.material-evaluation` was unchanged (`6.540` vs `6.531 ms`).*

### Quarry Metal System Trace (`xctrace`, 3 s, uninstrumented)

| trace | mode | GPU state | vis early V+F | slot `[6]` (cull + prepass) | pre-mat compute `[10]` | deferred pass F `[11]` | post-mat compute `[12]` | merged compute `[9]` | post-sky compute | derived material phase |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q_deferred`\* | `deferred` | 51 % Max / 49 % Med | 11.635 ms | 0.642 ms | 16.120 ms | 6.715 ms (p10 6.614) | 1.493 ms | — | 8.231 ms | *(throttled — re-run below)* |
| **`q_deferred2`** | `deferred` | **99.5 % Max** | 11.293 ms | 0.601 ms | 15.805 ms | **6.617 ms** | 1.422 ms | — | 7.805 ms | **6.62 ms** (+0.94 ms vs `uber`) |
| **`q_uber`** | `uber` | **99.4 % Max** | 11.398 ms | 0.600 ms | — | — | — | **22.904 ms** | 7.855 ms | **5.68 ms** (baseline) |
| **`q_pipelines`** | `pipelines` | **99.3 % Max** | 11.325 ms | **1.745 ms** | — | — | — | **21.876 ms** | 8.606 ms | **5.79 ms** (4.65 + 1.15 prepass) |

*\*`q_deferred` dipped to `Medium` GPU state mid-trace; `q_deferred2` was re-recorded cleanly in `Maximum` state matching `q_uber` and `q_pipelines` (control slots `[1]`, `[3]`, `[4]` match within `0.007 ms`). Quarry shows the exact same ordering as Sponza: `uber` is fastest overall (`51.3–51.7 ms`, material phase `5.68 ms`), `pipelines` is second (`52.34 ms`, `4.65 + 1.15 = 5.79 ms` + `+0.75 ms` in post-sky compute), and `deferred` is slowest in opaque shading (`6.62 ms`, `+0.94 ms` / `+16.6 %` over `uber`).*

---

## Conclusion

**The working hypothesis is confirmed — and hardware counters reveal two additional compounding penalties specific to Apple M4's tile architecture:**

1. **Occupancy did not improve — it got worse.** `Occupancy Manager Target` dropped from **34.9 %** (`uber` compute) to **30.7 %** (`deferred` render pass, dipping to **21.7 %** during peak L1 contention); active shader occupancy dropped from **30.6 %** (`Kernel`) to **28.3 %** (`FS`, `25.1 %` steady-state timeline).
2. **Spills actually got worse even on zero-local-light scenes.** `material-lighting.uber` sits at the 96-register cap and spills **80 B** (vs `uber`'s 64 B), nearly doubling runtime stack L1 traffic (`6.24–6.83 %` writes / `50.6 GB/s`, `2.15–2.37 %` reads / `17.5 GB/s`, vs `3.39 %` / `1.23 %` in `uber`). Both `sponza.level` and `quarry-bench.level` have **zero local lights**, yet `sample_point_shadow` and `sample_cone_shadow` inside the untaken `if (light_count > directional_light_count)` branch force the register allocator to spill live values **before** the branch and reload them **after** it on every pixel.
3. **The 7-attachment (32 B/px = 32 KiB/tile) G-buffer collides with registers in M4's unified L1.** Under Apple M4 Dynamic Caching, tile imageblocks, register overflow, stack spills, and buffer L1 share the same on-chip SRAM. Holding `22.6–27.1 %` of L1 for the transient G-buffer (`l1_imageblock_residency`) alongside `21.2–32.7 %` for lighting registers (`l1_register_residency`) pins **`l1_eviction_rate` at 94–100** (vs `30.7` in `uber`) and collapses `l1_buffer_residency` (`1.06 %` encoder avg vs `50.96 %` in `uber`), pushing `last_level_cache_miss_rate` to `54.2 %`.
4. **The surface pass is not cheap.** `Deferred Surface` accounts for **44.6 % of the deferred render pass** (`13.52 %` of frame cost, ~`3.65 ms` on Sponza Surfel GI) against **55.4 %** for `Deferred Lighting` (`16.82 %`, ~`4.54 ms`). Even though the surface shader compiles to 61 regs / 0 B spill / 716 insts, running inside the same tiled render pass forces it to share the throttled 30.7 % occupancy ceiling, the 23–27 % imageblock L1 footprint, and 60.7 GB/s of tile read/write traffic while executing `+78 M` extra dynamic instructions for G-buffer pack/unpack and position reconstruction.
5. **The penalty reproduces on a multi-material scene.** On Quarry 4K, `deferred` is still **+0.94 ms (+16.6 %)** slower than `uber` in opaque shading (`6.62 ms` vs `5.68 ms`) and **+0.82 ms** slower than `pipelines` total (`5.79 ms`). Across both Sponza and Quarry, **`uber` compute is currently the fastest mode**.

---

## Recommendations (for your decision)

1. **Extract local-light shading (or point/cone shadows) out of `material-lighting.uber` — highest-leverage experiment if keeping `deferred`:**
   - Local-light shadows (`sample_point_shadow` + `sample_cone_shadow`) are the **only** regions keeping `material-lighting.uber` at 96 registers. Moving the clustered local-light loop into a second lighting draw (which is **completely skipped on zero-local-light frames** like Sponza and Quarry, and runs only over lit pixels/tiles when local lights exist) drops the primary lighting shader from **96 regs / 80 B spill → 62 regs / 0 B spill** (`−2,110` insts, eliminating the `50.6 GB/s` stack spill traffic and prologue/epilogue spill overhead).
   - *Caution:* Even at 62 regs, `deferred` still pays `Deferred Surface` (`~3.65 ms`), the 32 B/px G-buffer's `23–27 %` L1 imageblock residency, and G-buffer pack/unpack overhead. It needs an A/B after extracting local lights to test whether higher occupancy (likely ~55–65 %) overcomes the ~`1.76 ms` deficit against `uber` (which would *also* benefit from the same local-light split!).
2. **Shrink the transient G-buffer footprint below 32 B/px if pursuing `deferred`:**
   - Currently 7 attachments = **32 B/px** (`rgba8srgb` 4 + `r32u` 4 + `rg11b10f` 4 + `r32u` 4 + `r32f` 4 + `rgba16f` 8 + `rgba8` 4), eating `23–27 %` of unified L1 per 32 × 32 tile.
   - Dropping `surface_depth` (4 B — lighting can read the visibility depth texture already in L2/cache, or reconstruct from depth buffer) and packing `surface_indirect` (currently `rgba16f` = **8 B**, a quarter of the entire G-buffer, holding only a 2-component octahedral base normal when not lightmapped!) into `rg16f` or `r32u` cuts tile memory from **32 B/px → 20–24 B/px** (`−25 to −37 %` imageblock L1 pressure).
3. **Evaluate keeping `uber` compute as the default and applying the local-light split to `uber` instead:**
   - `uber` compute already beats `pipelines` on both Sponza (`−0.77 ms` material phase, `−0.8 ms` frame) and Quarry (`−0.8 to −1.0 ms` frame) with **0 % imageblock L1 residency**, **no G-buffer pack/unpack**, and **no extra pass**.
   - Before investing more engineering into `deferred` (two-pass lighting + narrower G-buffer), testing whether extracting local lights (or compiling a zero-local-light specialization / separate local-light compute pass) lifts `uber` compute out of its own 96-reg / 64 B spill cap is a lower-risk path that avoids the TBDR imageblock-vs-register L1 conflict altogether.
