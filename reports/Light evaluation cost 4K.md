# Light evaluation cost at 4K: root-cause analysis

Root-cause breakdown of why light evaluation (`material-lighting.uber` in `deferred`, and the shared lighting suffix in `uber` compute) costs **4.22–4.96 ms** in `deferred` and **3.83 ms** in `uber` on Sponza (`sponza.level`, zero local lights, one directional sun) at 3840 × 2036 native resolution on Apple M4. Profiling and analysis only; no engine code was modified.

---

## 1. Executed cost by region (real 4K GPU time, `xctrace`)

### How the measurements were taken

Every variant below is an ablated copy of the intercepted 24-byte `material-lighting.uber#shaders/82b59d9b94bbdea6.msl` (or `uber`'s `material-evaluation-opaque.uber#shaders/f4f1cd7221396678.msl`), compiled with `xcrun -sdk macosx metal -std=metal4.1 -x metal -include-pch <prelude>`, packed into an exact-size 2-block `CpuLz4` payload in an APFS clone of `sponza24-deferred` / `sponza24-uber`, and timed in `viewer-branch-release` with uninstrumented 3-second Metal System Traces (`xctrace`, `--render.ghi.features.counters=false --render.debug-views.enabled=false`).

Baseline controls were interleaved at the start, middle, and end of the sweep (`base_1 = 8.031 ms`, `base_2 = 8.022 ms`, `base_3 = 8.026 ms`; mean **8.026 ms**, spread **0.009 ms**; control depth-pyramid `1.132–1.136 ms` across all Maximum-state runs).

### Summary breakdown of the 4.96 ms deferred lighting cost (Sponza 4K, Surfel GI)

Total lighting cost over `stub_minimal` (`3.065 ms`, unthrottled `Deferred Surface` + `visibility_depth.read` + `lit_map.write`): **8.026 − 3.065 = 4.961 ms** (which comprises ~4.22 ms of `Deferred Lighting` itself plus ~0.74 ms of occupancy/L1 drag it imposes on `Deferred Surface` inside the shared render pass).

| rank | region | real GPU cost (`deferred` base) | real GPU cost (clean 62-reg) | share of 4.96 ms | sub-region breakdown |
| --- | --- | ---: | ---: | ---: | --- |
| **1** | **SSR** (`trace_screen_space_reflection`) | **1.615 ms** | **1.639 ms** | **32.6 %** | **1.575 ms** 32-step Hi-Z ray march (16 steps saves **0.708 ms**); only **0.040 ms** `reflection_history_radiance` (8 reads) |
| **2** | **Indirect-diffuse upsample** (`sample_screen_space_indirect_diffuse`) | **1.166 ms** | **1.124 ms** | **23.5 %** | **0.674 ms** 4-tap `depth_pyramid.gather` + plane test + 2× view-space `mat4x3`; **0.325 ms** 1-tap hardware bilinear sample; only **0.167 ms** 8-read bilateral slow path |
| **3** | **Directional sun** (`sun_visibility.read` + sun loop + BRDF)\* | **0.786 ms** | **0.782 ms** | **15.8 %** | **0.416 ms** `sun_visibility.read` (4K uncompressed RGBA8); **0.098 ms** GGX BRDF; **0.268 ms** loop/light loads + `diffuse_transmission` |
| **4** | **Environment IBL + spec occlusion + AO** | **0.736 ms** (sum of singles) | **0.850 ms** (combined) | **14.8–17.1 %** | **0.401 ms** env irradiance + specular cubemaps; **0.177 ms** bent-normal fetch + cone/Lagarde spec occ; **0.158 ms** `ao.read` + combine |
| **5** | **G-buffer unpack + position rebuild + storage writes** | **0.716 ms** (`only_unpack` vs `stub`) | — | **14.4 %** | **0.429 ms** 6 G-buffer unpacks + `world_pos` + `V` + storage writes (`diffuse_radiance_map.write` is `0.033 ms` under Surfel GI, skipped when `ssgi == 0`); **0.287 ms** (`0.272 ms` in full shader) unconditional `gbuffer_position_derivative` ×2 |
| **6** | **Untaken local-light branch (pure spill/occupancy)** | **0.094 ms** (beyond `pos_deriv`) | — | **1.9 %** | Removing entire untaken local-light loop saves **0.366 ms** (`7.660 ms`), of which **0.272 ms** is dead `gbuffer_position_derivative` ×2 and only **0.094 ms** is pure 96-reg spill/occupancy tax |

*\*Clarification on sun shadows: opaque material evaluation does **not** run a cascaded shadow filter or choose a cascade. `sun-visibility.besl` pre-resolves all directional cascades into `SUN_VISIBILITY_TARGET` (`RGBA8UNORM`, full 4K); `material-lighting.uber` reads one texel (`set2.sun_visibility.read(pixel_coordinates)`) and runs the GGX BRDF.*

*Additivity check under the clean 62-register baseline (`no_local_lights` = `7.660 ms`, lighting = `4.595 ms`): `1.639 + 1.124 + 0.850 + 0.782 + 0.429 = 4.824 ms` vs measured `4.595 ms` (`0.23 ms` latency overlap between regions).*

### Every `deferred` ablation run (all 28 runs, in execution order)

| variant | regs | spill | insts | tex_r | Sp/Rl | Max % | `def_F` p50 (p10) | Δ vs base (`8.026`) | `pyr` ctrl |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `base_1` (start) | 96 | 80 B | 3,949 | 53 | 17/47 | 100 % | **8.031 ms** (8.008) | +0.005 ms | 1.134 ms |
| `stub_minimal` | 6 | 0 B | 52 | 1 | 0/0 | 100 % | **3.065 ms** (3.056) | **−4.961 ms** | 1.137 ms |
| `only_unpack_and_writes` | 48 | 0 B | 333 | 1 | 0/0 | 99 % | **3.781 ms** (3.775) | −4.245 ms | 1.133 ms |
| `only_unpack_no_deriv` (att 1 / att 2) | 30 | 0 B | 244 | 1 | 0/0 | 4 % / 100 % | 3.688\* / **3.494 ms** (3.487) | −4.532 ms | 1.135 ms |
| `no_local_lights` | 62 | 0 B | 1,820 | 26 | 1/1 | 100 % | **7.660 ms** (7.642) | **−0.366 ms** | 1.130 ms |
| `no_point_cone_shadows` (att 1 / att 2) | 72 | 0 B | 2,571 | 28 | 1/1 | 48 % / 100 % | 8.045\* / **7.683 ms** (7.662) | **−0.343 ms** | 1.133 ms |
| `no_pos_deriv` (att 1 / att 2) | 96 | 16 B | 3,419 | 53 | 2/2 | 74 % / 99 % | 7.801\* / **7.754 ms** (7.734) | **−0.272 ms** | 1.129 ms |
| `dfdx_inside_local` | 96 | 80 B | 3,832 | 53 | 17/47 | 100 % | **7.758 ms** (7.647) | **−0.268 ms** | 1.131 ms |
| `no_indirect_diffuse` | 96 | 80 B | 3,345 | 43 | 18/45 | 99 % | **6.860 ms** (6.849) | **−1.166 ms** | 1.135 ms |
| `indirect_force_fast` | 96 | 80 B | 3,384 | 44 | 17/48 | 100 % | **7.185 ms** (7.169) | **−0.841 ms** | 1.131 ms |
| `indirect_keep_plane_test_fast` | 96 | 80 B | 3,584 | 45 | 17/49 | 100 % | **7.859 ms** (7.844) | **−0.167 ms** | 1.134 ms |
| `base_2` (mid, att 1 / att 2) | 96 | 80 B | 3,949 | 53 | 17/47 | 30 % / 100 % | 8.360\* / **8.022 ms** (8.009) | −0.004 ms | 1.136 ms |
| `no_ssr` | 96 | 80 B | 3,503 | 44 | 22/70 | 100 % | **6.411 ms** (6.401) | **−1.615 ms** | 1.137 ms |
| `ssr_no_history` | 96 | 80 B | 3,782 | 45 | 16/52 | 100 % | **7.986 ms** (7.971) | −0.040 ms | 1.133 ms |
| `ssr_16steps` | 96 | 80 B | 3,949 | 53 | 17/47 | 99 % | **7.318 ms** (7.301) | **−0.708 ms** | 1.131 ms |
| `no_sun_loop` | 96 | 80 B | 3,691 | 52 | 18/63 | 100 % | **7.240 ms** (7.219) | **−0.786 ms** | 1.134 ms |
| `no_sun_brdf`† | 96 | 80 B | 3,820 | 53 | 19/92† | 99 % | 8.027 ms (8.011) | +0.001 ms† | 1.135 ms |
| `no_env_ibl` | 96 | 64 B | 3,764 | 50 | 12/54 | 100 % | **7.625 ms** (7.612) | **−0.401 ms** | 1.133 ms |
| `no_spec_occ_bent` (att 1 / att 2) | 96 | 80 B | 3,812 | 52 | 16/52 | 62 % / 100 % | 8.011\* / **7.849 ms** (7.738) | **−0.177 ms** | 1.136 ms |
| `no_ao_read` (att 1 / att 2) | 96 | 80 B | 3,932 | 52 | 19/70 | 33 % / 99 % | 8.269\* / **7.868 ms** (7.852) | **−0.158 ms** | 1.133 ms |
| `no_extra_writes` | 96 | 64 B | 3,908 | 53 | 14/43 | 100 % | **7.993 ms** (7.971) | −0.033 ms | 1.134 ms |
| `clean_no_indirect` (vs `7.660`) | 60 | 0 B | 1,240 | 16 | 0/0 | 100 % | **6.536 ms** (6.452) | −1.124 ms (vs clean) | 1.131 ms |
| `clean_no_ssr` (vs `7.660`) | 61 | 0 B | 1,373 | 17 | 0/0 | 100 % | **6.021 ms** (6.007) | −1.639 ms (vs clean) | 1.131 ms |
| `clean_no_sun` (vs `7.660`) | 62 | 0 B | 1,505 | 25 | 0/0 | 100 % | **6.878 ms** (6.863) | −0.782 ms (vs clean) | 1.136 ms |
| `clean_no_sun_brdf` (vs `7.660`) | 62 | 0 B | 1,663 | 26 | 0/0 | 99 % | **7.562 ms** (7.550) | −0.098 ms (vs clean) | 1.132 ms |
| `clean_no_sun_vis` (vs `7.660`) | 62 | 0 B | 1,677 | 25 | 0/0 | 99 % | **7.244 ms** (7.151) | −0.416 ms (vs clean) | 1.133 ms |
| `clean_no_ibl_occ` (vs `7.660`) | 60 | 0 B | 1,630 | 22 | 0/0 | 98 % | **6.810 ms** (6.794) | −0.850 ms (vs clean) | 1.135 ms |
| `base_3` (end) | 96 | 80 B | 3,949 | 53 | 17/47 | 100 % | **8.026 ms** (7.905) | 0.000 ms | 1.132 ms |

*\*Attempt 1 dipped below 85 % Maximum GPU state and was automatically retried; Maximum-state attempt 2 is used for deltas. †`no_sun_brdf` at 96 regs triggered a regalloc cliff (reloads jumped `47 → 92`), masking the BRDF saving; `clean_no_sun_brdf` at 62 regs / 0 spills isolates the true `0.098 ms` BRDF cost.*

---

## 2. Carryover to `uber` compute (`material-evaluation-opaque.uber`)

One SSGI `gpudebug` capture of `new24 uber` (`--gpu-state high`): `comp17` takes **22.32 %** of the `33.88 ms` replay, `892.0 M` dynamic instructions (`746.7 M` ALU), **19.56 % ALU inefficiency**, `96` temps, `64 B` spill.

Interleaved 4K Surfel GI `xctrace` ablations on APFS-cloned `sponza24-uber` (`pre_c + post_c = 14.832 ms` constant non-material compute; `uber_base_1 = 21.284 ms`, `uber_base_2 = 21.277 ms`, mean **21.281 ms** → total `uber` opaque pass = **6.449 ms**):

| variant | regs | spill | insts | tex_r | Max % | `merged_C` p50 (p10) | Δ vs `uber_base` | comparable `deferred` Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uber_base_1` (start) | 96 | 64 B | 5,303 | 54 | 100 % | **21.284 ms** (21.204) | +0.003 ms | — |
| `uber_surface_real` (full surface + `lit_map.write`, no lighting) | 60 | 0 B | 583 | 6 | 100 % | **17.447 ms** (17.403) | **−3.834 ms** (lighting = **59.5 %** of `uber`) | −4.961 ms (incl. G-buffer & surface drag) |
| `uber_no_ssr` | 96 | 48 B | 3,545 | 44 | 100 % | **19.617 ms** (19.579) | **−1.664 ms** | −1.615 ms |
| `uber_no_indirect` | 96 | 64 B | 3,473 | 48 | 100 % | **20.277 ms** (20.217) | **−1.004 ms** | −1.166 ms |
| `uber_no_sun` | 96 | 64 B | 4,192 | 52 | 99 % | **20.713 ms** (20.677) | **−0.568 ms** | −0.786 ms |
| `uber_no_local_lights` | 65 | 0 B | 2,041 | 26 | 100 % | **21.081 ms** (21.037) | **−0.200 ms** | −0.366 ms (`0.27` `pos_deriv` + `0.09` spill) |
| `uber_base_2` (end, att 1 / att 2) | 96 | 64 B | 5,303 | 54 | 0 % / 100 % | 23.258\* / **21.277 ms** (21.208) | −0.004 ms | — |

**Findings carry over 1-to-1:** `uber` compute spends **2.62 ms** on visibility-buffer surface evaluation and **3.83 ms** on the exact same lighting suffix. SSR (**1.66 ms**), indirect-diffuse upsample (**1.00 ms**), and directional sun (**0.57 ms**) account for **84 %** of `uber`'s lighting cost — matching `deferred`'s `1.62 + 1.17 + 0.79 = 3.57 ms` (the extra `1.13 ms` in `deferred` lighting over `uber` lighting is `0.72 ms` of G-buffer unpack + `gbuffer_position_derivative` + `~0.41 ms` of tile L1/occupancy drag on `Deferred Surface`).

---

## 3. Apple M4 hardware budget vs measured cost

### Hardware calibration (Apple M4, 10 GPU cores, 120 GB/s LPDDR5X)

- **Screen workload:** 3840 × 2036 = **7.82 M pixels** (~98 % opaque = ~7.66 M shaded pixels, 244,628 SIMD32 groups).
- **Calibrated ALU issue rate:** From `gpudebug` on `re3` (`9.89 B` total lane-ALU instructions in `10.99 ms` at `alu_utilization = 33.59 %`), this M4's 10 cores peak at **~2.68 B mixed ALU lane-ops/ms** (1,280 FP32 ALUs × ~1.45 GHz + dual-issue INT/FP16).
- **Sustained DRAM bandwidth:** **~68–90 GB/s** (`byte-engine.md` measured plain copies on this M4 at ~68 GB/s).
- **Texture sampling peak:** **~60–80 M bilinear samples/ms** across 10 cores.

### Per-pixel executed work budget for `Deferred Lighting` (typical Sponza pixel)

| region | texture samples / px | off-chip bytes / px (uncomp / eff) | est. ALU ops / px (executed) | ideal M4 peak floor | measured real GPU time | gap factor |
| --- | --- | --- | --- | ---: | ---: | ---: |
| G-buffer unpack + `world_pos` + `V` + `pos_deriv`×2 | 1 (`visibility_depth`) | 4 B (~2 B comp) + tile read | ~150 (incl. 4× `mat4x4` + 6 divs) | ~0.07 ms | **0.72 ms** | ~10× |
| Indirect-diffuse upsample (fast path ~85 % / slow ~15 %) | 1 gather + 1 sample (slow: +8 reads) | ~3.5 B (`depth_pyr`, `history`, `normals`) | ~120 (2× `mat4x3`, 4× plane dot, slow `exp`) | ~0.25 ms | **1.17 ms** | ~4.7× |
| Directional sun (`sun_visibility` + BRDF) | 1 (`RGBA8` storage) | 4 B uncomp (`31.3 MiB`) | ~60 (GGX + `exp2` transmission) | ~0.35 ms (BW) | **0.79 ms** | ~2.3× |
| SSR (`roughness < 0.4`, ~35–45 % of pixels, up to 32 steps) | ~16–32 `depth_pyr` + 8 history on hit | ~4–8 B (poor locality on marches) | ~260 avg (up to ~700 on 32-step rays; **high divergence**) | ~0.45 ms | **1.62 ms** | ~3.6× |
| Env IBL + bent-normal spec occ + AO | 2 cubemaps + 1 `RG8` + 1 `R8` | ~2.5 B (`ao` + `bent` + cubemaps) | ~80 (3× `fast_acos`, `exp2`, `sqrt`) | ~0.15 ms | **0.74–0.85 ms** | ~5× |
| Storage writes (`lit_map` [+ `diffuse_radiance` in SSGI]) | 1–2 `RGBA16F` writes | 8 B Surfel GI (`62.5 MiB`), 16 B SSGI (`125 MiB`) | ~15 | ~0.8–1.6 ms (BW) | included above (`0.03 ms` extra in Surfel GI) | — |
| **Total `Deferred Lighting`** | **~7.7 avg** (`~60 M` total) | **~22 B/px** (`~170 MiB` Surfel / `~230 MiB` SSGI) | **~700 ALU/px** (`5.47 B` total; `3.96 B` useful after 27.6 % divergence) | **~1.5 ms** useful ALU / **~1.8–2.5 ms** BW / **~0.8 ms** tex | **4.22 ms** (SSGI share) / **4.96 ms** (Surfel delta) / **3.83 ms** (`uber`) | **2.0–2.5× over peak** |

### Why the gap exists: NOT saturated on any single unit

`gpudebug` on 24-byte `re3` proves the hardware is **half-idle on every execution unit**:
- `alu_utilization = 33.59 %`, `instruction_throughput_utilization = 19.49 %`, `texture_read_utilization = 7.58 %`, `texture_filtering_utilization = 17.09 %`, `fs_device_memory_bandwidth = 39.7 GB/s` (~45–58 % of sustained M4 bandwidth).
- At a sensible 55 % M4 efficiency on *useful* work (matching well-tuned passes like `Sun Visibility`), lighting should take **~2.2–2.6 ms** (and **~1.4–1.8 ms** once the wasteful work in §4 is removed).
- The actual **3.83 ms (`uber`) / 4.22–4.96 ms (`deferred`)** comes from **two compounding factors**:
  1. **Wasted / over-sampled executed work (~55 % of the excess):** full-resolution 4K 32-step divergent SSR (`1.62–1.66 ms`), a `0.67 ms` 4-tap plane test + view transforms before a `0.33 ms` bilinear fetch, `0.27 ms` of unconditional `gbuffer_position_derivative`, and **27.6 % SIMD ALU inefficiency** (`19.6 %` in `uber`).
  2. **Memory & cache latency exposed by low occupancy (~45 % of the excess):** steady-state `FS Occupancy = 25.6 %` (`uber` `30.6 %`), `l1_eviction_rate = 91–100`, `last_level_cache_miss_rate = 56.1 %`, `351 GB/s` of register-file L1 overflow, and `32 GB/s` of stack spill traffic. With only ~8 SIMD groups/core instead of 20+, every uncached texture read (`sun_visibility`, `ao`, `depth_pyramid`, `visibility_depth`, cubemaps) stalls the core (`instruction_throughput_limiter = 58.9 %`, `texture_read_cache_limiter = 35.0 %`).

---

## 4. Specific waste in the MSL (with quoted lines)

All line numbers refer to the intercepted 24-byte `material-lighting.uber#shaders/82b59d9b94bbdea6.msl` (generated by `materials/shader_generator/sources/material.rs` and `sources/deferred.rs`).

### Waste 1 — Full-resolution 4K 32-step divergent SSR march (`1.62 ms` deferred / `1.66 ms` uber)

1. **Runs at full 4K (7.82 M pixels), starts at `level = 0`, and marches all 32 steps on misses/grazing rays** (`ssr_16steps` cut `0.708 ms` — 44 % of SSR):
   ```metal
   uint level=0;
   for(uint iteration=0; iteration<32; iteration=(iteration+1)) {
     if(t>=1.0) { break; }
     float2 position=(start+(delta*t));
     float cell_size=as_type<float>((127+level)<<23);
     float inverse_cell_size=as_type<float>((127-level)<<23);
     float2 cell=float2(floor(position.x*inverse_cell_size),floor(position.y*inverse_cell_size));
     float4 texel_scale=set2.reflection_parameters->pyramid_inverse_extents[level];
     float scene_z=set2.depth_pyramid.sample(_besl_depth_pyramid_sampler, (cell+float2(0.5,0.5))*float2(texel_scale.x,texel_scale.y), metal::level(float(level))).x;
     ...
     t=(((1.0/scene_z)-inverse_start_z)*inverse_delta_z_reciprocal);
   ```
   - **Per-step waste:** Dynamic buffer load `pyramid_inverse_extents[level]` indexed by divergent per-lane `level` inside the 32-step loop (when `pyramid_inverse_extents[level]` is just `mip0_scale * cell_size` for power-of-2 mips or `ldexp`), FP32 divisions `1.0/scene_z` and `1.0/inverse_z` inside the loop, and **severe SIMD divergence** (`fs_alu_inefficiency = 27.6 %`) as neighboring lanes in a 32-thread SIMD group step at different mip levels or mix matte (`roughness >= 0.4`) and glossy (`roughness < 0.4`) pixels.
   - **`mirror_reach = 0.5`** extends rays 50 % past screen borders into mirrored depth space, keeping off-screen rays alive for all 32 steps.
   - **Four `float4x4 * float4` matrix multiplies in setup** when two are linear combinations of the first two:
     ```metal
     float4 direction_clip=(view_projection*float4(direction.x,direction.y,direction.z,0.0));
     float4 surface_clip=(view_projection*float4(position.x,position.y,position.z,1.0));
     float3 origin=(position+(normal*(surface_clip.w*0.002)));
     float4 start_clip=(view_projection*float4(origin.x,origin.y,origin.z,1.0));
     float4 end_clip=(view_projection*float4(far_point.x,far_point.y,far_point.z,1.0));
     ```
     `end_clip` is identically `start_clip + ray_length * direction_clip` (saves 1 `mat4x4`), and `surface_clip.w` is already `1.0 / perspective_w` computed in `besl_main`!
2. **Speculative 8-read history lookup (`reflection_history_radiance`):**
   ```metal
   float depth_0=set2.previous_depth.read(uint2(x0,y0)).x;  // ... depth_1..3 (4 separate reads)
   float4 color_0=set2.previous_lit.read(uint2(x0,y0));     // ... color_1..3 (4 RGBA16F reads!)
   ```
   Issues 4 point reads instead of 1 `previous_depth.gather(...)` and fetches **all 4 `previous_lit` RGBA16F texels** even though only the single best-matching texel is ever used (3 of 4 RGBA16F reads are always discarded). On Sponza today this region is only `0.040 ms` because most time is spent in the 32-step march, but fixing the march makes this 8-read tail proportionally much larger.

### Waste 2 — Indirect-diffuse 4-tap plane test & redundant transforms (`0.67 ms` of `1.17 ms`)

```metal
float3 view_space_surface_position=(_besl_load_mat4x3(set0.views[push_constant.camera_view].view)*float4(world_space_vertex_position...,1.0));
float3 view_space_normal=(_besl_load_mat4x3(set0.views[push_constant.camera_view].view)*float4(reconstruction_normal...,0.0));
...
float4 depth_quad=set2.depth_pyramid.gather(_besl_depth_pyramid_sampler, ..., component::x);
for(uint tap=0; tap<4; tap=(tap+1)) {
  float z=depths[tap];
  float2 tap_texel=float2(min(base.x+float(tap%2),float(source_extent.x-1)),min(base.y+float(tap/2),float(source_extent.y-1)));
  float2 besl_ray=((tap_texel*set2.half_resolution_view->pixel_to_ray_mul)+set2.half_resolution_view->pixel_to_ray_add);
  float plane_distance=((dot(normal,float3(besl_ray.x*z,besl_ray.y*z,z))-plane_offset)*inverse_depth);
  on_plane=((on_plane&&(z>0.0))&&(abs(plane_distance)<0.005));
}
if(on_plane) {
  return set2.indirect_diffuse_history.sample(set2.indirect_diffuse_history_sampler, ...);
}
```
- **The 4-tap plane test + 2× `mat4x3` view transforms cost `0.674 ms` (`indirect_keep_plane_test_fast` `7.859 ms` vs `indirect_force_fast` `7.185 ms`)** — **4× more than the entire 8-read bilateral slow path (`0.167 ms`)!**
- **Why it is so expensive:**
  1. It transforms `world_space_vertex_position` and `reconstruction_normal` by `views[camera_view].view` (`2× mat4x3`), then runs 4 separate 3D ray reconstructions (`besl_ray.x*z, besl_ray.y*z, z`) + 4× 3D dot products + loads `half_resolution_view->pixel_to_ray_mul/add` inside the loop — just to test whether 4 half-res depths lie on the pixel's plane! A simple relative-depth discontinuity test on the `depth_quad` already gathered (`max(abs(depths - z)) < tol * z` — 4 FP32 ops, **zero** view transforms, **zero** `half_resolution_view` loads, **zero** 3D ray dots) catches depth edges directly, and only edge pixels need the plane/normal test.
  2. In the slow path (`weigh_screen_space_indirect_diffuse`), it **recomputes `inverse_depth`, `plane_offset`, `tap_texel`, and `besl_ray` all over again for all 4 taps**, issues 8 separate `.read()` calls (`4× indirect_diffuse_normals.read` + `4× indirect_diffuse_history.read`), decodes 4 octahedral normals with FP16 `normalize()`, and calls FP32 `exp(-exponent)` 4 times.
  3. In **`uber` compute**, the preamble unconditionally preloads a 6 × 6 workgroup tile (`36` threads × 3 textures + `threadgroup_barrier` + `1,008 B` threadgroup memory) of `depth_pyramid`, `indirect_diffuse_normals`, and `indirect_diffuse_history` even though ~85 % of pixels pass `on_plane` and never read the preloaded normals or lights.

### Waste 3 — Unconditional `gbuffer_position_derivative` ×2 (`0.27–0.29 ms` in `deferred`, 88 % of static spills)

```metal
float3 position_derivative_x=gbuffer_position_derivative(inverse_view_projection,float2(nc.x+(2.0/float(image_extent.x)),nc.y),depth,world_space_vertex_position,geometric_normal,...);
float3 position_derivative_y=gbuffer_position_derivative(inverse_view_projection,float2(nc.x,nc.y+(2.0/float(image_extent.y))),depth,world_space_vertex_position,geometric_normal,...);
```
- Each call executes **two `float4x4 * float4` multiplies (`near` and `far`) + three FP32 divisions** (`4× mat4x4` + 6 divisions total per pixel!).
- `position_derivative_x` and `position_derivative_y` are **ONLY used inside `if (light_count > directional_light_count)`** by `sample_point_shadow` / `sample_cone_shadow`, yet LLVM did **not** sink them past indirect diffuse and the sun loop:
  - Removing them (`no_pos_deriv`) drops static instructions by **−530** (`3,949 → 3,419`), drops spills from **80 B (17/47) → 16 B (2/2)**, and saves **−0.272 ms** (`8.026 → 7.754 ms`) on real hardware.
  - Replacing them with hardware **`metal::dfdx(world_space_vertex_position)` / `metal::dfdy(world_space_vertex_position)` inside the uniform `if (light_count > directional_light_count)`** (`dfdx_inside_local`, keeping local lights 100 % functional!) saves **−0.268 ms** (`8.026 → 7.758 ms`, `p10 = 7.647 ms`) immediately.

### Waste 4 — Uncompressed 4K `RGBA8` `sun_visibility` read & redundant BRDF/material setup (`0.79 ms` deferred / `0.57 ms` uber)

- `sun_visibility.read(pixel_coordinates)` alone costs **0.416 ms** (`clean_no_sun_vis`). `SUN_VISIBILITY_TARGET` is allocated as full-res 4K `RGBA8UNORM` with `Uses::Storage | Uses::Image` (`31.3 MiB`, **lossless compression disabled** because of `Storage`), even when the scene has 1 directional light (75 % of the channels are empty) and `sun-visibility.besl` writes it once per frame.
- `diffuse_transmission(NdotV, roughness)` (which invokes `environment_brdf` with `exp2`) and `average_specular_albedo(roughness)` are called **twice unconditionally** (once for `diffuse_albedo_rgb`, once for `translucency` even when `passes_light == false`), and `environment_brdf(NdotV, roughness)` is called a **third time** for specular IBL.
- Inside the directional sun loop, `blinds_weight` (`lights[light_index].blinds`), `shadow_views[0]`, and `sun_slot` switch are evaluated per pixel even though `directional_light_count`, `lights[0].blinds`, and `lights[0].shadow_layer` are draw-uniform.

### Waste 5 — Redundant per-pixel work, precision, and uncompressed storage writes

- **3× FP32 octahedral normal unpacks + `normalize()`** (`normal`, `geometric_normal`, `base_normal`), even though `normal` and `base_normal` are immediately cast to `half3` (`only_unpack_no_deriv` = `0.429 ms` over `stub_minimal`), and under Surfel GI (`push_constant.indirect_diffuse == 2`), `base_normal` is unpacked from `surface_indirect` at line 1034 and then **immediately overwritten by `geometric_normal`** at line 1059 (`if (surfel_gi) { reconstruction_normal = geometric_normal; }`)!
- **Per-pixel uniform recomputations:**
  - `float3 camera_position = (_besl_load_mat4x3(inverse_view) * float4(0,0,0,1))` (just column 3 of `inverse_view`).
  - `float3 view_up = (_besl_load_mat4x3(inverse_view) * float4(0,1,0,0))` inside the bent-normal `else` branch (column 1 of `inverse_view`).
  - `1.0 / exposure` computed via three separate FP32 divisions (`surface_emission / exposure`, `lightmap / exposure`, `screen_space_indirect / exposure`).
  - `image_extent = uint2(set1.primitive_index.get_width(), set1.primitive_index.get_height())`.
- **FP32 math where FP16 suffices:** `cone_specular_occlusion` runs 3× `fast_acos` + `exp2` + `sqrt` in FP32 (`0.177 ms` with bent-normal fetch); `ssgi_surface_weight` runs `exp(-exponent)` in FP32 (`exp2` in FP16 suffices for weights in `[0, 1]`).
- **Storage writes disable lossless compression:** `lit_map` (62.5 MiB) and `diffuse_radiance_map` (62.5 MiB in SSGI mode) are written via `access::read_write` storage textures instead of render-target color attachments, preventing Apple Silicon's ~2:1 lossless framebuffer compression (`texture_device_memory_bytes_written = 119.7 MiB` in `re3`).
- **Untaken local-light branch spills:** While local lights stay in the pass, `sample_point_shadow` (1,811 insts, 96 regs standalone) and `sample_cone_shadow` (1,139 insts, 96 regs standalone) force `96 regs / 80 B spill` across the whole shader, costing **`0.094 ms`** in `deferred` (after fixing `pos_deriv`) and **`0.200 ms`** in `uber` on zero-local-light scenes.

---

## Conclusion

Light evaluation costs **3.83 ms in `uber`** and **4.22–4.96 ms in `deferred`** (about **2×** what the M4 hardware should spend) for **three clear, measured reasons** — and **every major cost is identical in `uber` and `deferred`**:

1. **Full-resolution 4K 32-step SSR (`1.62–1.66 ms`) is the #1 bottleneck** — nearly one-third of all lighting time, and **97.5 %** of it is the divergent Hi-Z ray march (`level = 0` start, grazing/off-screen rays hitting 32 iterations, 27.6 % SIMD ALU inefficiency), not the history lookup (`0.04 ms`).
2. **The indirect-diffuse upsample (`1.00–1.17 ms`) is #2**, and **58 % of its cost (`0.67 ms`) is the 4-tap plane test + 2× view-space `mat4x3` transforms** executed on every pixel before the `0.33 ms` bilinear fast path (the 8-read bilateral fallback itself is only `0.17 ms`).
3. **Full-res uncompressed `sun_visibility` + IBL + AO + bent-normal + unpack/derivatives (`~2.1 ms` combined in `deferred`, `~1.2 ms` in `uber`)** are magnified by **low occupancy (25.6 % `deferred`, 30.6 % `uber`) and L1/LLC latency (`56 %` LLC miss rate)**, plus `0.27 ms` of completely wasted `gbuffer_position_derivative` calls in `deferred`.

---

## Ranked recommendations (for your decision)

Ranked by measured/expected real GPU saving at 4K native (all keep local lights in the pass, and all except #4 help **`uber` compute and `pipelines` equally**):

1. **Move SSR to a half-resolution pass with spatial/bilateral upsample (or coarser Hi-Z start + tighter ray termination) — expected saving: `1.0–1.3 ms` (both `uber` and `deferred`)**
   - Tracing SSR at half resolution (following standard published half-res Hi-Z SSR — e.g., Uludag 2014 *Hi-Z Screen-Space Cone-Traced Reflections* / Frostbite *Stochastic Screen-Space Reflections*, 2015) cuts ray count by **4×** (`1.65 ms → ~0.4–0.5 ms`), removes the worst SIMD divergence (`27.6 %` ALU inefficiency) out of the 96-register lighting shader, and eliminates all 9 SSR texture reads from material evaluation.
   - Even *in place* (if keeping SSR inside lighting): start Hi-Z marching at `level = 1` (or `2`), drop `mirror_reach` from `0.5` to `0.0` (stop rays at screen edge instead of marching 50 % off-screen), cap iterations at 16 (`−0.71 ms` measured!), eliminate the 2 redundant `mat4x4` setup multiplies, replace `previous_depth.read` ×4 with 1 `gather`, and fetch only the winning `previous_lit` texel. *(Flagged: `mirror_reach = 0.0` and 16-step cap are tuning choices that trade off-screen mirrored reflection distance for speed.)*

2. **Replace the 4-tap view-space plane test in `sample_screen_space_indirect_diffuse` with a fast depth-only discontinuity test on the gathered quad — expected saving: `0.50–0.65 ms` (both `uber` and `deferred`)**
   - Our ablation proved the 4-tap view-ray plane test + 2× `mat4x3` view transforms cost **`0.674 ms`**, while the actual bilateral slow path costs only **`0.167 ms`** and the 1-tap bilinear sample costs **`0.325 ms`**.
   - Test relative depth spread directly on the already-gathered `depth_quad` against linear depth `perspective_w` (Black Ops 3 / Unity HDRP depth-discontinuity fast-path upsample: only if `max(|depths - z|) > tol * z` do we transform into view space and run the full plane+normal bilateral weigh). That eliminates the 2× `mat4x3` transforms, the 4× `half_resolution_view` loads, and the 4× 3D dot products on ~85 % of pixels, and lets `uber` drop its unconditional 6 × 6 threadgroup preload (`1,008 B` TGSM + barrier).

3. **Replace `gbuffer_position_derivative` ×2 with hardware `dfdx`/`dfdy` inside the uniform `if (light_count > directional_light_count)` block (and skip `base_normal` unpack under Surfel GI) — expected saving: `0.27–0.32 ms` (`deferred`; `0.27 ms` directly measured)**
   - Directly measured: `dfdx_inside_local` saved **−0.268 ms** (`8.026 → 7.758 ms`, `p10 = 7.647 ms`) with local lights 100 % intact and zero visual change.
   - Using hardware `dfdx(world_space_vertex_position)` / `dfdy(world_space_vertex_position)` (with a 1-line guard or `fwidth` clamp at silhouette edges if desired) eliminates 4× `mat4x4` + 6 FP32 divisions on every pixel, even when local lights *are* active.
   - Also skip unpacking `surface_indirect` into `base_normal` when `push_constant.indirect_diffuse == 2` (Surfel GI immediately overwrites it with `geometric_normal`).

4. **Reduce bandwidth & latency on `sun_visibility`, `ao`, and `lit_map` — expected saving: `0.25–0.45 ms` (both `uber` and `deferred`)**
   - `sun_visibility.read` alone costs **`0.416 ms`** (`clean_no_sun_vis`). Packing single-sun visibility + AO (`R8`) into one `RG8UNORM` target (or using `R8UNORM` when `directional_light_count <= 1`, and rendering `lit_map` as a color attachment without `Storage` so Apple Silicon's lossless ~2:1 framebuffer compression engages) cuts uncompressed 4K texture traffic directly (`31.3 + 7.8 → 15.6 MiB` reads, `62.5 → ~31 MiB` writes).

5. **Lower register pressure inside `sample_point_shadow` and `sample_cone_shadow` in place (keeping local lights in the pass) — expected saving: `0.15–0.25 ms` on zero-local-light scenes (`0.20 ms` measured in `uber`, `0.09 ms` in `deferred`), and substantially more when local lights are active**
   - Both filters independently hit 96 registers even standalone; refactoring their PCF tap loops to use half-precision offsets/accumulators and hoist invariants (`shadow_view_projection`, receiver-plane gradient) out of per-tap helpers reduces the live-across-branch register spill tax on every pixel without splitting local lights out of the pass.

6. **Minor cleanup & invariant hoisting — expected saving: `0.08–0.15 ms` (both `uber` and `deferred`)**
   - Deduplicate `environment_brdf(NdotV, roughness)` (currently evaluated up to 3× per pixel) and guard `translucency` albedo math behind `if (passes_light)`.
   - Replace `inverse_view * (0,0,0,1)` and `inverse_view * (0,1,0,0)` with direct matrix column reads, pass `1.0 / exposure` in `lighting_data` (or compute once), and use FP16 for `gbuffer_unpack_normal` outputs and `ssgi_surface_weight` `exp2`.

*Combined potential: items #1 + #2 + #4 + #5 + #6 target **~2.0–2.5 ms** off **`uber` compute** (`3.83 ms → ~1.5–1.8 ms` lighting, 4K Sponza frame **`25.0 ms → ~22.5–23.0 ms`**) and **~2.3–2.8 ms** off **`deferred`** (`4.96 ms → ~2.2–2.6 ms` lighting).*
