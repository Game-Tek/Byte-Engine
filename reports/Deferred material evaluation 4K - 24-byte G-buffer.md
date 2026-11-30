# Deferred material evaluation at 4K: 24-byte G-buffer profile

Follows up on [Deferred material evaluation 4K - profile.md](Deferred%20material%20evaluation%204K%20-%20profile.md) after shrinking the transient G-buffer from **7 attachments / 32 B/px** to **6 attachments / 24 B/px** (dropping the `R32F` depth attachment in favor of a `gbuffer.visibility_depth` texture read, and packing the `RGBA16F` indirect attachment into `U32` + alpha bits). Setup: Apple M4 (Mac mini), 3840 × 2036 native (`scale = 1.0`, no MetalFX), release builds, debug views off, no engine code modified.

- **New 24-byte binaries:** `viewer-branch-release`, `viewer-debug`, `viewer-beld` against freshly baked stores (`sponza24-*`, `quarry24-*`, `debug-views=false`).
- **Old 32-byte control:** `viewer-g32-release` against its existing stores (`sponzar-deferred` for Sponza; `quarry-deferred` for Quarry).

---

## 1. Compiler statistics (24-byte vs 32-byte)

Measured with `pipeline_statistics --tile-formats rgba8srgb,r32u,rg11b10f,r32u,r32u,rgba8` on dry-run intercepted metallibs (`debug-views=false`):

| shader | temp regs | const regs | spilled | insts | ALU | tex reads | dev loads | regalloc spills / reloads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32-byte `deferred surface` | 61 | 52 | 0 B | 716 | 595 | 6 | 28 | 0 / 0 |
| **24-byte `deferred surface`** | **64** (+3) | 52 | 0 B | **729** (+13) | 620 (+25) | 6 | 28 | 0 / 0 |
| 32-byte `deferred lighting` | 96 | 96 | 80 B | 3,886 | 3,294 | 52 | 35 | 17 / 51 |
| **24-byte `deferred lighting`** | **96** | 96 | **80 B** | **3,949** (+63) | 3,333 (+39) | **53** (+1) | 35 | 17 / 47 |

The lighting shader remains pinned at 96 temporaries and 80 B spilled, gains **+1 texture read** (`gbuffer.visibility_depth`) and **+63 instructions** for RGB9E5/oct24/alpha unpacking, while the surface shader gains **+3 registers** and **+13 instructions**.

---

## 2. Sponza 4K (`sponza.level`, Surfel GI)

### Interleaved GPU frame metrics (`--render.ghi.features.counters=true`, 3 rounds = 12 runs)

Every run listed in execution order:

| run | config | ticks | GPU frame p50 | `stage.material-evaluation` | `stage.material-prepasses` | `stage.screen-space` | `stage.shadow-maps` | regime note |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| r1 | `new24 deferred` | 422 | 27.534 ms\* | 8.195 ms\* | 0.000 ms | 14.738 ms\* | 0.387 ms | ~2.6 % clock dip |
| r1 | `new24 uber` | 422 | **25.069 ms** | 6.423 ms | 0.000 ms | 14.275 ms | 0.357 ms | Maximum |
| r1 | `new24 pipelines` | 422 | **25.810 ms** | 6.120 ms | 1.029 ms | 14.260 ms | 0.362 ms | Maximum |
| r1 | `old32 deferred` (ctrl) | 422 | **26.805 ms** | 8.074 ms | 0.000 ms | 14.368 ms | 0.352 ms | Maximum |
| r2 | `old32 deferred` (ctrl) | 422 | 28.139 ms\* | 8.520 ms\* | 0.000 ms | 15.040 ms\* | 0.361 ms | ~4.7 % clock dip |
| r2 | `new24 pipelines` | 422 | **25.784 ms** | 6.118 ms | 1.001 ms | 14.280 ms | 0.361 ms | Maximum |
| r2 | `new24 uber` | 422 | **24.992 ms** | 6.417 ms | 0.000 ms | 14.257 ms | 0.363 ms | Maximum |
| r2 | `new24 deferred` | 422 | **26.643 ms** | 7.918 ms | 0.000 ms | 14.364 ms | 0.354 ms | Maximum |
| r3 | `new24 deferred` | 422 | 27.819 ms\* | 8.327 ms\* | 0.000 ms | 14.937 ms\* | 0.364 ms | ~4.0 % clock dip |
| r3 | `new24 uber` | 422 | **24.996 ms** | 6.414 ms | 0.000 ms | 14.230 ms | 0.360 ms | Maximum |
| r3 | `new24 pipelines` | 422 | **25.772 ms** | 6.114 ms | 0.972 ms | 14.250 ms | 0.363 ms | Maximum |
| r3 | `old32 deferred` (ctrl) | 422 | **26.822 ms** | 8.071 ms | 0.000 ms | 14.374 ms | 0.359 ms | Maximum |

*In matched Maximum clock state (`stage.screen-space = 14.36–14.37 ms`), `new24 deferred` (`26.643 ms`, `mat = 7.918 ms`) saves **−0.16 to −0.18 ms** over `old32 deferred` (`26.805 / 26.822 ms`, `mat = 8.074 / 8.071 ms`), and remains **+1.65 ms** slower than `new24 uber` (`25.00 ms`).*

### Metal System Trace (`xctrace`, Sponza 4K, 2 interleaved rounds = 8 traces, uninstrumented)

| run | config | GPU state | vis early V+F | slot `[6]` (cull + prepass) | pre-mat compute `[10]` | deferred pass F `[11]` (p10) | post-mat compute `[12]` | merged compute `[9]` (p10) | Render CB sum |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r1 | `new24 deferred` | **99.7 % Max** | 0.474 ms | 0.600 ms | 14.370 ms | **8.017 ms** (7.889) | 0.523 ms | — | 26.681 ms |
| r1 | `new24 uber` | **99.8 % Max** | 0.476 ms | 0.600 ms | — | — | — | **21.228 ms** (21.178) | 24.843 ms |
| r1 | `new24 pipelines` | 63 % Max / 37 % Med | 0.502 ms | **1.672 ms** | — | — | — | 21.313 ms (21.005) | 26.067 ms |
| r1 | `old32 deferred` (ctrl) | 67 % Max / 33 % Med | 0.487 ms | 0.604 ms | 14.493 ms | **8.192 ms** (8.167) | 0.483 ms | — | 26.864 ms |
| r2 | `old32 deferred` (ctrl) | **99.0 % Max** | 0.481 ms | 0.602 ms | 14.338 ms | **8.180 ms** (8.159) | 0.477 ms | — | 26.650 ms |
| r2 | `new24 pipelines` | **99.1 % Max** | 0.476 ms | **1.670 ms** | — | — | — | **20.968 ms** (20.913) | 25.658 ms |
| r2 | `new24 uber` | **99.8 % Max** | 0.478 ms | 0.600 ms | — | — | — | **21.242 ms** (21.195) | 24.869 ms |
| r2 | `new24 deferred` | **99.7 % Max** | 0.478 ms | 0.600 ms | 14.341 ms | **8.017 ms** (7.913) | 0.491 ms | — | 26.527 ms |

Derived Sponza real unoverlapped material-phase costs (Maximum-state runs; non-material compute baseline `14.348 + 0.484 = 14.832 ms`):

| config | prepasses | opaque evaluation (real GPU) | total material phase | vs `new24 uber` | vs `old32 deferred` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `new24 uber` | 0.00 ms | **6.40 ms** (`6.40 / 6.41`) | **6.40 ms** | baseline | −1.78 ms |
| `new24 pipelines` | **1.07 ms** | **6.14 ms** (`r2`) | **7.21 ms** | +0.80 ms | −0.97 ms |
| `old32 deferred` | 0.00 ms | **8.18 ms** (`r2`: `8.180`) | **8.18 ms** | +1.78 ms (+27.8 %) | baseline |
| **`new24 deferred`** | 0.00 ms | **8.02 ms** (`8.017 / 8.017`) | **8.02 ms** | **+1.61 ms (+25.2 %)** | **−0.16 ms (−2.0 %)** |

Surface vs lighting split of `new24 deferred`'s `8.017 ms` render pass (using §4 `gpudebug` per-draw shares: **47.4 %** surface / **52.6 %** lighting, vs 44.6 % / 55.4 % on 32-byte):

- **24-byte `Deferred Surface`:** ~**3.80 ms** (was ~3.65 ms on 32-byte).
- **24-byte `Deferred Lighting`:** ~**4.22 ms** (was ~4.54 ms on 32-byte).

---

## 3. Quarry 4K (`quarry-bench.level`)

Camera `125.126,5.225,-5.564`, look `0.8295,-0.2521,0.4984`, EV100 `12.5`, 3840 × 2036 native (`scale = 1.0`). Zero GPU timeouts across all runs.

### Interleaved GPU frame metrics (`--render.ghi.features.counters=true`, 2 rounds = 8 runs)

| run | config | ticks | GPU frame p50 | `stage.material-evaluation` | `stage.material-prepasses` | `stage.visibility-early` | `stage.screen-space` | `stage.shadow-maps` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r1 | `new24 deferred` | 267 | **52.361 ms** | **6.672 ms** | 0.000 ms | 11.208 ms | 15.599 ms | 2.808 ms |
| r1 | `new24 uber` | 274 | **51.179 ms** | **5.818 ms** | 0.000 ms | 11.197 ms | 15.431 ms | 2.796 ms |
| r1 | `new24 pipelines` | 268 | **52.186 ms** | **4.802 ms** | 1.138 ms | 11.205 ms | 15.454 ms | 2.788 ms |
| r1 | `old32 deferred` (existing store\*) | 265 | 52.846 ms | 6.862 ms | 0.000 ms | 11.183 ms | 15.889 ms | 2.808 ms |
| r2 | `old32 deferred` (existing store\*) | 264 | 52.720 ms | 6.866 ms | 0.000 ms | 11.221 ms | 15.660 ms | 2.798 ms |
| r2 | `new24 pipelines` | 268 | **51.799 ms** | **4.804 ms** | 1.038 ms | 11.262 ms | 15.732 ms | 2.793 ms |
| r2 | `new24 uber` | 270 | **51.785 ms** | **5.879 ms** | 0.000 ms | 11.359 ms | 15.630 ms | 2.796 ms |
| r2 | `new24 deferred` | 264 | **52.747 ms** | **6.724 ms** | 0.000 ms | 11.368 ms | 15.851 ms | 2.794 ms |

*\*Note on Quarry 32-byte control: the pre-existing `$S/stores/quarry-deferred` store has `debug-views=true` baked into its shaders (confirmed by `112 B` + `96 B` spill events in `xctrace` below, vs `80 B` for `debug-views=false`). The true `debug-views=false` 32-byte Quarry baseline from the previous report measured `stage.material-evaluation = 6.531 / 6.540 ms` and `xctrace` deferred pass `6.617 ms`.*

### Metal System Trace (`xctrace`, Quarry 4K, uninstrumented, all 99 % `Maximum` state)

| trace | config | GPU state | vis early V+F | slot `[6]` (cull + prepass) | pre-mat compute `[10]` | deferred pass F `[11]` (p10) | post-mat compute `[12]` | merged compute `[9]` (p10) | post-sky compute | derived material phase |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q_new24_deferred` | `new24 deferred` | **99.4 % Max** | 11.389 ms | 0.604 ms | 15.623 ms | **6.777 ms** (6.708) | 1.478 ms | — | 7.828 ms | **6.78 ms** (+1.00 ms vs `uber`) |
| `q_new24_uber` | `new24 uber` | **99.4 % Max** | 11.352 ms | 0.602 ms | — | — | — | **22.883 ms** (22.759) | 7.828 ms | **5.78 ms** (baseline) |
| `q_new24_pipelines` | `new24 pipelines` | **99.4 % Max** | 11.341 ms | **1.754 ms** | — | — | — | **21.793 ms** (21.745) | 8.539 ms | **5.84 ms** (4.69 + 1.15 prepass) |
| `q_old32_deferred`\* | `old32 deferred` (debug-views on) | **99.4 % Max** | 11.317 ms | 0.605 ms | 15.845 ms | 6.961 ms (6.946) | 1.417 ms | — | 7.920 ms | 6.96 ms\*(debug-views on) |
| *(prior report)* | *`old32 deferred` (`debug-views=false`)* | *99.5 % Max* | *11.293 ms* | *0.601 ms* | *15.805 ms* | ***6.617 ms** (6.603)* | *1.422 ms* | *—* | *7.805 ms* | ***6.62 ms** (+0.94 ms vs `uber`)* |

*(Note: `q_new24_deferred` attempt 1 dipped to 39 % Maximum state and was discarded; attempt 2 ran at 99.4 % Maximum.)*

On Quarry 4K (`debug-views=false`), **24-byte `deferred` (`6.777 ms`) is actually +0.16 ms (+2.4 %) slower than 32-byte `deferred` (`6.617 ms`)**, and trails `new24 uber` (`5.78 ms`) by **+1.00 ms (+17.2 %)** (using the Sponza surface/lighting share, ~3.21 ms surface + ~3.57 ms lighting).

---

## 4. Hardware counters (`gpudebug`, Sponza 4K SSGI capture, `--gpu-state high`)

Captured 1 warmed-up frame of `new24 deferred` (`viewer-branch-release`, `--render.gi.technique=ssgi --render.surfel-gi.enabled=false --render.debug-views.enabled=false --render.debug.labels=true`), replayed identically to the 32-byte and `uber` captures from the previous report (`Sun Visibility` control matches across all three captures: `OMT = 33.9 %`, `l1_register_residency = 9.6–9.9 %`).

### Per-draw / per-dispatch comparison (high-state replay)

| pass / draw | active window | frame cost (share of `re3`) | dynamic insts | ALU insts | ALU inefficiency |
| --- | ---: | ---: | ---: | ---: | ---: |
| `uber` (`comp17`) | 23.18–32.82 ms (**9.64 ms**) | **23.07 %** | 1,222.9 M | 1,031.5 M | 13.95 % |
| 32-byte `deferred` (`re3` total) | 24.21–35.77 ms (**11.57 ms**) | **30.34 %** | 1,301.1 M | 1,060.7 M | — |
| — 32-byte `Deferred Surface` | 24.21–35.76 ms (~5.15 ms) | 13.52 % (44.6 %) | 509.9 M | 412.6 M | 0.07 % |
| — 32-byte `Deferred Lighting` | 24.23–35.77 ms (~6.41 ms) | 16.82 % (55.4 %) | 791.2 M | 648.1 M | 22.74 % |
| **24-byte `deferred` (`re3` total)** | 22.26–33.25 ms (**10.99 ms**) | **24.77 %** | **1,128.9 M** | **899.4 M** | — |
| — **24-byte `Deferred Surface`** | 22.28–33.24 ms (~5.21 ms) | **11.73 % (47.4 %)** | 501.8 M | 401.8 M | 0.13 % |
| — **24-byte `Deferred Lighting`** | 22.44–33.25 ms (~5.79 ms) | **13.04 % (52.6 %)** | 627.1 M | 497.6 M | **27.62 %** |

*Full replay GPU frame: `34.68 ms` (`uber`), `37.78 ms` (`32-byte deferred`), `35.17 ms` (`24-byte deferred`; `ce3` screen-space was also ~1.9 ms faster in the 24-byte capture's SSGI frame, while `re3` itself dropped **−0.57 ms** from `11.57 ms` to `10.99 ms`).*

### Exact `re3` encoder counters & steady-state timeline (32-byte vs 24-byte vs `uber`)

| counter | 32-byte `re3` (encoder avg) | **24-byte `re3` (encoder avg)** | Δ (encoder) | 32-byte pure timeline (`24.5–33 ms`) | **24-byte pure timeline (`25–33 ms`)** | `uber` pure timeline (`25–32 ms`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Occupancy Manager Target** | 30.68 % | **38.20 %** | **+7.52 pp** | 30.69 % (min 21.7 %) | **28.88 %** (min 21.9 %) | 34.87 % |
| **Active Occupancy** (`FS` / `Kernel`) | 28.30 % | **33.04 %** | **+4.74 pp** | 25.07 % (min 20.0 %) | **25.56 %** (min 19.9 %) | 30.56 % |
| **`l1_imageblock_residency`** | 22.62 % | **18.30 %** | **−4.32 pp (−19 %)** | 27.11 % | **18.29 %** (−33 %) | 0.00 % |
| **`l1_register_residency`** | 32.68 % | **27.80 %** | **−4.88 pp (−15 %)** | 21.18 % | **15.02 %** | 8.52 % |
| **`l1_buffer_residency`** | 1.06 % | **1.44 %** | +0.38 pp | 19.85 % | **37.28 %** (peak 63.2 %) | 50.96 % |
| **`l1_total_residency`** | 58.54 % | **50.03 %** | −8.51 pp | 70.20 % | **72.40 %** (peak 86.4 %) | 67.50 % |
| **`l1_eviction_rate`** | **100.00** | **100.00** | **0.00** | 94.39 (peak 99.7) | **90.90** (peak 95.3) | 30.69 |
| **`stack_l1_read_accesses`** (BW) | 2.15 % (17.5 GB/s) | **0.45 % (4.0 GB/s)** | **−77 %** | 2.37 % | **0.56 %** | 1.23 % |
| **`stack_l1_write_accesses`** (BW) | 6.24 % (50.6 GB/s) | **3.17 % (28.0 GB/s)** | **−45 %** | 6.83 % | **3.94 %** | 3.39 % |
| **`register_l1_read / write`** (BW) | 16.07 / 19.39 % (130 / 157 GB/s) | **18.65 / 21.03 % (165 / 186 GB/s)** | **+26 / +18 %** | 10.19 / 13.16 % | **9.16 / 10.54 %** | 6.16 / 7.67 % |
| **`imageblock_l1_read / write`** (BW) | 3.74 / 3.74 % (30.4 / 30.4 GB/s) | **3.17 / 3.17 % (28.0 / 28.0 GB/s)** | −8 % | — | — | 0 |
| **`last_level_cache_miss_rate`** | **54.21 %** | **56.12 %** | **+1.91 pp** | — | — | — |
| `last_level_cache_bytes_read / written` | 408.2 / 494.7 MiB | **346.7 / 357.9 MiB** | −15 % / −28 % | — | — | — |
| `bytes_read / written_from_device_memory` | 186.4 / 136.5 MiB | **162.9 / 130.8 MiB** | −13 % / −4 % | — | — | — |
| **`texture_l1_bytes_read`** | 4.72 GiB | **4.34 GiB** | −8.1 % | — | — | — |
| **`texture_device_memory_bytes_read`** | 171.13 MiB | **152.13 MiB** | −11.1 % | — | — | — |
| **`texture_read_limiter`** | 24.25 % | **28.94 %** | **+4.69 pp** | 21.50 % | **23.21 %** | 24.79 % |
| **`texture_read_cache_limiter`** | 31.20 % | **35.03 %** | **+3.83 pp** | 28.22 % | **28.93 %** | 30.59 % |
| `texture_cache_miss_rate` | 8.44 % | **8.56 %** | +0.12 pp | — | — | — |
| `instruction_throughput_limiter` (util) | 54.38 % (18.84 %) | **58.85 % (19.49 %)** | +4.47 pp | 45.37 % (16.34 %) | **43.73 % (15.69 %)** | 37.56 % (15.09 %) |
| `f32_limiter` (util) | 47.61 % (35.40 %) | **50.39 % (36.78 %)** | +2.78 pp | 39.76 % (30.23 %) | **38.94 % (29.38 %)** | 35.07 % (26.31 %) |

*Why encoder-avg occupancy (`38.20 %` / `33.04 %`) rose more than steady-state timeline occupancy (`28.88 %` / `25.56 %`): during the first ~2.5 ms of `re3` (`22.3–25.0 ms`), `re3` overlaps with the tail of `Ambient Occlusion Upscale` and briefly launches at 39–85 % OMT; once `re3` runs solo across 4K (`25–33 ms`), steady-state FS occupancy is nearly flat (`25.56 %` vs `25.07 %`) and still dips to `19.9 %` on buffer-heavy tiles.*

---

## Conclusion

**Shrinking the G-buffer from 32 B/px to 24 B/px did not meaningfully close the gap to `uber`:**

1. **Gap closed: only 9 % on Sponza, and −17 % (regression) on Quarry.**
   - **Sponza 4K (`xctrace`):** `deferred` improved by **−0.16 ms** (`8.180 → 8.017 ms`, −2.0 %), closing just **9.2 %** of the `1.78 ms` deficit against `uber` (`6.40 ms`). It still loses to `uber` by **+1.61 ms (+25.2 %)** and to `pipelines` total by **+0.81 ms**.
   - **Quarry 4K (`xctrace`, `debug-views=false`):** `deferred` moved **the wrong way by +0.16 ms** (`6.617 → 6.777 ms`, +2.4 %), trailing `uber` (`5.78 ms`) by **+1.00 ms (+17.2 %)** and `pipelines` total (`5.84 ms`) by **+0.93 ms**.
2. **L1 pressure eased on paper, but stayed above the eviction cliff.**
   - `l1_imageblock_residency` fell by ~20–33 % (`22.6 % → 18.3 %` encoder, `27.1 % → 18.3 %` timeline) and stack spill L1 traffic fell sharply (`−77 %` reads, `−45 %` writes).
   - However, because `material-lighting.uber` is still pinned at **96 registers / 80 B spill**, the freed L1 space was immediately absorbed by buffer residency (`19.9 % → 37.3 %` in steady state) and higher dynamic register-overflow traffic (`register_l1_read/write` jumped `+26 % / +18 %` to `165 / 186 GB/s`). **`l1_eviction_rate` remained pegged at 100.00 (90.9 in steady state)**, steady-state FS occupancy barely moved (**25.6 % vs 25.1 %**), and `last_level_cache_miss_rate` edged up (**54.21 % → 56.12 %**).
3. **The `visibility_depth` texture fetch was not free — especially on sky-heavy Quarry.**
   - Replacing tile-resident depth with `gbuffer.visibility_depth` added **+1 texture read per pixel** (`52 → 53` static tex reads, `90.9 M` total accesses in `re3`), pushing **`texture_read_limiter` up +4.69 pp** (`24.25 % → 28.94 %`) and **`texture_read_cache_limiter` up +3.83 pp** (`31.20 % → 35.03 %`).
   - Although total `texture_device_memory_bytes_read` fell (`171 → 152 MiB`, helped by fewer L1 evictions and 2:1 lossless depth compression), **every pixel — including Quarry's ~30–40 % background sky pixels — now issues a texture fetch before early-exiting on `depth == 0.0`**, whereas the 32-byte layout tested a cleared tile register for free. Combined with `+76` extra pack/unpack instructions across surface + lighting, that turned Sponza's tiny `−0.16 ms` L1 win into a `+0.16 ms` loss on Quarry.
4. **What still separates `deferred` from `uber` (+1.61 ms on Sponza, +1.00 ms on Quarry):**
   - **Two full-screen passes over 7.82 M pixels** where `Deferred Surface` alone costs **~3.80 ms** (47.4 % of `re3` — 59 % of `uber`'s entire fused cost!) while still sharing the same throttled render pass and 18.3 % imageblock L1 footprint with 96-register `Deferred Lighting` (~**4.22 ms**).
   - **Duplicated reconstruction & G-buffer tax:** `56 GB/s` of imageblock L1 read/write bandwidth, oct24/RGB9E5/alpha bit-packing/unpacking, plus lighting-side `visibility_depth` fetch + `inverse_view_projection` + `dP/dx, dP/dy` that `uber` compute already holds in registers from triangle interpolation.
   - **96-register cap in `material-lighting.uber`:** Without lowering lighting's register count below 96, splitting surface from lighting cannot unlock an occupancy jump big enough to pay back the surface pass + G-buffer overhead.

---

## Recommendations (for your decision)

1. **Default to `uber` compute rather than `deferred` on Apple Silicon (and avoid further G-buffer micro-packing).**
   - `uber` compute is consistently the fastest mode on both Sponza (**25.00 ms**, `−0.8 ms` vs `pipelines`, `−1.65 ms` vs 24-byte `deferred`) and Quarry (**51.2–51.8 ms**, `−0.6 to −1.0 ms` vs `pipelines`, `−1.0 ms` vs 24-byte `deferred`), with 0 % imageblock L1 overhead and no second full-screen pass.
   - Further shrinking the G-buffer below 24 B/px cannot recover the `+1.61 ms` gap while `Deferred Surface` alone costs `~3.8 ms` and `Deferred Lighting` stays at 96 registers (still pinning `l1_eviction_rate = 100`).
2. **If `deferred` is kept for multi-pass lighting or non-Apple-Silicon targets, address the two remaining bottlenecks instead of tile size:**
   - **Reduce local-light shadow register pressure *in place* (without removing local lights):** Both `sample_point_shadow` and `sample_cone_shadow` hit 96 registers *individually* even when compiled standalone. Simplifying their live state (fewer simultaneous tap registers, narrower half-precision intermediates, or a pre-resolved local-light shadow mask / cheaper PCF kernel) is the only way to break the 96-register cap while keeping local lights in the same pass — and would benefit **`uber` compute** equally.
   - **Skip sky pixels in hardware on `deferred`:** If `deferred` stays on the 24-byte layout without a depth attachment, bind the scene's depth buffer as a **read-only depth attachment with `depthCompareFunction = notEqual(0.0)`** (early-Z rejection on the fullscreen lighting triangle) instead of reading `gbuffer.visibility_depth` inside the fragment shader for sky pixels. That eliminates all sky fragment invocations and sky depth-texture reads on open scenes like Quarry.
3. **Focus next visibility-pipeline optimization effort on `uber` compute directly:**
   - Because `uber` already avoids material prepasses (`−1.07 ms` on Sponza, `−1.15 ms` on Quarry) and G-buffer L1 contention, cutting `uber`'s own executed work (cheaper indirect-diffuse weighing, cheaper SSR march, or reducing register pressure in `sample_point_shadow` / `sample_cone_shadow` in place) translates 1:1 into frame time wins on both Sponza and Quarry.
