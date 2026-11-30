# Cone-traced reflections at 4K

Measurement and visual evaluation of cone-traced SSR (`viewer-cone-release` vs baseline `viewer-light-release`, Apple M4, 3840 × 2036 native resolution, Surfel GI, locked Maximum clocks `--unattended=60`, release builds, debug views off). Profiling only; no engine code was modified.

Configurations tested:
- **A (baseline):** `viewer-light-release` — fixed 32 steps, sharp `previous_lit` reads, `max-roughness = 0.4`, no light pyramid.
- **B:** `viewer-cone-release --render.reflections.max-steps=32 --render.reflections.max-roughness=0.4` — isolates light pyramid + cone blur + coarse hits at the old step count and cutoff.
- **C:** `viewer-cone-release --render.reflections.max-roughness=0.4` (steps default 16) — isolates the 32 → 16 step cap (`B → C`).
- **D (defaults):** `viewer-cone-release` (16 steps, `max-roughness = 0.7`) — isolates tracing rough surfaces `0.4 → 0.7` (`C → D`).

---

## 1. Numbers first

### 1.1 Compiler statistics (`pipeline_statistics`)

Measured on dry-run intercepted metallibs (`--render.debug-views.enabled=false`; `--tile-formats rgba8srgb,r32u,rg11b10f,r32u,r32u,rgba8` for deferred fragment shaders) and the baked Sponza opaque `uber` compute shader:

| shader | temp regs | const regs | spilled | const spill | insts | ALU | tex reads | tex writes | dev loads | regalloc Sp/Rl |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **BASE** `material-lighting.uber` (`viewer-light`) | 96 | 94 | 64 B | 80 B | 3,779 | 3,219 | 47 | 6 | 35 | 23 / 33 |
| **CONE** `material-lighting.uber` (`viewer-cone`) | **96** | **95** | **64 B** (0 B) | 80 B | **3,840** (+61) | **3,270** (+51) | **49** (+2) | 6 | 35 | 23 / **24** (−9) |
| **BASE** `material-evaluation-opaque.uber` (`uber`) | 96 | 96 | 48 B | 64 B | 5,236 | 4,551 | 48 | — | 72 | — |
| **CONE** `material-evaluation-opaque.uber` (`uber`) | **96** | 96 | **64 B** (+16 B) | 64 B | **5,329** (+93) | **4,601** (+50) | **50** (+2) | — | 72 | — |
| **CONE** `reflection-light-pyramid.besl` (mip 0) | 47 | 12 | 0 B | 32 B | 103 | 59 | 13 | 1 | 0 | 0 / 0 |
| **CONE** `reflection-light-pyramid-level.besl` (mips 1–5) | 32 | 12 | 0 B | 32 B | 94 | 68 | 6 (36 dyn) | 1 | 0 | 0 / 0 |

`material-lighting.uber` adds `+61` instructions and `+2` texture reads (the two `previous_lit_pyramid` `texture_lod` paths) with zero additional spill (`64 B`, and 9 fewer reloads). In `uber` compute, the extra live cone variables push stack spill back up by `+16 B` (`48 → 64 B`).

---

### 1.2 Sponza 4K — Summary (means of 2 interleaved locked-clock rounds)

| metric (Sponza 4K, Surfel GI) | A (base: 32, r<0.4) | B (cone: 32, r<0.4) | C (cone: 16, r<0.4) | D (cone: 16, r<0.7) | Δ A→B (pyr+cone) | Δ B→C (cap 16) | Δ C→D (r 0.4→0.7) | Δ A→D (net) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`deferred` opaque pass (`xctrace` `F0`)** | **7.588 ms** | **7.667 ms** | **6.947 ms** | **8.342 ms** | +0.079 ms | **−0.720 ms** | **+1.395 ms** | +0.754 ms |
| ↳ `deferred` lighting (`F0 − stub_minimal` `2.994 ms`) | 4.594 ms | 4.673 ms | **3.953 ms** | **5.348 ms** | +0.079 ms | **−0.720 ms** | **+1.395 ms** | +0.754 ms |
| **`deferred` `C0` (screen-space + pyramid)** | 14.089 ms | 14.683 ms | 14.682 ms | 14.714 ms | **+0.594 ms** | −0.001 ms | +0.032 ms | +0.625 ms |
| **`deferred` `stage.reflection-light-pyramid`** | — | 0.813 ms | 0.810 ms | 0.808 ms | +0.813 ms | — | — | +0.808 ms |
| **`deferred` total GPU busy (`xctrace`)** | **26.400 ms** | **26.945 ms** | **26.321 ms** | **27.820 ms** | +0.545 ms | **−0.624 ms** | **+1.499 ms** | **+1.420 ms** |
| **`deferred` frame p50 (`/metrics`)** | 26.378 ms | 27.200 ms | 26.419 ms | 27.679 ms | +0.822 ms | −0.781 ms | +1.259 ms | +1.300 ms |
| **`uber` merged compute (`xctrace` `C0`)** | **20.918 ms** | **21.722 ms** | **20.966 ms** | **22.382 ms** | **+0.804 ms** | **−0.756 ms** | **+1.416 ms** | **+1.464 ms** |
| ↳ `uber` lighting (`C0 − surf` `17.009` − `pyr` `0.594`) | ~3.909 ms | ~4.119 ms | **~3.363 ms** | **~4.779 ms** | +0.210 ms | **−0.756 ms** | **+1.416 ms** | +0.870 ms |
| **`uber` `stage.reflection-light-pyramid`** | — | 0.703 ms | 0.710 ms | 0.716 ms | +0.703 ms | — | — | +0.716 ms |
| **`uber` total GPU busy (`xctrace`)** | **25.117 ms** | **25.958 ms** | **25.088 ms** | **26.508 ms** | +0.841 ms | **−0.870 ms** | **+1.420 ms** | **+1.391 ms** |
| **`uber` frame p50 (`/metrics`)** | 25.369 ms | 26.331 ms | 26.187 ms | 27.755 ms | +0.962 ms | −0.145 ms | +1.568 ms | +2.386 ms |

---

### 1.3 Quarry 4K — Summary (means of 2 interleaved locked-clock rounds)

| metric (Quarry 4K, Surfel GI) | A (base: 32, r<0.4) | B (cone: 32, r<0.4) | C (cone: 16, r<0.4) | D (cone: 16, r<0.7) | Δ A→B (pyr+cone) | Δ B→C (cap 16) | Δ C→D (r 0.4→0.7) | Δ A→D (net) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`deferred` opaque pass (`xctrace` `F0`)** | **6.389 ms** | **6.409 ms** | **6.404 ms** | **9.286 ms** | +0.020 ms | −0.005 ms | **+2.882 ms** | **+2.897 ms** |
| **`deferred` `C0` (screen-space + pyramid)** | 15.414 ms | 16.116 ms | 15.949 ms | 15.985 ms | **+0.702 ms** | −0.167 ms | +0.036 ms | +0.571 ms |
| **`deferred` `stage.material-evaluation`** | 6.293 ms | 6.340 ms | 6.320 ms | **9.298 ms** | +0.046 ms | −0.020 ms | **+2.978 ms** | **+3.005 ms** |
| **`deferred` `stage.transparent` (water!)** | 8.300 ms | 8.613 ms | **6.284 ms** | 6.383 ms | +0.313 ms | **−2.329 ms** | +0.099 ms | −1.918 ms |
| **`deferred` `stage.reflection-light-pyramid`** | — | 0.778 ms | 0.774 ms | 0.787 ms | +0.778 ms | — | — | +0.787 ms |
| **`deferred` total GPU busy (`xctrace`)** | 50.222 ms | 51.163 ms | **49.241 ms** | **52.098 ms** | +0.941 ms | **−1.922 ms** | **+2.857 ms** | **+1.876 ms** |
| **`deferred` frame p50 (`/metrics`)** | 52.146 ms | 52.845 ms | **49.717 ms** | **53.836 ms** | +0.699 ms | **−3.128 ms** | **+4.119 ms** | **+1.690 ms** |
| **`uber` merged compute (`xctrace` `C0`)** | **22.493 ms** | **23.322 ms** | **23.274 ms** | **26.188 ms** | **+0.829 ms** | −0.048 ms | **+2.914 ms** | **+3.696 ms** |
| **`uber` `stage.material-evaluation`** | 5.892 ms\* | 5.918 ms | 5.908 ms | **8.899 ms** | +0.026 ms | −0.010 ms | **+2.991 ms** | **+3.007 ms** |
| **`uber` `stage.transparent` (water!)** | 8.446 ms\* | 8.877 ms | **6.491 ms** | 6.507 ms | +0.431 ms | **−2.386 ms** | +0.016 ms | −1.940 ms |
| **`uber` `stage.reflection-light-pyramid`** | — | 0.695 ms | 0.696 ms | 0.695 ms | +0.695 ms | — | — | +0.695 ms |
| **`uber` total GPU busy (`xctrace`)** | 48.944 ms | 50.376 ms | **47.962 ms** | **51.309 ms** | +1.431 ms | **−2.414 ms** | **+3.348 ms** | **+2.365 ms** |

*\*Quarry `A_uber` r2 `/metrics` dipped in clock (`pyr = 1.050 ms`, `frame = 57.49 ms`); r1 (`pyr = 1.046 ms`, `mat = 5.892 ms`) is used for `/metrics` means above; both `A_uber` `xctrace` runs were 99.3–99.4 % Max (`pyr = 1.178–1.179 ms`).*

---

### 1.4 Every individual run (all 65 runs, `--unattended=60`)

#### A. Sponza `/metrics` (16 runs)

| round | config | `frame` p50 | `stage.material-evaluation` | `stage.reflection-light-pyramid` | `stage.sun-visibility-resolve` | `stage.max-depth-pyramid` (ctrl) |
| :---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `A_def` | 26.060 ms | 7.513 ms | — | 4.160 ms | 1.010 ms |
| 1 | `B_def` | 26.821 ms | 7.609 ms | 0.809 ms | 4.154 ms | 1.007 ms |
| 1 | `C_def` | 26.106 ms | 6.906 ms | 0.807 ms | 4.160 ms | 1.008 ms |
| 1 | `D_def` | 27.506 ms | 8.286 ms | 0.807 ms | 4.154 ms | 1.011 ms |
| 2 | `D_def` | 27.851 ms | 8.364 ms | 0.810 ms | 4.174 ms | 1.013 ms |
| 2 | `C_def` | 26.733 ms | 7.048 ms | 0.813 ms | 4.226 ms | 1.023 ms |
| 2 | `B_def` | 27.579 ms | 7.825 ms | 0.816 ms | 4.277 ms | 1.032 ms |
| 2 | `A_def` | 26.696 ms | 7.674 ms | — | 4.264 ms | 1.030 ms |
| 1 | `A_uber` | 25.752 ms | 6.586 ms | — | 4.383 ms | 1.070 ms |
| 1 | `B_uber` | 26.694 ms | 6.715 ms | 0.704 ms | 4.404 ms | 1.070 ms |
| 1 | `C_uber` | 26.060 ms | 6.032 ms | 0.710 ms | 4.406 ms | 1.077 ms |
| 1 | `D_uber` | 27.833 ms | 7.664 ms | 0.723 ms | 4.430 ms | 1.079 ms |
| 2 | `D_uber` | 27.677 ms | 7.581 ms | 0.709 ms | 4.412 ms | 1.077 ms |
| 2 | `C_uber` | 26.313 ms | 6.059 ms | 0.710 ms | 4.428 ms | 1.079 ms |
| 2 | `B_uber` | 25.969 ms | 6.542 ms | 0.701 ms | 4.188 ms | 1.016 ms |
| 2 | `A_uber` | 24.987 ms | 6.385 ms | — | 4.175 ms | 1.010 ms |

#### B. Sponza `xctrace` (17 runs — all 99.3–99.5 % Maximum state)

| round | config | Max % | `F0` p50 | `C0` p50 | GPU busy p50 | `pyr` ctrl | frames |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `A_def` | 99.4 % | 7.578 ms | 14.053 ms | 26.268 ms | 1.137 ms | 132 |
| 1 | `B_def` | 99.4 % | 7.680 ms | 14.706 ms | 26.931 ms | 1.137 ms | 128 |
| 1 | `C_def` | 99.4 % | 6.950 ms | 14.662 ms | 26.303 ms | 1.133 ms | 131 |
| 1 | `D_def` | 99.4 % | 8.360 ms | 14.727 ms | 27.991 ms | 1.135 ms | 124 |
| 2 | `D_def` | 99.4 % | 8.324 ms | 14.701 ms | 27.649 ms | 1.135 ms | 123 |
| 2 | `C_def` | 99.4 % | 6.945 ms | 14.702 ms | 26.340 ms | 1.133 ms | 129 |
| 2 | `B_def` | 99.4 % | 7.654 ms | 14.660 ms | 26.958 ms | 1.134 ms | 129 |
| 2 | `A_def` | 99.4 % | 7.599 ms | 14.125 ms | 26.532 ms | 1.140 ms | 131 |
| — | `cone_def_stub` (`stub_minimal`) | 99.4 % | **2.994 ms** | 14.689 ms | 22.272 ms | 1.136 ms | 151 |
| 1 | `A_uber` | 99.3 % | 0.614 ms | 20.857 ms | 25.085 ms | 1.133 ms | 137 |
| 1 | `B_uber` | 99.4 % | 0.647 ms | 21.794 ms | 26.043 ms | 1.138 ms | 138 |
| 1 | `C_uber` | 99.4 % | 0.646 ms | 20.972 ms | 25.135 ms | 1.135 ms | 136 |
| 1 | `D_uber` | 99.4 % | 0.627 ms | 22.362 ms | 26.554 ms | 1.135 ms | 130 |
| 2 | `D_uber` | 99.4 % | 0.615 ms | 22.403 ms | 26.462 ms | 1.132 ms | 128 |
| 2 | `C_uber` | 99.4 % | 0.619 ms | 20.960 ms | 25.042 ms | 1.135 ms | 135 |
| 2 | `B_uber` | 99.5 % | 0.639 ms | 21.650 ms | 25.873 ms | 1.135 ms | 130 |
| 2 | `A_uber` | 99.4 % | 0.654 ms | 20.979 ms | 25.148 ms | 1.137 ms | 138 |

#### C. Quarry `/metrics` (16 runs)

| round | config | `frame` p50 | `stage.material-evaluation` | `stage.transparent` | `stage.reflection-light-pyramid` | `stage.sun-visibility-resolve` | `stage.max-depth-pyramid` (ctrl) |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `A_def` | 51.924 ms | 6.249 ms | 8.233 ms | — | 5.311 ms | 0.970 ms |
| 1 | `B_def` | 52.618 ms | 6.291 ms | 8.541 ms | 0.775 ms | 5.329 ms | 0.970 ms |
| 1 | `C_def` | 49.395 ms | 6.283 ms | 6.231 ms | 0.772 ms | 5.324 ms | 0.969 ms |
| 1 | `D_def` | 54.053 ms | 9.327 ms | 6.414 ms | 0.794 ms | 5.434 ms | 0.982 ms |
| 2 | `D_def` | 53.619 ms | 9.269 ms | 6.351 ms | 0.780 ms | 5.394 ms | 0.977 ms |
| 2 | `C_def` | 50.039 ms | 6.357 ms | 6.336 ms | 0.776 ms | 5.370 ms | 0.973 ms |
| 2 | `B_def` | 53.072 ms | 6.388 ms | 8.684 ms | 0.781 ms | 5.371 ms | 0.976 ms |
| 2 | `A_def` | 52.369 ms | 6.338 ms | 8.367 ms | — | 5.389 ms | 0.978 ms |
| 1 | `A_uber` | 54.051 ms | 5.892 ms | 8.446 ms | — | 5.448 ms | 1.046 ms |
| 1 | `B_uber` | 53.030 ms | 5.926 ms | 8.866 ms | 0.697 ms | 5.460 ms | 0.985 ms |
| 1 | `C_uber` | 50.434 ms | 5.886 ms | 6.494 ms | 0.690 ms | 5.476 ms | 0.981 ms |
| 1 | `D_uber` | 53.430 ms | 8.885 ms | 6.504 ms | 0.695 ms | 5.454 ms | 0.982 ms |
| 2 | `D_uber` | 53.776 ms | 8.913 ms | 6.509 ms | 0.695 ms | 5.474 ms | 0.976 ms |
| 2 | `C_uber` | 50.446 ms | 5.930 ms | 6.487 ms | 0.702 ms | 5.475 ms | 0.982 ms |
| 2 | `B_uber` | 52.688 ms | 5.910 ms | 8.887 ms | 0.694 ms | 5.447 ms | 0.980 ms |
| 2 | `A_uber` | 57.485 ms | 6.895 ms | 9.270 ms | — | 5.826 ms | 1.051 ms |

#### D. Quarry `xctrace` (16 runs — all 99.3–99.5 % Maximum state)

| round | config | Max % | `F0` p50 | `C0` p50 | GPU busy p50 | `pyr` ctrl | frames |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `A_def` | 99.4 % | 6.392 ms | 15.575 ms | 50.661 ms | 1.180 ms | 66 |
| 1 | `B_def` | 99.4 % | 6.414 ms | 16.010 ms | 50.580 ms | 1.180 ms | 64 |
| 1 | `C_def` | 99.5 % | 6.401 ms | 15.919 ms | 49.166 ms | 1.178 ms | 67 |
| 1 | `D_def` | 99.4 % | 9.267 ms | 15.980 ms | 52.040 ms | 1.178 ms | 65 |
| 2 | `D_def` | 99.4 % | 9.306 ms | 15.991 ms | 52.156 ms | 1.178 ms | 66 |
| 2 | `C_def` | 99.4 % | 6.407 ms | 15.979 ms | 49.316 ms | 1.178 ms | 67 |
| 2 | `B_def` | 99.3 % | 6.403 ms | 16.223 ms | 51.746 ms | 1.179 ms | 65 |
| 2 | `A_def` | 99.5 % | 6.387 ms | 15.253 ms | 49.782 ms | 1.177 ms | 66 |
| 1 | `A_uber` | 99.4 % | 3.501 ms | 22.471 ms | 48.839 ms | 1.179 ms | 69 |
| 1 | `B_uber` | 99.3 % | 3.530 ms | 23.185 ms | 50.509 ms | 1.177 ms | 67 |
| 1 | `C_uber` | 99.4 % | 3.601 ms | 23.263 ms | 47.825 ms | 1.181 ms | 68 |
| 1 | `D_uber` | 99.5 % | 3.541 ms | 26.253 ms | 50.747 ms | 1.179 ms | 67 |
| 2 | `D_uber` | 99.4 % | 3.520 ms | 26.124 ms | 51.871 ms | 1.179 ms | 66 |
| 2 | `C_uber` | 99.4 % | 3.488 ms | 23.286 ms | 48.098 ms | 1.177 ms | 69 |
| 2 | `B_uber` | 99.4 % | 3.538 ms | 23.458 ms | 50.243 ms | 1.181 ms | 65 |
| 2 | `A_uber` | 99.3 % | 3.553 ms | 22.514 ms | 49.050 ms | 1.178 ms | 65 |

---

### 1.5 Reads per ray, hit mip distribution, and history rejection (Sponza 4K)

Instrumented a patched APFS clone of `sponzacone-deferred`'s `material-lighting.uber` (`94a94a09a5c27b0e.msl`) to pack `(reads, 64 + status * 8 + hit_mip, roughness)` into the `RGBu11u11u10` `Lit` target and read it back via `GET /screenshots?sink=0&target=Lit&format=raw` (sampling every 4th pixel = 1,954,560 opaque pixels). Tested both with coarse hits enabled (shipping code) and with coarse hits disabled (`if (level == 0)` only):

| config & roughness bucket | opaque px (1/4 sample) | marched rays | mean reads / ray | p50 / p90 | march miss % | hist accept | hist reject % | accepted hits by mip `[0, 1, 2, 3, 4]` |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | --- |
| **`B` (32, r<0.4)** `0.0–0.2` | 34,522 | 28,670 | **28.00** | 32 / 32 | 74.5 % | 7,037 | 3.7 % | `[6603, 232, 89, 93, 20]` |
| **`B` (32, r<0.4)** `0.2–0.4` | 85,749 | 72,364 | **28.67** | 32 / 32 | 80.0 % | 13,783 | 4.7 % | `[7987, 1432, 1082, 1040, 2242]` |
| **`B` (32, r<0.4)** *all traced* | 111,676 | 101,034 | **28.48** | 32 / 32 | 78.5 % | 20,820 | 4.4 % | `[14590, 1664, 1171, 1133, 2262]` |
| **`B_r07` (32, r<0.7)** `0.4–0.7` *(coarse ON)* | 500,557 | 276,982 | **26.14** | 32 / 32 | 68.2 % | **85,214** | 3.3 % | `[34688, 5483, 8258, 10136, 26649]` |
| **`nocoarse` (32, r<0.7)** `0.4–0.7` *(coarse OFF)* | 500,557 | 276,982 | **27.81** | 32 / 32 | 74.1 % | 68,693 | 4.1 % | `[68693, 0, 0, 0, 0]` |
| **`D` (16, r<0.7)** `0.0–0.2` *(coarse ON)* | 34,522 | 28,670 | **15.15** | 16 / 16 | 87.3 % | **3,537** | 3.1 % | `[3499, 35, 3, 0, 0]` |
| **`D` (16, r<0.7)** `0.2–0.4` *(coarse ON)* | 85,749 | 73,616 | **15.22** | 16 / 16 | 88.2 % | 8,378 | 3.9 % | `[6130, 1041, 617, 329, 261]` |
| **`D` (16, r<0.7)** `0.4–0.7` *(coarse ON)* | 500,557 | 276,982 | **14.54** | 16 / 16 | 77.7 % | **60,151** | 2.6 % | `[24457, 4600, 7013, 8140, 15941]` |
| **`D` (16, r<0.7)** *all traced* *(coarse ON)* | 582,039 | 379,268 | **14.72** | 16 / 16 | 80.5 % | 72,066 | 2.8 % | `[34086, 5676, 7633, 8469, 16202]` |
| **`nocoarse` (16, r<0.7)** `0.4–0.7` *(coarse OFF)* | 500,557 | 276,982 | **15.13** | 16 / 16 | 85.7 % | 38,165 | 3.8 % | `[38165, 0, 0, 0, 0]` |
| **`nocoarse` (16, r<0.7)** *all traced* *(coarse OFF)* | 582,039 | 379,268 | **15.16** | 16 / 16 | 86.6 % | 48,784 | 3.9 % | `[48784, 0, 0, 0, 0]` |

**History rejection by hit mip in `D` (`16, r<0.7`):**
- Mip 0: `1,897 / 35,983` = **5.27 %**
- Mip 1: `25 / 5,701` = **0.44 %**
- Mip 2: `63 / 7,696` = **0.82 %**
- Mip 3: `66 / 8,535` = **0.77 %**
- Mip 4: `38 / 16,240` = **0.23 %**

Key takeaways from the probe:
1. Raising `max-roughness` from `0.4 → 0.7` multiplies marched rays by **3.75×** on Sponza (`101k → 379k`, growing traced opaque pixels from `5.7 %` to `29.8 %`).
2. **Coarse hits save only 0.59 reads/ray (−3.9 %) at 16 steps (`15.13 → 14.54`) and 1.67 reads/ray (−6.0 %) at 32 steps (`27.81 → 26.14`) on `0.4–0.7` roughness**, because **78–80 % of marched rays miss and burn all 16/32 steps** (`p50 = 16 / 32`).
3. Coarse hits **dramatically improve rough hit rate** (`+57.6 %` at 16 steps: `38.2k → 60.2k`, with `59.3 %` of hits landing at mips 1–4) and have **10× lower** history rejection than mip 0.
4. Cutting `max-steps` from `32 → 16` **cuts accepted hits on mirror/near-mirror surfaces (`0.0–0.2`) in half** (`7,037 → 3,537`, miss rate `74.5 % → 87.3 %`).

---

## 2. What the image shows

### Saved screenshots (`$S/cone-shots/`)

Full 4K PNGs:
- `sponza_A_deferred.png`, `sponza_B_deferred.png`, `sponza_C_deferred.png`, `sponza_D1_deferred.png`, `sponza_D2_deferred.png`
- `quarry_A_deferred.png`, `quarry_B_deferred.png`, `quarry_C_deferred.png`, `quarry_D1_deferred.png`, `quarry_D2_deferred.png`

Diagnostic side-by-side crops (`$S/cone-shots/crops/`):
- `sponza_floor_ACD.png` (`4K x=1050..1730, y=1430..2030`)
- `sponza_vase_floor_ACD.png` (`4K x=1050..1670, y=1250..1870`)
- `sponza_arches_ACD.png` (`4K x=1200..2280, y=480..1160`)
- `sponza_goldhem_ABC.png` (`4K x=1020..1340, y=1450..1870` — isolates `A` vs `B` vs `C` on the metallic gold hem)
- `quarry_water_ACD.png` (`4K x=100..1400, y=920..1560`)
- `quarry_water_closeup_ACD.png` (`4K x=350..950, y=960..1380`)
- `quarry_water_ABC.png` (`4K x=350..950, y=960..1380` — isolates `A` vs `B` vs `C` on the Quarry water surface)
- `quarry_rocks_ACD.png` (`4K x=100..1300, y=350..950`)

### Image differences (`pngdiff.py`)

| scene | pair | whole-image ratio | per-channel [R, G, B] | mean abs diff | max diff | pixels > 8 |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| **Sponza** | `D2 vs D1` *(temporal stability)* | 0.9972 | [0.9969, 0.9974, 0.9972] | **0.439** | **99** | **0.966 %** |
| **Sponza** | `A vs C` *(pyr + cone + cap 16, r<0.4)* | 0.9974 | [0.9951, 0.9972, 1.0004] | 1.277 | 212 | 5.442 % |
| **Sponza** | `C vs D` *(r 0.4 → 0.7)* | 1.0002 | [1.0022, 0.9994, 0.9987] | 1.353 | 166 | 5.722 % |
| **Sponza** | `A vs D` *(net change)* | 0.9976 | [0.9973, 0.9966, 0.9991] | 1.407 | 212 | 6.103 % |
| **Quarry** | `D2 vs D1` *(temporal stability)* | 1.0018 | [1.0012, 1.0018, 1.0023] | **1.603** | 223 | **5.601 %** |
| **Quarry** | `A vs C` *(pyr + cone + cap 16, r<0.4)* | 1.0087 | [1.0058, 1.0082, 1.0121] | 2.387 | 222 | 7.154 % |
| **Quarry** | `C vs D` *(r 0.4 → 0.7)* | 0.9971 | [0.9981, 0.9971, 0.9962] | 2.590 | 223 | 9.640 % |
| **Quarry** | `A vs D` *(net change)* | 1.0058 | [1.0039, 1.0053, 1.0083] | 3.073 | 223 | 11.495 % |

### Visual inspection findings (from inspecting the full frames and 1:1 crops)

1. **Glossy floors & distance-dependent blur (`sponza_floor_ACD.png`):** Yes, subtly and cleanly. On the shadowed marble floor tiles just below the sunlight strip (`x=1050..1730, y=1430..2030`), `D` adds a soft, warm blurred bounce/reflection of the sunlit floor that fades smoothly with distance toward the foreground camera, without the crisp per-pixel sparkle of sharp `previous_lit` fetches. On Quarry's rough cliff rock (`quarry_rocks_ACD.png`), however, the difference between `C` and `D` is barely perceptible despite costing `+2.9 ms` (`+47–51 %` on opaque material evaluation).
2. **Mirror-like pixels (`roughness ≈ 0`):** Sharp where rays hit within `max_steps` — near-shore Quarry water right next to the foam/cliff (`quarry_water_closeup_ACD.png`, top) and the lower edge of the Sponza gold curtain hem (`sponza_goldhem_ABC.png`) stay crisp because `light_level < 1` blends directly from `previous_lit`.
3. **Serious regression on mirror/low-roughness reflections caused by `max-steps = 16` (`B → C`, NOT cone tracing):**
   - **Quarry water (`quarry_water_ABC.png`):** In **A** and **B** (both 32 steps), the brown/grey cliff reflection stretches smoothly across the rippled water (`stage.transparent` runs SSR on the entire lower half of the frame). In **C** and **D** (16 steps), the mid-to-far cliff reflection **cuts off abruptly halfway from shore**, collapsing to the blue-grey sky cubemap with noisy, stippled/speckled cutoff islands along wave ripples (`A vs C` `mean_maxch = 17.99` on water tile `(720, 1272)`!).
   - **Sponza metallic gold curtain hem (`sponza_goldhem_ABC.png`):** In **A** and **B** (both 32 steps), the gold hem at the bottom of the blue curtain reflects the bright sunlit courtyard evenly. In **C** and **D** (16 steps), the upper half of the gold hem **drops to near-black with harsh pixel speckling** (`max = 203–212`), because those mirror rays run out of steps before reaching the sunlit floor.
   - Comparing `A | B | C` proves **100 % of both regressions come from `max-steps = 16`**, not from the cone/pyramid or coarse hits.
4. **Foreground-to-background bleeding at depth edges:** None visible. Columns, flower vases, hanging banners (`sponza_arches_ACD.png`, `sponza_vase_floor_ACD.png`), and the Quarry rock-to-water shoreline show clean edges with no bright haloing leaking onto occluded dark backgrounds.
5. **Rough surfaces losing reflections from coarse-hit history rejection:** None — the probe confirms coarse hits have **0.23–0.82 %** history rejection (10× lower than mip 0's 5.27 %) and **increase** accepted hits on `0.4–0.7` surfaces by `+57.6 %` at 16 steps.
6. **Blocky or flickering reflections (`D2 vs D1`):** None. `D2 vs D1` matches the baseline Surfel GI run-to-run noise floor on both Sponza (`0.439`, `max 99`, `0.97 %` vs baseline `0.40`, `max 83–105`, `0.82–0.97 %`) and Quarry (`1.603`, `5.60 %` vs baseline `1.45–2.54`, `4.2–8.6 %`), and Jimenez's 13-tap pyramid + trilinear read shows no blocky mip transitions.

---

## 3. Conclusion

1. **At the old `max-roughness = 0.4` cutoff (`C`), cone-traced reflections are cost-neutral on Sponza (`−0.08 ms` `deferred`, `−0.03 ms` `uber`) and faster on Quarry (`−1.9 to −2.4 ms` total GPU busy via `stage.transparent` water) — *only* because the 16-step cap (`−0.72 ms` Sponza, `−2.33 ms` Quarry water) pays for the `0.59–0.70 ms` light pyramid, at the price of visibly breaking long mirror reflections on water and metal.**
2. **At the new default `max-roughness = 0.7` (`D`), cone-traced reflections are a significant net regression on both scenes:**
   - **Sponza:** `+1.42 ms` (`deferred` GPU busy `26.40 → 27.82 ms`) / `+1.39 ms` (`uber` `25.12 → 26.51 ms`).
   - **Quarry:** `+2.88–2.91 ms` on opaque material evaluation (`deferred` `F0` `6.39 → 9.29 ms`, `uber` `C0` `22.49 → 26.19 ms`), yielding `+1.88 ms` (`deferred`) / `+2.37 ms` (`uber`) net GPU busy even after the `−2.33 ms` water-reflection truncation.
3. **Why rough tracing costs so much (`+1.40 ms` Sponza, `+2.90 ms` Quarry):** Raising `max-roughness` from `0.4 → 0.7` expands traced rays **3.75×** on Sponza (and covers most of Quarry's rocks/dirt/foliage). Coarse hits work well for *hit rate* (`+58 %` accepted rough hits at 16 steps), **not for performance** (−3.9 % reads/ray), because **78–80 % of marched rays miss and burn every single step up to `max_steps`**, dragging their entire SIMD32 wave along in lockstep.

---

## 4. Anything that went wrong or that I'd change

### What went wrong
- **Default `max-steps = 16` visibly breaks mirror reflections (`roughness < 0.2`)** on both scenes (Quarry water loses its mid-to-far cliff reflection with speckled cutoffs; Sponza's gold curtain hem turns black/speckled). `A | B | C` proves 32 steps (`B`) preserves both cleanly.
- **Default `max-roughness = 0.7` costs `+1.4–2.9 ms` at full 4K** while delivering nearly invisible differences on Quarry's rough rocks (`quarry_rocks_ACD.png`).
- **`reflection-light-pyramid` costs `0.59–0.70 ms` real GPU time (`0.70–0.81 ms` stage metric)** — very steep for a half-res-and-smaller pyramid — because mips 1–5 (`reflection-light-pyramid-level.besl`) execute **36 storage loads per texel** across 5 separate dispatches.

### What I'd change (ranked by payoff)

1. **Scale `max_steps` (and starting mip level / `max_distance`) inversely with roughness — don't use one flat 16-step cap for mirrors and rough rock.**
   - Mirror rays (`roughness < 0.15`) need **32 steps** (starting at `level = 0`) so water and metallic trim keep full-range reflections without speckled cutoffs.
   - Rough rays (`roughness 0.3–0.7`) have wide cones that blur into the environment after a few meters anyway: give them **8–12 steps**, start at **`level = 1` or `2`** (instead of wasting steps climbing from `level = 0`), and shorten **`max_distance`** (e.g., `mix(32.0, 6.0, roughness)`) and **`mirror_reach = 0.0`** so misses hit `t >= 1.0` in 4–6 steps instead of burning all 16.
2. **Keep default `render.reflections.max-roughness` at `0.4` (or `0.5`) until SSR moves to half resolution.**
   - Tracing `0.4–0.7` at full 4K inside a 96-register shader costs `+1.4 ms` on Sponza and `+2.9 ms` on Quarry. Moving SSR into a **dedicated half-resolution pass** (4× fewer rays, ~60 regs / 2× occupancy) is what makes `max-roughness = 0.7` affordable (`~0.35–0.70 ms` instead of `+1.4–2.9 ms`), and also removes the `+16 B` spill regression in `uber` compute.
3. **Optimize `reflection-light-pyramid-level.besl` (`0.59–0.70 ms → ~0.15–0.25 ms`).**
   - Replace the 36 storage loads per texel in mips 1–5 with hardware bilinear texture sampling (matching mip 0's 13 bilinear taps) or a single 16×16 workgroup-memory dispatch building mips 1–5 in one pass (matching `occlusion-pyramid`), eliminating 4 dispatch boundaries and 3× redundant loads.
