# Reflection reach at 4K (full depth-pyramid mip chain)

Evaluation of the full min-depth-pyramid mip chain (`viewer-reach-release`, climbing to mip 10 at 4K + FMA cell center + default `max-roughness = 0.5`) against the mip-4-capped control (`viewer-cap4-release`, identical pyramid and level pass, march cap held at mip 4). Apple M4, 3840 × 2036 native resolution, Surfel GI, locked Maximum clocks (`--unattended=60`), release builds, debug views off. Profiling only; no engine code was modified.

Configurations tested:
- **P (`cap4`):** `viewer-cap4-release`, defaults (`16` steps, `max-roughness = 0.5`, march capped at mip 4).
- **Q (`reach`):** `viewer-reach-release`, defaults (`16` steps, `max-roughness = 0.5`, march climbs to last mip).
- **R (`reach 32`):** `viewer-reach-release --render.reflections.max-steps=32` (`max-roughness = 0.5`).
- **S04 (`reach r0.4`):** `viewer-reach-release --render.reflections.max-roughness=0.4` (`16` steps; rough check against last report's `C`).

---

## 1. Numbers first

### 1.1 Compiler statistics (`pipeline_statistics`)

Measured on the baked `cap4` and `reach` shaders (`--tile-formats rgba8srgb,r32u,rg11b10f,r32u,r32u,rgba8` for deferred fragment shaders) and dry-run intercepted `depth-pyramid-level.besl`:

| shader | temp regs | const regs | spilled | const spill | insts | ALU | tex reads | dev loads | regalloc Sp/Rl |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **CAP4** `material-lighting.uber` | 96 | 95 | 64 B | 80 B | 3,834 | 3,268 | 49 | 35 | 23 / 24 |
| **REACH** `material-lighting.uber` | **96** | **94** | **64 B** | 80 B | **3,834** | **3,268** | **49** | 35 | 23 / 24 |
| **CAP4** `material-evaluation-opaque.uber` | 96 | 92 | 64 B | 64 B | 5,327 | 4,599 | 50 | 72 | 18 / 25 |
| **REACH** `material-evaluation-opaque.uber` | **96** | **92** | **64 B** | 64 B | **5,327** | **4,599** | **50** | 72 | 18 / 25 |
| **REACH** `depth-pyramid-level.besl` | 14 | 15 | 0 B | 48 B | 89 | 53 | 1 | 0 | 0 / 0 |

`cap4` and `reach` compile to identical register/spill/instruction counts (`−6` insts vs the previous cone build's `3,840` from the FMA cell-center read), so `P` vs `Q` isolates the pure dynamic effect of climbing past mip 4 with zero compiler perturbation.

---

### 1.2 Sponza 4K — Summary (means of 2 interleaved locked-clock rounds)

| metric (Sponza 4K, Surfel GI) | P (`cap4`, 16, r<0.5) | Q (`reach`, 16, r<0.5) | R (`reach`, 32, r<0.5) | S04 (`reach`, 16, r<0.4) | Δ P→Q (reach) | Δ Q→R (16→32) | Δ S04→Q (0.4→0.5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`deferred` opaque pass (`xctrace` `F0`)** | **6.905 ms** | **6.964 ms** | **7.769 ms** | **6.810 ms** | +0.059 ms | **+0.805 ms** | +0.154 ms |
| ↳ `deferred` lighting (`F0 − stub_minimal` `2.900 ms`) | 4.005 ms | 4.064 ms | **4.869 ms** | 3.910 ms | +0.059 ms | **+0.805 ms** | +0.154 ms |
| **`deferred` `stage.material-evaluation`** | 6.858 ms | 6.879 ms | 7.665 ms | 6.739 ms | +0.021 ms | +0.786 ms | +0.140 ms |
| **`deferred` `stage.min-depth-pyramid`** | 0.577 ms | 0.576 ms | 0.561 ms | 0.567 ms | −0.001 ms | — | — |
| **`deferred` total GPU busy (`xctrace`)** | 26.685 ms | 26.888 ms | 27.669 ms | 26.560 ms | +0.203 ms | **+0.782 ms** | +0.328 ms |
| **`deferred` frame p50 (`/metrics`)** | 26.512 ms | 26.502 ms | 27.270 ms | 26.347 ms | −0.010 ms | **+0.768 ms** | +0.155 ms |
| **`uber` merged compute (`xctrace` `C0`)** | **21.522 ms** | **21.506 ms** | **22.166 ms** | **21.263 ms** | **−0.016 ms** | **+0.660 ms** | +0.243 ms |
| ↳ `uber` lighting (`C0 − uber_surface_real` `18.080 ms`) | 3.442 ms | 3.426 ms | **4.086 ms** | 3.183 ms | −0.016 ms | **+0.660 ms** | +0.243 ms |
| **`uber` `stage.material-evaluation`** | 5.727 ms | 5.753 ms | 6.503 ms | 5.606 ms | +0.026 ms | +0.750 ms | +0.147 ms |
| **`uber` total GPU busy (`xctrace`)** | 25.432 ms | 25.508 ms | 26.096 ms | 25.276 ms | +0.076 ms | **+0.588 ms** | +0.232 ms |
| **`uber` frame p50 (`/metrics`)** | 25.337 ms | 25.438 ms | 26.121 ms | 25.107 ms | +0.102 ms | **+0.683 ms** | +0.331 ms |

**`min-depth-pyramid` & the 9 `depth-pyramid-level` dispatches in `xctrace`:** A dedicated `xctrace` trace of Sponza `Q_def` shows the entire `min-depth-pyramid` stage — base mip 0–4 build plus all 9 `depth-pyramid-level` dispatches — remains fused inside **one single Metal 4 compute encoder** (`0.617–0.624 ms` real GPU time in `xctrace`, `0.56–0.58 ms` stage metric on Sponza and `0.60–0.62 ms` on Quarry). Compared to the earlier `0.49 ms` stage metric prior to the level pass, the 9 extra dispatches add **~0.08 ms** total (~9 µs per dispatch, zero extra encoder boundaries).

**Rough check `S04` vs previous report's `C` (cone build, 16 steps, `r < 0.4`):** `S04` `deferred` `F0` is `6.810 ms` vs previous report's `C = 6.947 ms` (−0.14 ms, noting Sponza's rebuilt `sponza.sh` uses the viewer's default aisle camera `-9,2,-1` rather than `-10,2,0`, and `deferred` `stage.material-evaluation` is `6.739` vs `6.977 ms`).

---

### 1.3 Quarry 4K — Summary (means of 2 interleaved locked-clock rounds)

| metric (Quarry 4K, Surfel GI) | P (`cap4`, 16, r<0.5) | Q (`reach`, 16, r<0.5) | R (`reach`, 32, r<0.5) | S04 (`reach`, 16, r<0.4) | Δ P→Q (reach) | Δ Q→R (16→32) | Δ S04→Q (0.4→0.5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`deferred` opaque pass (`xctrace` `F0`)** | 6.414 ms | 6.402 ms | 6.446 ms | 6.402 ms | −0.012 ms | +0.044 ms | 0.000 ms |
| **`deferred` water compute (`xctrace` `C1`)** | **5.931 ms** | **5.898 ms** | **8.097 ms** | **5.896 ms** | **−0.033 ms** | **+2.198 ms** | +0.003 ms |
| **`deferred` `stage.material-evaluation`** | 6.352 ms | 6.351 ms | 6.346 ms | 6.346 ms | −0.001 ms | −0.004 ms | +0.005 ms |
| **`deferred` `stage.transparent` (water)** | **6.293 ms** | **6.270 ms** | **8.401 ms** | **6.261 ms** | **−0.023 ms** | **+2.130 ms** | +0.009 ms |
| **`deferred` `stage.min-depth-pyramid`** | 0.608 ms | 0.610 ms | 0.614 ms | 0.611 ms | +0.003 ms | — | — |
| **`deferred` total GPU busy (`xctrace`)** | 49.421 ms | 49.534 ms | **51.702 ms** | 49.482 ms | +0.113 ms | **+2.167 ms** | +0.052 ms |
| **`deferred` frame p50 (`/metrics`)** | 50.587 ms | 50.120 ms | **52.711 ms** | 50.525 ms | −0.466 ms | **+2.590 ms** | −0.405 ms |
| **`uber` merged compute (`xctrace` `C0`)** | 23.388 ms | 23.332 ms | 23.347 ms | 23.384 ms | −0.056 ms | +0.015 ms | −0.052 ms |
| **`uber` water compute (`xctrace` `C1`)** | **5.930 ms** | **5.904 ms** | **8.035 ms** | **5.891 ms** | **−0.025 ms** | **+2.131 ms** | +0.013 ms |
| **`uber` `stage.material-evaluation`** | 5.820 ms | 5.800 ms | 5.830 ms | 5.801 ms | −0.019 ms | +0.030 ms | −0.001 ms |
| **`uber` `stage.transparent` (water)** | **6.406 ms** | **6.370 ms** | **8.514 ms** | **6.371 ms** | **−0.036 ms** | **+2.144 ms** | −0.002 ms |
| **`uber` total GPU busy (`xctrace`)** | 48.755 ms | 48.005 ms | **50.646 ms** | 48.082 ms | −0.750 ms | **+2.641 ms** | −0.076 ms |
| **`uber` frame p50 (`/metrics`)** | 49.994 ms | 49.104 ms | **51.476 ms** | 49.672 ms | −0.890 ms | **+2.372 ms** | −0.568 ms |

Lowering the default `max-roughness` from `0.7` to `0.5` completely eliminated the `+2.98 ms` Quarry rock penalty from the previous build (`Q` `mat = 6.351 ms` vs `S04` `6.346 ms` — `+0.005 ms`, down from `9.30 ms` at `0.7`).

---

### 1.4 Every individual run (all 66 runs, `--unattended=60`)

#### A. Sponza `/metrics` (16 runs)

| round | config | `frame` p50 | `stage.material-evaluation` | `stage.min-depth-pyramid` | `stage.reflection-light-pyramid` | `stage.max-depth-pyramid` (ctrl) |
| :---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `P_def` | 26.552 ms | 6.847 ms | 0.576 ms | 0.805 ms | 0.966 ms |
| 1 | `Q_def` | 26.574 ms | 6.870 ms | 0.577 ms | 0.811 ms | 0.968 ms |
| 1 | `R_def` | 27.311 ms | 7.657 ms | 0.554 ms | 0.820 ms | 0.971 ms |
| 1 | `S04_def` | 26.311 ms | 6.738 ms | 0.577 ms | 0.804 ms | 0.967 ms |
| 2 | `S04_def` | 26.382 ms | 6.740 ms | 0.556 ms | 0.822 ms | 0.970 ms |
| 2 | `R_def` | 27.230 ms | 7.674 ms | 0.569 ms | 0.815 ms | 0.968 ms |
| 2 | `Q_def` | 26.429 ms | 6.888 ms | 0.575 ms | 0.806 ms | 0.967 ms |
| 2 | `P_def` | 26.473 ms | 6.869 ms | 0.578 ms | 0.804 ms | 0.967 ms |
| 1 | `P_uber` | 25.399 ms | 5.724 ms | 0.470 ms | 0.703 ms | 1.044 ms |
| 1 | `Q_uber` | 25.523 ms | 5.746 ms | 0.555 ms | 0.703 ms | 0.971 ms |
| 1 | `R_uber` | 26.114 ms | 6.502 ms | 0.557 ms | 0.706 ms | 0.971 ms |
| 1 | `S04_uber` | 25.123 ms | 5.610 ms | 0.578 ms | 0.694 ms | 0.966 ms |
| 2 | `S04_uber` | 25.092 ms | 5.603 ms | 0.577 ms | 0.697 ms | 0.963 ms |
| 2 | `R_uber` | 26.129 ms | 6.504 ms | 0.556 ms | 0.705 ms | 0.971 ms |
| 2 | `Q_uber` | 25.354 ms | 5.760 ms | 0.566 ms | 0.700 ms | 0.968 ms |
| 2 | `P_uber` | 25.274 ms | 5.730 ms | 0.556 ms | 0.703 ms | 0.968 ms |

#### B. Sponza `xctrace` (18 runs — all 99.0–99.5 % Maximum state)

| round | config | Max % | `F0` p50 | `C0` p50 | GPU busy p50 | `pyr` ctrl | frames |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `P_def` | 99.4 % | 6.903 ms | 15.211 ms | 26.631 ms | 1.091 ms | 130 |
| 1 | `Q_def` | 99.4 % | 7.004 ms | 15.500 ms | 27.174 ms | 1.099 ms | 122 |
| 1 | `R_def` | 99.5 % | 7.821 ms | 15.433 ms | 27.869 ms | 1.095 ms | 118 |
| 1 | `S04_def` | 99.5 % | 6.838 ms | 15.315 ms | 26.658 ms | 1.094 ms | 123 |
| 2 | `S04_def` | 99.4 % | 6.782 ms | 15.252 ms | 26.462 ms | 1.091 ms | 124 |
| 2 | `R_def` | 99.4 % | 7.717 ms | 15.192 ms | 27.469 ms | 1.091 ms | 121 |
| 2 | `Q_def` | 99.4 % | 6.925 ms | 15.171 ms | 26.602 ms | 1.090 ms | 124 |
| 2 | `P_def` | 99.4 % | 6.907 ms | 15.301 ms | 26.739 ms | 1.088 ms | 124 |
| — | `reach_def_stub` (`stub_minimal`) | 99.0 % | **2.900 ms** | 15.204 ms | 22.594 ms | 1.090 ms | 146 |
| 1 | `P_uber` | 99.4 % | 0.592 ms | 21.522 ms | 25.430 ms | 1.092 ms | 130 |
| 1 | `Q_uber` | 99.4 % | 0.588 ms | 21.532 ms | 25.608 ms | 1.088 ms | 129 |
| 1 | `R_uber` | 99.5 % | 0.600 ms | 22.159 ms | 26.075 ms | 1.092 ms | 126 |
| 1 | `S04_uber` | 99.4 % | 0.593 ms | 21.273 ms | 25.291 ms | 1.092 ms | 130 |
| 2 | `S04_uber` | 99.4 % | 0.588 ms | 21.253 ms | 25.262 ms | 1.089 ms | 131 |
| 2 | `R_uber` | 99.4 % | 0.589 ms | 22.172 ms | 26.117 ms | 1.089 ms | 126 |
| 2 | `Q_uber` | 99.4 % | 0.590 ms | 21.480 ms | 25.409 ms | 1.091 ms | 130 |
| 2 | `P_uber` | 99.4 % | 0.589 ms | 21.521 ms | 25.434 ms | 1.090 ms | 129 |
| — | `reach_uber_surf` (`uber_surface_real`) | 99.4 % | 0.593 ms | **18.080 ms** | 22.071 ms | 1.091 ms | 148 |

#### C. Quarry `/metrics` (16 runs)

| round | config | `frame` p50 | `stage.material-evaluation` | `stage.transparent` | `stage.min-depth-pyramid` | `stage.reflection-light-pyramid` | `stage.max-depth-pyramid` (ctrl) |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `P_def` | 50.589 ms | 6.360 ms | 6.293 ms | 0.602 ms | 0.783 ms | 0.969 ms |
| 1 | `Q_def` | 50.565 ms | 6.355 ms | 6.275 ms | 0.605 ms | 0.779 ms | 0.970 ms |
| 1 | `R_def` | 52.704 ms | 6.344 ms | 8.402 ms | 0.609 ms | 0.779 ms | 0.971 ms |
| 1 | `S04_def` | 50.518 ms | 6.351 ms | 6.259 ms | 0.609 ms | 0.778 ms | 0.971 ms |
| 2 | `S04_def` | 50.532 ms | 6.341 ms | 6.263 ms | 0.613 ms | 0.778 ms | 0.969 ms |
| 2 | `R_def` | 52.718 ms | 6.348 ms | 8.399 ms | 0.618 ms | 0.779 ms | 0.971 ms |
| 2 | `Q_def` | 49.676 ms | 6.346 ms | 6.266 ms | 0.616 ms | 0.781 ms | 0.972 ms |
| 2 | `P_def` | 50.584 ms | 6.344 ms | 6.293 ms | 0.613 ms | 0.779 ms | 0.972 ms |
| 1 | `P_uber` | 49.853 ms | 5.813 ms | 6.409 ms | 0.622 ms | 0.690 ms | 0.971 ms |
| 1 | `Q_uber` | 48.428 ms | 5.803 ms | 6.369 ms | 0.620 ms | 0.691 ms | 0.972 ms |
| 1 | `R_uber` | 51.000 ms | 5.827 ms | 8.507 ms | 0.612 ms | 0.698 ms | 0.972 ms |
| 1 | `S04_uber` | 49.750 ms | 5.796 ms | 6.368 ms | 0.606 ms | 0.694 ms | 0.974 ms |
| 2 | `S04_uber` | 49.593 ms | 5.806 ms | 6.375 ms | 0.613 ms | 0.690 ms | 0.971 ms |
| 2 | `R_uber` | 51.951 ms | 5.833 ms | 8.521 ms | 0.611 ms | 0.699 ms | 0.972 ms |
| 2 | `Q_uber` | 49.780 ms | 5.798 ms | 6.370 ms | 0.613 ms | 0.696 ms | 0.971 ms |
| 2 | `P_uber` | 50.135 ms | 5.826 ms | 6.403 ms | 0.615 ms | 0.693 ms | 0.973 ms |

#### D. Quarry `xctrace` (16 runs — all 99.3–99.5 % Maximum state)

| round | config | Max % | `F0` p50 | `C0` p50 | `C1` (water) p50 | GPU busy p50 | `pyr` ctrl | frames |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `P_def` | 99.4 % | 6.408 ms | 16.254 ms | 5.936 ms | 49.490 ms | 1.179 ms | 67 |
| 1 | `Q_def` | 99.4 % | 6.404 ms | 16.230 ms | 5.901 ms | 49.512 ms | 1.182 ms | 66 |
| 1 | `R_def` | 99.3 % | 6.483 ms | 16.405 ms | **8.159 ms** | 52.768 ms | 1.188 ms | 63 |
| 1 | `S04_def` | 99.4 % | 6.404 ms | 16.298 ms | 5.891 ms | 49.423 ms | 1.179 ms | 67 |
| 2 | `S04_def` | 99.4 % | 6.400 ms | 16.276 ms | 5.900 ms | 49.541 ms | 1.180 ms | 67 |
| 2 | `R_def` | 99.4 % | 6.409 ms | 15.986 ms | **8.034 ms** | 50.636 ms | 1.182 ms | 64 |
| 2 | `Q_def` | 99.4 % | 6.400 ms | 16.262 ms | 5.896 ms | 49.557 ms | 1.179 ms | 67 |
| 2 | `P_def` | 99.4 % | 6.421 ms | 15.914 ms | 5.927 ms | 49.352 ms | 1.180 ms | 67 |
| 1 | `P_uber` | 99.4 % | 3.559 ms | 23.521 ms | 5.931 ms | 48.932 ms | 1.183 ms | 68 |
| 1 | `Q_uber` | 99.5 % | 3.502 ms | 23.485 ms | 5.899 ms | 47.429 ms | 1.180 ms | 67 |
| 1 | `R_uber` | 99.4 % | 3.519 ms | 23.238 ms | **8.038 ms** | 50.197 ms | 1.183 ms | 64 |
| 1 | `S04_uber` | 99.5 % | 3.537 ms | 23.479 ms | 5.887 ms | 47.653 ms | 1.180 ms | 67 |
| 2 | `S04_uber` | 99.4 % | 3.508 ms | 23.288 ms | 5.895 ms | 48.511 ms | 1.178 ms | 68 |
| 2 | `R_uber` | 99.4 % | 3.553 ms | 23.456 ms | **8.033 ms** | 51.096 ms | 1.183 ms | 65 |
| 2 | `Q_uber` | 99.4 % | 3.526 ms | 23.179 ms | 5.910 ms | 48.582 ms | 1.180 ms | 67 |
| 2 | `P_uber` | 99.4 % | 3.515 ms | 23.255 ms | 5.929 ms | 48.578 ms | 1.185 ms | 67 |

---

### 1.5 Reach & reads-per-ray probe (Sponza 4K, exact `-10,2,0` courtyard camera)

Instrumented an APFS clone of `reach-deferred` (`67953872a03923ca.msl`) to record exact per-pixel Hi-Z reads, hit mip pair, history rejection, and whether misses exited early (`t >= 1.0`, `reads < max_steps`) or burned all steps (`reads == max_steps`). Sampled every 4th pixel of the exact `-10,2,0` courtyard camera used in `Cone-traced reflections 4K.md` (`marched = 28,670` in `0.0–0.2`, matching the previous report's `28,670` pixel-for-pixel!):

| config & roughness bucket | marched rays | mean reads | p50 / p90 | miss % | misses exited (`t>=1`) | misses burned all steps | hist reject | **accepted hits** | hits by mip pair `[0-1, 2-3, 4-5, 6-7, 8-9]` |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |
| *(prev report: `cap4` 32 steps)* `0.0–0.2` | 28,670 | 28.00 | 32 / 32 | 74.5 % | — | — | 267 | **7,037** | `[6835, 182, 20, 0, 0]` |
| **`P` (`cap4`, 16)** `0.0–0.2` | 28,670 | 15.15 | 16 / 16 | 87.3 % | **0** (0.0 %) | **25,022** (100.0 %) | 112 | **3,536** | `[3533, 3, 0, 0, 0]` |
| **`Q` (`reach`, 16)** `0.0–0.2` | 28,670 | 15.16 | 16 / 16 | 87.9 % | **68** (0.3 %) | **25,120** (99.7 %) | 93 | **3,389** (−4.2 %) | `[3368, 10, 11, 0, 0]` |
| **`R` (`reach`, 32)** `0.0–0.2` | 28,670 | 27.05 | 32 / 32 | 58.1 % | **872** (5.2 %) | **15,776** (94.8 %) | 322 | **11,700** (+245 % vs Q, **+66.3 % vs cap4-32!**) | `[8333, 1010, 2352, 5, 0]` |
| **`P` (`cap4`, 16)** `0.2–0.4` | 73,616 | 15.22 | 16 / 16 | 88.2 % | 0 (0.0 %) | 64,907 (100.0 %) | 343 | 8,366 | `[7165, 944, 257, 0, 0]` |
| **`Q` (`reach`, 16)** `0.2–0.4` | 73,616 | 15.21 | 16 / 16 | 87.7 % | 422 (0.7 %) | 64,157 (99.3 %) | 313 | 8,724 (+4.3 %) | `[7038, 896, 429, 361, 0]` |
| **`R` (`reach`, 32)** `0.2–0.4` | 73,616 | 26.79 | 32 / 32 | 57.4 % | 3,043 (7.2 %) | 39,189 (92.8 %) | 862 | **30,522** (3.5× Q!) | `[12885, 4346, 8347, 4944, 0]` |
| **`P` (`cap4`, 16)** `0.4–0.5` | 31,348 | 14.70 | 16 / 16 | 79.7 % | 0 (0.0 %) | 24,999 (100.0 %) | 236 | 6,113 | `[3941, 1473, 699, 0, 0]` |
| **`Q` (`reach`, 16)** `0.4–0.5` | 31,348 | 14.71 | 16 / 16 | 77.7 % | 201 (0.8 %) | 24,143 (99.2 %) | 207 | 6,797 (+11.2 %) | `[3842, 1486, 714, 730, 25]` |
| **`R` (`reach`, 32)** `0.4–0.5` | 31,348 | 24.16 | 28 / 32 | 46.8 % | 1,309 (8.9 %) | 13,375 (91.1 %) | 543 | **16,121** (2.4× Q!) | `[6495, 2550, 3160, 3817, 99]` |
| **`P` (`cap4`, 16)** *all traced (`r<0.5`)* | 133,634 | 15.09 | 16 / 16 | 86.0 % | **0** (0.0 %) | **114,928** (100.0 %) | 691 | 18,015 | `[14639, 2420, 956, 0, 0]` |
| **`Q` (`reach`, 16)** *all traced (`r<0.5`)* | 133,634 | 15.08 | 16 / 16 | 85.4 % | **691** (0.6 %) | **113,420** (99.4 %) | 613 | 18,910 (+5.0 %) | `[14248, 2392, 1154, 1091, 25]` |
| **`R` (`reach`, 32)** *all traced (`r<0.5`)* | 133,634 | 26.23 | 32 / 32 | 55.0 % | **5,224** (7.1 %) | **68,340** (92.9 %) | 1,727 | **58,343** (3.09× Q!) | `[27713, 7906, 13859, 8766, 99]` |

*(On the default `-9,2,-1` aisle camera, the pattern is identical: `0.0–0.2` accepted hits are `P = 4,619`, `Q = 4,199` [−9.1 %], `R = 10,947` [+161 %]; `98.95 %` of `Q` misses still burn all 16 steps.)*

---

## 2. What the image shows

### Saved screenshots (`$S/reach-shots/`)

Full 4K PNGs:
- `sponza_P_deferred.png`, `sponza_Q1_deferred.png`, `sponza_Q2_deferred.png`, `sponza_R_deferred.png` (captured from the `-10,2,0` courtyard camera so the gold curtain hem matches the previous report)
- `quarry_P_deferred.png`, `quarry_Q1_deferred.png`, `quarry_Q2_deferred.png`, `quarry_R_deferred.png`

Diagnostic `P | Q | R` crops (`$S/reach-shots/crops/`):
- `sponza_goldhem_PQR.png` (`4K x=1020..1340, y=1450..1870`)
- `sponza_floor_PQR.png` (`4K x=1050..1730, y=1430..2030`)
- `sponza_arches_PQR.png` (`4K x=1200..2280, y=480..1160`)
- `quarry_water_closeup_PQR.png` (`4K x=350..950, y=960..1380`)
- `quarry_water_wide_PQR.png` (`4K x=100..1400, y=920..1560`)
- `quarry_water_far_PQR.png` (`4K x=100..1700, y=1350..2010`)

### Image differences (`pngdiff.py`)

| scene | pair | whole-image ratio | per-channel [R, G, B] | mean abs diff | max diff | pixels > 8 |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| **Sponza** *(courtyard)* | `Q2 vs Q1` *(flicker check)* | 0.9934 | [0.9923, 0.9930, 0.9953] | **0.519** | **85** | **1.764 %** |
| **Sponza** *(courtyard)* | **`P vs Q`** *(cap4 → reach at 16)* | 1.0042 | [1.0046, 1.0043, 1.0038] | **0.588** | 163 | **2.318 %** |
| **Sponza** *(courtyard)* | **`Q vs R`** *(16 → 32 with reach)* | 0.9969 | [0.9977, 0.9964, 0.9965] | **0.598** | 170 | **1.911 %** |
| **Sponza** *(courtyard)* | `P vs R` | 1.0011 | [1.0023, 1.0006, 1.0003] | 0.622 | 170 | 2.304 % |
| **Quarry** | `Q2 vs Q1` *(flicker check)* | 1.0025 | [1.0019, 1.0024, 1.0030] | **1.178** | 203 | **4.401 %** |
| **Quarry** | **`P vs Q`** *(cap4 → reach at 16)* | 1.0008 | [1.0006, 1.0007, 1.0010] | **1.036** | 223 | **2.518 %** |
| **Quarry** | **`Q vs R`** *(16 → 32 with reach)* | **0.9892** | [0.9942, 0.9900, 0.9833] | **3.578** | 223 | **14.084 %** |
| **Quarry** | `P vs R` | 0.9899 | [0.9948, 0.9908, 0.9843] | 3.474 | 223 | 13.932 % |

### Visual inspection findings (from inspecting all 6 `P | Q | R` crops)

1. **Did Quarry's far cliff reflection come back at 16 steps (`Q`)? No.**
   - In `quarry_water_closeup_PQR.png` and `quarry_water_wide_PQR.png`, `Q` (middle) extends the speckled cutoff barely ~50 pixels further out from shore than `P` (left) and **still breaks into stippled patches before collapsing into flat sky cubemap** (`P vs Q` is below run-to-run noise: `1.036` vs `Q2 vs Q1 = 1.178`).
   - In `quarry_water_far_PQR.png` (foreground water, `y=1350..2010`), both `P` and `Q` show **zero** cliff reflection, whereas **`R` (right, 32 steps + full mip chain) restores the complete, smooth cliff reflection all the way to the bottom edge of the 4K screen** (`Q vs R`: **14.08 %** of pixels differ > 8).
2. **Did Sponza's upper metallic gold curtain hem come back at 16 steps (`Q`)? No.**
   - In `sponza_goldhem_PQR.png`, `P` (left) and `Q` (middle) both leave the upper half of the gold hem **pitch black with harsh pixel speckles** (in fact `Q` loses 4.2 % more `0.0–0.2` hits than `P`: `3,536 → 3,389`).
   - In **`R` (right, 32 steps + full mip chain)**, the entire metallic gold hem — plus the gold embroidered band above it — **comes back to bright, even gold**.
3. **New artifacts from far-reaching rays (`Q` and `R`):**
   - **False hits / bright streaks from coarse cells:** None observed in either scene (`sponza_floor_PQR.png`, `sponza_arches_PQR.png`, `quarry_water_wide_PQR.png`, `quarry_water_far_PQR.png`). Even in `R` — which registers `8,766` hits at mips 6–7 — reflections on the Sponza floor and Quarry water look clean and natural.
   - **Mirrored-band hits past screen edge:** None glaring; `mirror_fade` hides the transition smoothly.
   - **Light bleeding at depth edges:** None visible around Sponza's columns, vases, or Quarry's cliff shoreline.
   - **Flicker (`Q2 vs Q1`):** None; both `Q2 vs Q1` diffs sit at the baseline Surfel GI / foliage noise floor (`0.519` / `max 85` on Sponza, `1.178` / `max 203` on Quarry).

---

## 3. Conclusion

1. **The full-mip reach fix does NOT fix 16-step mirror reflections (`Q`), and does NOT make 32 steps cheap (`R`), for a clear mathematical reason:**
   - **Why `Q` (16 steps) failed — and actually lost 4.2–9.1 % of `0.0–0.2` hits compared to `P` (`cap4`):** Every ray starts at `level = 0`. Climbing from `0 → 7` to cross open air burns **7 steps**, and descending back down `7 → 0` to register a mirror-sharp hit (`roughness < 0.2` cannot take a coarse hit!) burns **another 7 steps** (14 steps for one single climb+descend cycle, with only 2 steps left for horizontal movement or re-climbs). Allowing the ray to climb past mip 4 without extra step budget commits mirror rays to a deeper descent that **runs out of steps before reaching `level = 0`**.
   - **Why `99.4 %` of `Q` misses STILL burn all 16 steps (`691` early exits out of `114,111` misses):** In `sources/reflection.rs` lines 322–332, whenever a ray is *behind* a cell's `min_depth` (`scene_z * inverse_z <= 1.0`), it descends unconditionally to `level = 0`, fails the thickness test (`was_in_front = false`), and advances only **1 half-res texel (`t = exit_t`) at `level = 0`**. Rays grazing or passing behind foreground geometry (columns, curtains, water ripples) get pinned at `level = 0` and burn all 16 (or 32) steps crawling 2 pixels per iteration without ever climbing into the upper mips.
2. **At 32 steps (`R`), however, the full mip chain is a massive quality upgrade over the old mip-4-capped 32-step march:**
   - Sponza `0.0–0.2` accepted hits jumped from **`7,037` (old `cap4`-32) → `11,700` (+66.3 %)**, and total `r < 0.5` hits tripled over `Q` (`18,910 → 58,343`), with clean full-screen reflections on Quarry water and Sponza's gold hem and zero new artifacts.
   - Its cost (`Q → R`) remains substantial at full 4K: **+0.81 ms** (`deferred`) / **+0.66 ms** (`uber`) on Sponza, and **+2.13–2.20 ms** in `stage.transparent` (water) on Quarry.
3. **The two ancillary changes in this branch are pure wins:**
   - **Default `max-roughness = 0.5`** eliminated the entire `+2.98 ms` Quarry rock penalty (`+0.005 ms` vs `r < 0.4`) and reduced Sponza's rough-tracing cost from `+1.40 ms` down to just **`+0.15 ms`** (`S04 → Q`).
   - **The 9 extra `depth-pyramid-level` dispatches** stay fused inside one single compute encoder (`0.62 ms` `xctrace`, ~`+0.08 ms` over the old 5-mip pyramid) and cost essentially nothing (`P → Q` is `+0.02–0.06 ms` on Sponza and `−0.03 ms` on Quarry water).

---

## 4. Anything that went wrong or that I'd change

### What went wrong
- **The hypothesis that mip-4 clamping caused 16-step mirror truncation was only half the story:** lifting the mip cap works only once the ray has enough steps to *both* climb and descend (which needs >16 steps starting from `level = 0`), and only when rays aren't trapped crawling at `level = 0` behind foreground depth.
- **Rebuilt `sponza.sh` camera mismatch:** the rebuilt `sponza.sh` omitted the `-10,2,0` courtyard camera flags and fell back to `deferred-viewer`'s dark `-9,2,-1` aisle camera; we kept `sponza.sh` as-is for the interleaved timings and passed `--viewer.camera.position=-10,2,0 --viewer.camera.look=1,0,0 --viewer.ev100=13.5` for the visual comparison and courtyard reach probe so the gold hem and `0.0–0.2` hit counts line up pixel-for-pixel with `Cone-traced reflections 4K.md`.

### What I'd change (ranked by leverage)

1. **Fix the two 16-step march bottlenecks in `sources/reflection.rs` (before deciding on step count):**
   - **Start mirror/general rays above `level = 0` (e.g. `level = 2` after escaping the start texel) or climb by 2 (`level = min(level + 2, last_level)`) on consecutive open cells:** cuts climb cost from 7 steps to 3–4 steps, leaving enough steps inside 16–24 iterations to finish the descent to `level = 0`.
   - **Don't trap rays at `level = 0` when `was_in_front == false`:** when a ray passes behind a foreground slab at `level = 0` (`was_in_front = false`), stepping by only 1 mip-0 texel (`t = exit_t`) keeps it stuck crawling behind foreground geometry for all remaining steps (causing `99.4 %` of misses to max out!). Either test coarse `max_depth` / climb `level = min(level + 1, last_level)` on `was_in_front == false` or switch to a **roughness-scaled step budget** (`32` steps for `roughness < 0.2` mirrors, `12–16` for `0.2–0.5` rough rays) so Quarry water and Sponza metal never break.
2. **Move SSR (both opaque and transparent/water) to a dedicated half-resolution pass:**
   - Quarry water alone spends **5.90 ms** at 16 steps and **8.10 ms** at 32 steps (`+2.20 ms` for the extra 16 steps!) because it traces full 4K rays across the bottom half of the screen inside the fat transparent shader. Quartering ray count to half resolution cuts that `+2.20 ms` (Quarry water) and `+0.81 ms` (Sponza) to **~0.55 ms / ~0.20 ms**, making clean 32-step full-mip reflections easily affordable everywhere.
3. **Optimize `reflection-light-pyramid-level.besl` (`0.70–0.81 ms` → `~0.15–0.25 ms`):**
   - The pyramid is still nearly as expensive as doubling SSR from 16 → 32 steps on Sponza (`0.81 ms` vs `0.79 ms`), because mips 1–5 still run 36 storage loads per texel across 5 dispatches instead of bilinear texture taps or a single workgroup-memory reduction.
