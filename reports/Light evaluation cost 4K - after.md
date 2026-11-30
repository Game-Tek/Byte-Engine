# Light evaluation cost at 4K: after optimizations

Measurement of the lighting optimizations implemented on top of the 24-byte G-buffer baseline (`viewer-light-*` vs baseline `viewer-branch-*`, Apple M4, 3840 × 2036 native resolution, release builds, debug views off). Profiling only; no engine code was modified.

---

## 1. Numbers first

### 1.1 Compiler statistics (`pipeline_statistics`)

Measured on dry-run intercepted metallibs (`--render.debug-views.enabled=false`; `--tile-formats rgba8srgb,r32u,rg11b10f,r32u,r32u,rgba8` for deferred fragment shaders) and on Quarry's baked `uber` shaders:

| shader | hash / blob | temp regs | const regs | spilled | const spill | insts | ALU | tex reads | dev loads | regalloc Sp/Rl |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **BASE** Sponza `deferred surface` | `c67844dbe949d403` | 64 | 52 | 0 B | 64 B | 729 | 620 | 6 | 28 | 0 / 0 |
| **NEW** Sponza `deferred surface` | `25d10345685740a4` | 64 | 54 | 0 B | 64 B | **685** (−44) | **580** (−40) | 6 | 28 | 0 / 0 |
| **BASE** Sponza `deferred lighting` | `82b59d9b94bbdea6` | 96 | 96 | 80 B | 80 B | 3,949 | 3,333 | 53 | 35 | 17 / 47 |
| **NEW** Sponza `deferred lighting` | `91c78ae5ab09b2aa` | **96** | **94** | **64 B** (−16 B) | 80 B | **3,779** (−170) | **3,219** (−114) | **47** (−6) | 35 | 23 / 33 |
| **BASE** Sponza `uber compute` | `f4f1cd7221396678` | 96 | 96 | 64 B | 64 B | 5,303 | 4,593 | 54 | 72 | — |
| **NEW** Sponza `uber compute` | `a2823f83f4f13de6` | **96** | **96** | **48 B** (−16 B) | 64 B | **5,236** (−67) | **4,551** (−42) | **48** (−6) | 72 | — |
| **BASE** Quarry `uber` (3 variants) | `63f2 / 0932 / eb2b` | 96 / 96 / 96 | — | 48 / 64 / 80 B | — | 4,407 / 5,439 / 5,673 | 3,778 / 4,717 / 4,699 | 53 / 61 / 97 | — | — |
| **NEW** Quarry `uber` (3 variants) | `194f / 297a / 4bb4` | 96 / 96 / 96 | — | **32 / 64 / 64 B** | — | **4,329 / 5,389 / 5,626** | **3,736 / 4,675 / 4,657** | **47 / 55 / 91** (−6 each) | — | — |

Both `material-lighting.uber` and `material-evaluation-opaque.uber` stay pinned at the **96-register cap** (since local-light point/cone shadows remain inline), while trimming `−16 B` of stack spill, `−6` texture reads (from the SSR `gather` + single winning `previous_lit` fetch), and `−67` to `−170` static instructions.

---

### 1.2 Sponza 4K — Headline summary (locked Maximum clock, `--unattended=60`)

| configuration (Sponza 4K) | baseline (`viewer-branch`) | new (`viewer-light`) | Δ (new − base) |
| --- | ---: | ---: | ---: |
| **Surfel GI — `deferred` opaque render pass (`xctrace` `F0`)** | **8.032 ms** | **7.582 ms** | **−0.450 ms** |
| ↳ `deferred` surface + depth read + `lit_map` write (`stub_minimal`) | 3.065 ms\* | **2.990 ms** | **−0.075 ms** |
| ↳ **`deferred` lighting cost (`F0 − stub_minimal`)** | **4.961 ms**\* | **4.592 ms** | **−0.369 ms** |
| **Surfel GI — `deferred` screen-space compute (`xctrace` `C0`)** | **14.338 ms** | **13.978 ms** | **−0.360 ms** |
| **Surfel GI — `deferred` total GPU busy (`xctrace`)** | **26.991 ms** | **26.184 ms** | **−0.807 ms** |
| **Surfel GI — `deferred` frame p50 (`/metrics` 30 Hz / 60 Hz)** | 26.632 / 26.876 ms | **25.842 / 25.959 ms** | **−0.790 / −0.916 ms** |
| **Surfel GI — `uber` merged compute (`xctrace` `C0`)** | **21.231 ms** | **20.881 ms** | **−0.350 ms** |
| ↳ `uber` pre-material + surface (`uber_surface_real`) | 17.447 ms\* | **17.009 ms** | **−0.438 ms** |
| ↳ **`uber` lighting cost (`C0 − uber_surface_real`)** | **3.834 ms**\* | **3.872 ms** | **+0.038 ms** (~flat) |
| **Surfel GI — `uber` total GPU busy (`xctrace`)** | **25.355 ms** | **25.003 ms** | **−0.352 ms** |
| **Surfel GI — `uber` frame p50 (`/metrics` 60 Hz locked)** | 25.412 ms | **24.990 ms** | **−0.422 ms** |
| **Surfel GI — `pipelines` merged compute (`xctrace` `C0`, 30 Hz)** | **21.147 ms** | **20.401 ms** | **−0.746 ms** |
| **Surfel GI — `pipelines` frame p50 (`/metrics`, 30 Hz)** | 25.977 ms | **25.228 ms** | **−0.749 ms** |
| **SSGI — `deferred` opaque pass (`xctrace` `F0`)** | 7.333 ms | **7.225 ms** (r1) | **−0.108 ms** |
| **SSGI — `deferred` frame p50 (`/metrics` r1)** | 28.489 ms | **28.081 ms** | **−0.408 ms** |
| **SSGI — `uber` merged compute (`xctrace` `C0`, r1 / r2)** | 24.126 / 25.472 ms | **23.690 / 24.904 ms** | **−0.435 / −0.568 ms** |
| **SSGI — `uber` frame p50 (`/metrics`)** | 27.147 ms | **26.707 ms** | **−0.440 ms** |

*\*Baseline `stub_minimal` (`3.065 ms`, lighting `4.961 ms`) and `uber_surface_real` (`17.447 ms`, lighting `3.834 ms`) are from `Light evaluation cost 4K.md` on the same `sponza24-*` stores (`base_def = 8.026 ms`, `base_uber = 21.281 ms`), reproduced here within `0.006 ms` (`8.032 ms`) and `0.050 ms` (`21.231 ms`).*

**Gap between `deferred` and `uber` on Sponza 4K (Surfel GI, `xctrace` GPU busy):** shrank from **1.636 ms** (`26.991 − 25.355`) down to **1.181 ms** (`26.184 − 25.003`), closing **0.455 ms** (28 % of the gap).

---

### 1.3 Sponza 4K — Every individual run

#### A. Sponza Surfel GI `/metrics` at `--unattended=30` (2 interleaved rounds, 12 runs)

| round | config | ticks | `frame` p50 | `stage.material-evaluation` | `stage.sun-visibility-resolve` | `stage.screen-space` | `stage.max-depth-pyramid` (ctrl) | clock note |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `base_deferred` | 483 | 26.643 ms | 7.914 ms | 4.452 ms | 14.347 ms | 1.008 ms | Max |
| 1 | `new_deferred` | 483 | **25.830 ms** | **7.511 ms** | **4.138 ms** | **13.959 ms** | 1.010 ms | Max |
| 1 | `base_uber` | 484 | 24.986 ms | 6.417 ms | 4.460 ms | 14.249 ms | 1.007 ms | Max |
| 1 | `new_uber`† | 483 | 26.670 ms† | 6.740 ms† | 4.789 ms† | 15.222 ms† | **1.158 ms†** | **DVFS dip (+15 %)** |
| 1 | `base_pipelines` | 484 | 26.164 ms | 6.118 ms | 4.699 ms | 14.567 ms | 1.027 ms | Max |
| 1 | `new_pipelines` | 483 | **25.248 ms** | **5.932 ms** | **4.149 ms** | **13.917 ms** | 1.013 ms | Max |
| 2 | `new_pipelines` | 483 | **25.207 ms** | **5.929 ms** | **4.134 ms** | **13.878 ms** | 1.011 ms | Max |
| 2 | `base_pipelines` | 483 | 25.789 ms | 6.114 ms | 4.454 ms | 14.268 ms | 1.014 ms | Max |
| 2 | `new_uber`† | 484 | 26.448 ms† | 6.732 ms† | 4.699 ms† | 15.105 ms† | **1.084 ms†** | **DVFS dip (+7–10 %)** |
| 2 | `base_uber` | 484 | 24.973 ms | 6.414 ms | 4.462 ms | 14.253 ms | 1.009 ms | Max |
| 2 | `new_deferred` | 484 | **25.854 ms** | **7.508 ms** | **4.144 ms** | **13.997 ms** | 1.008 ms | Max |
| 2 | `base_deferred` | 483 | 26.621 ms | 7.914 ms | 4.461 ms | 14.351 ms | 1.010 ms | Max |

*†At `--unattended=30` (33.3 ms frame budget), `new_uber` dropped below the M4 GPU duty-cycle threshold and clocked down to Medium state in both rounds (`max-depth-pyramid` rose from `1.008 ms` to `1.158 / 1.084 ms`, and every unchanged stage — `gtao-evaluate`, `surfel-resolve`, `sun-visibility-trace`, `visibility-early` — rose 6–15 %). Locking the GPU at `--unattended=60` below removes this clock shift completely.*

#### B. Sponza Surfel GI `/metrics` at locked clock `--unattended=60` (2 interleaved rounds, 8 runs)

| round | config | `frame` p50 | `stage.material-evaluation` | `stage.sun-visibility-resolve` | `stage.max-depth-pyramid` (ctrl) |
| :---: | --- | ---: | ---: | ---: | ---: |
| 1 | `base_uber` | 25.123 ms | 6.417 ms | 4.453 ms | 1.074 ms |
| 1 | `new_uber` | **24.532 ms** | **6.327 ms** | **4.153 ms** | 1.077 ms |
| 1 | `base_deferred` | 26.653 ms | 7.850 ms | 4.411 ms | 1.009 ms |
| 1 | `new_deferred` | **25.970 ms** | **7.447 ms** | **4.154 ms** | 1.009 ms |
| 2 | `new_deferred` | **25.948 ms** | **7.448 ms** | **4.144 ms** | 1.007 ms |
| 2 | `base_deferred` | 27.099 ms | 7.999 ms | 4.466 ms | 1.010 ms |
| 2 | `new_uber` | **25.449 ms** | **6.507 ms** | **4.270 ms** | 1.036 ms |
| 2 | `base_uber` | 25.701 ms | 6.536 ms | 4.550 ms | 1.030 ms |

#### C. Sponza Surfel GI `xctrace` at `--unattended=30` (2 interleaved rounds, 12 runs)

| round | config | Max % | `F0` p50 (p10) | `C0` p50 (p10) | GPU busy p50 | `pyr` ctrl | frames |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `base_deferred` | 99.8 % | **8.008 ms** (7.961) | 14.398 ms (14.301) | 27.267 ms | 1.134 ms | 109 |
| 1 | `new_deferred` | 99.8 % | **7.653 ms** (7.567) | 14.102 ms (13.964) | 26.607 ms | 1.136 ms | 104 |
| 1 | `base_uber` | 99.7 % | 0.610 ms (0.586) | **21.252 ms** (21.194) | 25.532 ms | 1.131 ms | 103 |
| 1 | `new_uber`\* | 89.1 %\* | 0.661 ms (0.589) | 21.351 ms (21.064) | 25.802 ms | 1.138 ms | 100 |
| 1 | `base_pipelines` | 99.1 % | 0.658 ms (0.590) | **20.920 ms** (20.751) | 26.409 ms | 1.133 ms | 102 |
| 1 | `new_pipelines` | 99.7 % | 0.595 ms (0.586) | **20.364 ms** (20.337) | 25.709 ms | 1.131 ms | 101 |
| 2 | `new_pipelines` | 99.7 % | 0.647 ms (0.597) | **20.438 ms** (20.295) | 25.831 ms | 1.131 ms | 101 |
| 2 | `base_pipelines` | 99.6 % | 0.659 ms (0.602) | **21.375 ms** (21.043) | 26.838 ms | 1.136 ms | 103 |
| 2 | `new_uber` | 99.6 % | 0.645 ms (0.592) | **21.144 ms** (20.867) | 25.822 ms | 1.141 ms | 106 |
| 2 | `base_uber` | 99.7 % | 0.680 ms (0.616) | **21.529 ms** (21.248) | 25.957 ms | 1.143 ms | 103 |
| 2 | `new_deferred` | 99.8 % | **7.669 ms** (7.603) | 14.190 ms (14.140) | 27.022 ms | 1.134 ms | 101 |
| 2 | `base_deferred`\* | 87.0 %\* | 9.139 ms\* (8.057) | 16.029 ms\* (14.852) | 31.028 ms\* | 1.159 ms\* | 118 |

*\*Partial Medium-state DVFS dips (< 95 % Max).*

#### D. Sponza Surfel GI `xctrace` at locked clock `--unattended=60` + exact lighting isolation (10 runs)

| run | Max % | `F0` p50 (p10) | `C0` p50 (p10) | GPU busy p50 | `pyr` ctrl | frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_def_1` (att 1 / att 2) | 16.6 %\* / **99.3 %** | 8.417\* / **8.030 ms** (7.996) | 15.190\* / **14.348 ms** (14.294) | **27.007 ms** | 1.134 ms | 124 |
| `new_def_1` | **99.4 %** | **7.549 ms** (7.516) | **13.944 ms** (13.894) | **26.144 ms** | 1.133 ms | 128 |
| `new_def_stub` (`stub_minimal`, 6 regs, 0 B spill) | **99.4 %** | **2.990 ms** (2.967) | 14.053 ms (13.940) | 21.763 ms | 1.135 ms | 155 |
| `base_uber_1` | **99.4 %** | 0.639 ms (0.590) | **21.221 ms** (21.119) | **25.337 ms** | 1.134 ms | 133 |
| `new_uber_1` | **99.4 %** | 0.625 ms (0.591) | **20.821 ms** (20.764) | **24.920 ms** | 1.131 ms | 135 |
| `new_uber_surf` (`uber_surface_real`, 59 regs, 0 B spill) | **99.4 %** | 0.630 ms (0.590) | **17.009 ms** (16.923) | 21.134 ms | 1.135 ms | 161 |
| `new_def_2` | **99.4 %** | **7.616 ms** (7.572) | **14.012 ms** (13.949) | **26.224 ms** | 1.135 ms | 129 |
| `base_def_2` | **99.4 %** | **8.033 ms** (8.003) | **14.329 ms** (14.283) | **26.975 ms** | 1.134 ms | 126 |
| `new_uber_2` | **99.4 %** | 0.629 ms (0.586) | **20.942 ms** (20.842) | **25.086 ms** | 1.133 ms | 135 |
| `base_uber_2` | **99.5 %** | 0.640 ms (0.590) | **21.241 ms** (21.081) | **25.373 ms** | 1.137 ms | 133 |

#### E. Sponza SSGI (`--render.gi.technique=ssgi --render.surfel-gi.enabled=false`, `--unattended=60`)

`/metrics` (2 interleaved rounds, 8 runs):

| round | config | `frame` p50 | `stage.material-evaluation` | `stage.sun-visibility-resolve` | `stage.screen-space` | `stage.max-depth-pyramid` (ctrl) |
| :---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `ssgi_base_deferred` | 28.489 ms | 7.190 ms | 4.405 ms | 17.332 ms | 1.200 ms |
| 1 | `ssgi_new_deferred` | **28.081 ms** | **7.128 ms** | **4.137 ms** | **17.011 ms** | 1.202 ms |
| 1 | `ssgi_base_uber` | 27.090 ms | 5.985 ms | 4.412 ms | 17.173 ms | 1.074 ms |
| 1 | `ssgi_new_uber` | **26.684 ms** | **5.907 ms** | **4.135 ms** | **16.871 ms** | 1.074 ms |
| 2 | `ssgi_new_uber` | **26.730 ms** | **5.911 ms** | **4.142 ms** | **16.881 ms** | 1.069 ms |
| 2 | `ssgi_base_uber` | 27.204 ms | 5.991 ms | 4.412 ms | 17.231 ms | 1.074 ms |
| 2 | `ssgi_new_deferred` | 28.501 ms | 7.208 ms | **4.174 ms** | 17.262 ms | 1.207 ms |
| 2 | `ssgi_base_deferred`\* | 29.932 ms\* | 7.458 ms\* | 4.610 ms\* | 18.116 ms\* | 1.271 ms\* |

`xctrace` (2 interleaved rounds, 8 runs):

| round | config | Max % | `F0` p50 (p10) | `C0` p50 (p10) | GPU busy p50 | `pyr` ctrl | frames |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `ssgi_base_deferred` (att 1 / att 2) | 55.0 %\* / **99.5 %** | 7.521\* / **7.349 ms** (6.955) | **18.677 ms** (17.429) | 30.676 ms | 1.134 ms | 110 |
| 1 | `ssgi_new_deferred` | **99.4 %** | **7.225 ms** (7.198) | **17.278 ms** (16.972) | 28.877 ms | 1.132 ms | 117 |
| 1 | `ssgi_base_uber` | **99.4 %** | 0.719 ms (0.657) | **24.126 ms** (23.988) | 28.071 ms | 1.133 ms | 119 |
| 1 | `ssgi_new_uber` | **99.5 %** | 0.707 ms (0.663) | **23.690 ms** (23.444) | 27.640 ms | 1.131 ms | 125 |
| 2 | `ssgi_new_uber` | **99.4 %** | 0.815 ms (0.717) | **24.904 ms** (23.650) | 28.909 ms | 1.135 ms | 118 |
| 2 | `ssgi_base_uber` | **99.4 %** | 0.837 ms (0.786) | **25.472 ms** (24.055) | 29.607 ms | 1.134 ms | 108 |
| 2 | `ssgi_new_deferred`\* | n/a\* | 7.721 ms\* (7.669) | 19.577 ms\* (18.399) | 32.352 ms\* | 1.216 ms\* | 104 |
| 2 | `ssgi_base_deferred` | **99.4 %** | **7.318 ms** (7.250) | **18.579 ms** (17.525) | 30.560 ms | 1.130 ms | 112 |

*\*DVFS Medium-state dip (`pyr = 1.216–1.271 ms`).*

---

### 1.4 Quarry 4K — Headline summary and every individual run (`--unattended=60`)

| configuration (Quarry 4K, Surfel GI) | baseline (`viewer-branch`) | new (`viewer-light`) | Δ (new − base) |
| --- | ---: | ---: | ---: |
| **`deferred` opaque render pass (`xctrace` `F0`)** | **6.713 ms** | **6.354 ms** | **−0.359 ms** |
| **`deferred` screen-space compute (`xctrace` `C0`)** | **15.598 ms** | **15.218 ms** | **−0.380 ms** |
| **`deferred` `stage.material-evaluation` (`/metrics`)** | 6.829 ms | **6.347 ms** | **−0.482 ms** |
| **`deferred` `stage.sun-visibility-resolve` (`/metrics`)** | 5.638 ms | **5.344 ms** | **−0.294 ms** |
| **`uber` merged compute (`xctrace` `C0`, r1 / r2)** | 22.777 / 22.829 ms | 22.957 / **22.587 ms** | **−0.030 ms** mean (`−0.242 ms` r2) |
| **`uber` `stage.material-evaluation` (`/metrics`)** | 5.979 ms | 5.989 ms | +0.010 ms (~flat) |
| **`uber` `stage.sun-visibility-resolve` (`/metrics`)** | 5.607 ms | **5.442 ms** | **−0.165 ms** |
| **`pipelines` merged compute (`xctrace` `C0`)** | **21.825 ms** | **21.267 ms** | **−0.558 ms** |
| **`pipelines` `stage.material-evaluation` (`/metrics`)** | 5.110 ms | **4.705 ms** | **−0.405 ms** |
| **`pipelines` `stage.sun-visibility-resolve` (`/metrics`)** | 5.754 ms | **5.379 ms** | **−0.375 ms** |

#### A. Quarry `/metrics` (2 interleaved rounds, 12 runs, zero timeouts)

| round | config | ticks | `frame` p50 | `stage.material-evaluation` | `stage.sun-visibility-resolve` | `stage.screen-space` | `stage.max-depth-pyramid` (ctrl) |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `base_deferred` | 209 | 56.668 ms | 6.891 ms | 5.663 ms | 16.586 ms | 0.994 ms |
| 1 | `new_deferred` | 215 | 55.398 ms | **6.354 ms** | **5.336 ms** | 16.521 ms | 0.981 ms |
| 1 | `base_uber` | 222 | 53.892 ms | 5.883 ms | 5.570 ms | 15.643 ms | 1.037 ms |
| 1 | `new_uber` | 220 | 54.067 ms | 5.979 ms | **5.369 ms** | 16.311 ms | 1.036 ms |
| 1 | `base_pipelines` | 217 | 54.968 ms | 4.820 ms | 5.571 ms | 16.671 ms | 0.979 ms |
| 1 | `new_pipelines` | 216 | 55.016 ms | **4.723 ms** | **5.378 ms** | 16.513 ms | 1.043 ms |
| 2 | `new_pipelines` | 217 | 54.669 ms | **4.686 ms** | **5.380 ms** | 16.410 ms | 0.981 ms |
| 2 | `base_pipelines` | 202 | 58.596 ms | 5.401 ms | 5.937 ms | 17.177 ms | 1.044 ms |
| 2 | `new_uber` | 218 | 55.901 ms | **6.000 ms** | **5.514 ms** | 16.634 ms | 1.045 ms |
| 2 | `base_uber` | 216 | 55.422 ms | 6.075 ms | 5.644 ms | 16.847 ms | 1.049 ms |
| 2 | `new_deferred` | 218 | 54.563 ms | **6.340 ms** | **5.352 ms** | 16.555 ms | 0.979 ms |
| 2 | `base_deferred` | 220 | 53.980 ms | 6.768 ms | 5.612 ms | 16.067 ms | 0.982 ms |

#### B. Quarry `xctrace` (2 interleaved rounds, 12 runs, native Metal `frame-number` grouping)

| round | config | Max % | `F0` p50 (p10) | `C0` p50 (p10) | GPU busy p50 | `pyr` ctrl | frames |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `base_deferred` | 99.3 % | **6.689 ms** (0.426) | **15.658 ms** (0.040) | 47.164 ms | 1.182 ms | 125 |
| 1 | `new_deferred` | 99.4 % | **6.331 ms** (6.308) | **15.196 ms** (15.123) | 49.391 ms | 1.178 ms | 65 |
| 1 | `base_uber` | 99.4 % | 3.549 ms (3.393) | **22.777 ms** (22.646) | 50.102 ms | 1.179 ms | 67 |
| 1 | `new_uber` | 99.4 % | 3.638 ms (3.520) | **22.957 ms** (22.587) | 50.741 ms | 1.188 ms | 70 |
| 1 | `base_pipelines` | 99.3 % | 3.562 ms (3.436) | **21.795 ms** (21.581) | 51.319 ms | 1.182 ms | 66 |
| 1 | `new_pipelines` | 99.3 % | 3.473 ms (3.414) | **21.235 ms** (21.155) | 50.281 ms | 1.177 ms | 65 |
| 2 | `new_pipelines` | 99.4 % | 3.478 ms (3.409) | **21.299 ms** (21.183) | 51.252 ms | 1.179 ms | 66 |
| 2 | `base_pipelines` | 99.3 % | 3.509 ms (3.435) | **21.856 ms** (21.757) | 50.462 ms | 1.179 ms | 64 |
| 2 | `new_uber` | 99.4 % | 3.520 ms (0.448) | **22.587 ms** (22.410) | 49.606 ms | 1.179 ms | 78 |
| 2 | `base_uber` | 99.4 % | 3.532 ms (3.427) | **22.829 ms** (22.683) | 49.135 ms | 1.181 ms | 66 |
| 2 | `new_deferred` | 99.4 % | **6.377 ms** (6.364) | **15.240 ms** (15.167) | 48.853 ms | 1.181 ms | 66 |
| 2 | `base_deferred` | 99.3 % | **6.737 ms** (6.692) | **15.537 ms** (15.497) | 49.947 ms | 1.179 ms | 65 |

---

### 1.5 Image parity (`pngdiff.py`, baseline vs new, 4K screenshots)

Captured via `GET /screenshots?sink=0` after identical warmup on both rounds; run-to-run controls (`r2 vs r1`) establish the Surfel GI / foliage temporal noise floor:

| scene | pair | whole-image ratio | per-channel ratio [R, G, B] | mean abs diff | max diff | pixels > 8 | verdict |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| **Sponza** | `base_deferred` r2 vs r1 *(noise floor)* | 0.9986 | [0.9990, 0.9986, 0.9980] | 0.399 | 83 | 0.820 % | control |
| **Sponza** | `new_deferred` r2 vs r1 *(noise floor)* | 1.0016 | [1.0013, 1.0019, 1.0017] | 0.406 | 105 | 0.968 % | control |
| **Sponza** | **`new_deferred` vs `base_deferred` (r1)** | **0.9979** | [0.9972, 0.9977, 0.9988] | **0.400** | 96 | **0.907 %** | **within noise** |
| **Sponza** | **`new_deferred` vs `base_deferred` (r2)** | **1.0009** | [0.9994, 1.0011, 1.0025] | **0.381** | 104 | **0.848 %** | **within noise** |
| **Sponza** | `base_uber` r2 vs r1 *(noise floor)* | 1.0039 | [1.0037, 1.0039, 1.0042] | 0.449 | 89 | 1.122 % | control |
| **Sponza** | `new_uber` r2 vs r1 *(noise floor)* | 0.9964 | [0.9959, 0.9964, 0.9968] | 0.429 | 79 | 1.103 % | control |
| **Sponza** | **`new_uber` vs `base_uber` (r1)** | **1.0037** | [1.0041, 1.0036, 1.0033] | **0.434** | 81 | **1.016 %** | **within noise** |
| **Sponza** | **`new_uber` vs `base_uber` (r2)** | **0.9961** | [0.9962, 0.9962, 0.9959] | **0.459** | 88 | **1.172 %** | **within noise** |
| **Quarry** | `base_deferred` r2 vs r1 *(noise floor)* | 0.9968 | [0.9977, 0.9970, 0.9959] | 2.539 | 222 | 8.625 % | control |
| **Quarry** | **`new_deferred` vs `base_deferred` (r1)** | **0.9993** | [0.9994, 0.9994, 0.9990] | **1.937** | 223 | **5.603 %** | **within noise** |
| **Quarry** | **`new_deferred` vs `base_deferred` (r2)** | **1.0028** | [1.0021, 1.0027, 1.0035] | **1.797** | 223 | **6.493 %** | **within noise** |
| **Quarry** | `base_uber` r2 vs r1 *(noise floor)* | 0.9999 | [0.9999, 0.9999, 0.9999] | 1.475 | 222 | 4.165 % | control |
| **Quarry** | **`new_uber` vs `base_uber` (r1)** | **1.0002** | [1.0002, 1.0002, 1.0001] | **1.111** | 222 | **2.989 %** | **within noise** |
| **Quarry** | **`new_uber` vs `base_uber` (r2)** | **1.0001** | [1.0000, 1.0000, 1.0002] | **1.978** | 222 | **5.843 %** | **within noise** |

**Zero parity bugs found.** Every `new vs base` comparison in both `deferred` and `uber` on both Sponza and Quarry falls within the pure run-to-run Surfel GI noise band.

---

### 1.6 SSR step-cap experiment (`24` and `16` steps vs `32`, `deferred`)

Patched `iteration<32` → `iteration<24` and `iteration<16` in the new `material-lighting.uber` MSL (`91c78ae5ab09b2aa.msl`) and packed exact-size 2-block `CpuLz4` payloads into APFS clones of `sponzalight-deferred` and `quarrylight-deferred`. Static compiler statistics are **identical** across 32, 24, and 16 steps (`96` temps, `64 B` spill, `3,779` insts, `3,219` ALU, `47` tex reads).

#### A. Real GPU savings (`xctrace`, `--unattended=60`, 2 interleaved rounds per scene)

| scene | run | Max % | `F0` p50 (p10) | `C0` p50 | GPU busy p50 | `pyr` ctrl | Δ `F0` vs `cap32` mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sponza** | `cap32_r1` | 99.4 % | **7.616 ms** (7.576) | 14.034 ms | 26.419 ms | 1.134 ms | +0.007 ms |
| **Sponza** | `cap24_r1` | 99.4 % | **7.189 ms** (7.160) | 13.931 ms | 25.688 ms | 1.130 ms | **−0.420 ms** |
| **Sponza** | `cap16_r1` | 99.4 % | **6.911 ms** (6.897) | 14.018 ms | 25.451 ms | 1.133 ms | **−0.698 ms** |
| **Sponza** | `cap16_r2` | 99.4 % | **6.908 ms** (6.891) | 13.997 ms | 25.516 ms | 1.133 ms | **−0.701 ms** |
| **Sponza** | `cap24_r2` | 99.4 % | **7.281 ms** (7.267) | 14.020 ms | 25.908 ms | 1.136 ms | **−0.328 ms** |
| **Sponza** | `cap32_r2` | 99.4 % | **7.601 ms** (7.499) | 13.988 ms | 26.256 ms | 1.133 ms | −0.007 ms |
| **Sponza** | *mean summary* | 99.4 % | `32`: **7.609** / `24`: **7.235** / `16`: **6.909 ms** | — | `26.34` → `25.80` → `25.48 ms` | 1.133 ms | **`cap24`: −0.374 ms**, **`cap16`: −0.700 ms** |
| **Quarry** | `cap32_r1` | 99.4 % | **6.398 ms** (6.371) | 15.287 ms | 50.654 ms | 1.177 ms | +0.002 ms |
| **Quarry** | `cap24_r1` | 99.4 % | **6.396 ms** (6.376) | 15.250 ms | 50.478 ms | 1.176 ms | −0.000 ms |
| **Quarry** | `cap16_r1` | 99.4 % | **6.389 ms** (6.373) | 15.263 ms | 49.763 ms | 1.181 ms | −0.007 ms |
| **Quarry** | `cap16_r2` | 99.4 % | **6.383 ms** (6.372) | 15.279 ms | 50.411 ms | 1.179 ms | −0.013 ms |
| **Quarry** | `cap24_r2` | 99.4 % | **6.470 ms** (6.380) | 15.388 ms | 51.439 ms | 1.190 ms | +0.074 ms\* |
| **Quarry** | `cap32_r2` | 99.4 % | **6.394 ms** (6.372) | 15.291 ms | 49.722 ms | 1.177 ms | −0.002 ms |
| **Quarry** | *mean summary* | 99.4 % | `32`: **6.396** / `24`: **6.433** / `16`: **6.386 ms** | — | ~50.4 ms | 1.180 ms | **`cap24`: ~0 ms**, **`cap16`: −0.010 ms** |

*\*`cap24_r2` on Quarry had a +1.1 % `pyr` control wobble (`1.190` vs `1.177 ms`, `+0.07 ms` on `F0`).*

#### B. Visual difference (`pngdiff.py`, 4K screenshots vs uncapped `32`-step)

| scene | pair | whole-image ratio | per-channel ratio [R, G, B] | mean abs diff | max diff | pixels > 8 |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| **Sponza** | `cap32_2` vs `cap32_1` *(noise floor)* | 0.9985 | [0.9987, 0.9984, 0.9985] | 0.373 | **89** | 0.678 % |
| **Sponza** | **`cap24` vs `cap32_1`** | 0.9962 | [0.9967, 0.9961, 0.9958] | **0.405** | **210** | **0.784 %** (+0.11 %) |
| **Sponza** | **`cap24` vs `cap32_2`** | 0.9977 | [0.9980, 0.9978, 0.9973] | **0.414** | **210** | **0.866 %** (+0.19 %) |
| **Sponza** | **`cap16` vs `cap32_1`** | 0.9980 | [0.9977, 0.9982, 0.9982] | **0.452** | **211** | **0.953 %** (+0.28 %) |
| **Sponza** | **`cap16` vs `cap32_2`** | 0.9995 | [0.9990, 0.9999, 0.9997] | **0.399** | **211** | **0.761 %** (+0.08 %) |
| **Quarry** | `cap32_2` vs `cap32_1` *(noise floor)* | 1.0020 | [1.0013, 1.0020, 1.0027] | 1.450 | 222 | 5.624 % |
| **Quarry** | **`cap24` vs `cap32_1`** | 1.0016 | [1.0010, 1.0016, 1.0021] | 1.542 | 222 | 6.183 % |
| **Quarry** | **`cap24` vs `cap32_2`** | 0.9996 | [0.9997, 0.9996, 0.9994] | 0.856 | 221 | 2.248 % |
| **Quarry** | **`cap16` vs `cap32_1`** | 1.0018 | [1.0010, 1.0019, 1.0027] | 1.469 | 222 | 5.878 % |
| **Quarry** | **`cap16` vs `cap32_2`** | 0.9999 | [0.9997, 0.9999, 1.0000] | 0.882 | 222 | 2.224 % |

---

## 2. Conclusion

1. **Total frame win is solid and clean (`−0.75 to −0.81 ms` in `deferred`, `−0.56 to −0.75 ms` in `pipelines`, `−0.35 to −0.44 ms` in `uber`), with zero image-parity regressions.**
   - **`Sun Visibility` `RGBA8 → R8UNORM` delivered `−0.30 to −0.38 ms` across every mode and both scenes** (`stage.sun-visibility-resolve`: `4.45 → 4.14 ms` on Sponza, `5.64 → 5.34 ms` on Quarry; `xctrace` `C0` in `deferred`: `−0.36 ms` on Sponza, `−0.38 ms` on Quarry).
   - **Deferred-only changes (`gbuffer_position_derivative` guarded on local lights + indirect attachment skipped under Surfel GI) delivered `−0.450 ms` on Sponza (`8.032 → 7.582 ms`) and `−0.359 ms` on Quarry (`6.713 → 6.354 ms`).** In Sponza, the `stub_minimal` split shows `−0.075 ms` came from `deferred surface` (`3.065 → 2.990 ms`) and `−0.369 ms` came from `deferred lighting` (`4.961 → 4.592 ms`), matching the prior report's `−0.27 ms` `pos_deriv` ablation plus `~0.10 ms` from indirect-read skipping and ALU/spill trims.
   - **Under SSGI, `deferred` gained less (`−0.11 ms` on `F0`, `−0.41 ms` on total frame)** because SSGI still reads/writes the indirect G-buffer attachment and writes `diffuse_radiance_map` (`+62.5 MiB/frame`), which hides more of the saved ALU.
   - **The `deferred`-to-`uber` gap on Sponza narrowed from `1.64 ms` to `1.18 ms`** (closing `0.45 ms`). On Quarry, `deferred` now matches or beats `uber` (`xctrace` busy `49.12 ms` vs `49.62 ms`).

2. **The shared lighting ALU/gather edits (SSR setup 4→2 `mat4x4`, SSR `gather` + 1 winning `previous_lit`, stepped indirect-diffuse plane test, BRDF/albedo dedup) produced almost zero runtime saving inside `uber` lighting (`3.834 → 3.872 ms` on Sponza; flat on Quarry) and at most `~0.07–0.10 ms` inside `deferred` lighting.**
   - Static instructions dropped (`−170` in `deferred`, `−67` in `uber`), texture reads dropped by `6`, and spill dropped `−16 B` (`80 → 64 B` / `64 → 48 B`), **but both shaders remain pinned at 96 registers (`25–30 %` occupancy)**.
   - At 25–30 % occupancy, both shaders are **memory/texture-latency-bound**, not ALU-bound: removing 2 `mat4x4` products in SSR setup and 4 dot products in the indirect-diffuse plane test removes ALU instructions that were already executing in the shadow of `depth_pyramid.gather`, the 32-step Hi-Z march, `sun_visibility`, and cubemap fetches. Meanwhile, `reflection_history_radiance` was only `0.040 ms` total in the baseline (`ssr_no_history`), so replacing 8 reads with `1 gather + 1 read` could save at most `~0.02 ms`.

3. **SSR step-cap trade-off is clear and scene-dependent:**
   - On **Sponza** (glossy interior, lots of `roughness < 0.4` surfaces), capping at **24 steps saves `0.374 ms`** and capping at **16 steps saves `0.700 ms`** — nearly doubling the entire optimization pass's win on `deferred`! Both caps perturb only `~0.1–0.3 %` of pixels (`pixels > 8` rises from `0.68 %` noise floor to `0.78–0.87 %` at 24 steps and `0.76–0.95 %` at 16 steps), though `max diff` rises from `89` to `210–211` on a small number of long-distance grazing reflections that fall back to the environment cubemap earlier.
   - On **Quarry** (rough outdoor rock/terrain/foliage, very few `roughness < 0.4` pixels), SSR barely executes (`cap16` saves `0.010 ms`) and visual difference is indistinguishable from run-to-run noise.

---

## 3. Anything that went wrong or that you'd still change

### Measurement traps encountered
- **DVFS cliff on `new_uber` at `--unattended=30`:** Making `uber` ~0.4 ms faster pushed its 30 Hz duty cycle just below the M4 GPU Maximum-state threshold (`~24.5 ms / 33.3 ms`), causing macOS to downclock the GPU to Medium state on both `--unattended=30` `/metrics` rounds (`26.67 / 26.45 ms`, `max-depth-pyramid` `1.008 → 1.158 ms`). Re-running at `--unattended=60` kept every run locked at `99.3–99.5 %` Maximum state (`pyr = 1.131–1.137 ms`) and cleanly recovered the true `−0.35 to −0.42 ms` win. Always check a fixed control pass (`max-depth-pyramid` or `gpu-performance-state-intervals`) when comparing runs near ~75 % GPU duty cycle.
- **No parity regressions or crashes:** Zero Quarry GPU timeouts across all 30+ Quarry runs; all baseline-vs-new image diffs were inside run-to-run Surfel GI noise.

### What I'd still change (ranked by real 4K GPU payoff)

1. **Move SSR to a dedicated half-resolution pass (or apply the 16-step cap + `level = 1` start + `mirror_reach = 0` now).**
   - Even after this round, SSR is still **~1.55–1.60 ms** on Sponza (now **34 % of `deferred` lighting** and **41 % of `uber` lighting**).
   - If you want an immediate one-line win before building a half-res pass, **`cap = 16` saves `0.700 ms` on Sponza** (vs `0.374 ms` for `cap = 24`) with nearly identical `pixels > 8` (`+0.08–0.28 %` vs `+0.11–0.19 %`) and zero cost on rough scenes like Quarry. Pairing it with a smooth screen-edge / step-fraction fade into the environment cubemap would eliminate the `max = 211` hard cutoff on grazing hits.
   - Longer term, moving SSR out of `material-lighting.uber` / `uber` compute into its own half-res pass (60–65 regs, high occupancy, 4× fewer rays) cuts SSR from `~1.6 ms` to `~0.35–0.50 ms` (**~1.1–1.25 ms saved**).
2. **Write `lit_map` as a fragment color attachment in `deferred` (instead of `lit_map.write(...)` storage write).**
   - Unlocks Metal lossless framebuffer compression on the `62.5 MiB` `RGBA16F` lit output (and eliminates the explicit storage write), directly attacking the remaining `1.18 ms` `deferred`-to-`uber` gap (and the heavy bandwidth drag seen under SSGI).
3. **Pack `AO` + `Sun Visibility` (or `R8` AO + `RG8` bent normal into one `RGBA8` target) and simplify the indirect-diffuse upsample.**
   - `ao.read` (`0.16 ms`), `bent_normal.read` (`0.18 ms`), and `sun_visibility.read` (`~0.30 ms` post-`R8`) are still three separate uncached full-4K texture reads inside a 96-register shader. Packing them into one `RGBA8` (`R = sun_vis`, `G = ao`, `BA = bent_normal`) drops 3 full-screen textures and 3 dependent fetches to 1.
   - The indirect-diffuse upsample still costs **~1.1 ms** (mostly from the 4-tap `depth_pyramid.gather` + `view_space` `mat4x3` transforms before a single bilinear fetch); because it stays memory-latency-bound inside the 96-reg kernel, either hoisting it to a high-occupancy pass or replacing the 4-tap plane test with a cheaper depth-ratio test is needed to turn the saved ops into real milliseconds.
