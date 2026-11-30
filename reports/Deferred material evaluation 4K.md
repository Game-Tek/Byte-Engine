# Deferred material evaluation at 4K: the gate fails

The tile-resident G-buffer splits opaque material evaluation into a surface shader and a lighting shader in one
render pass (`render.material-evaluation=deferred`). It renders the same image as `pipelines`. On the M4, though, it
costs **about 1.0 ms more per frame than `pipelines` and about 1.8 ms more than `uber`**. The lighting half alone still
sits at the 96-register cap and spills, so the split leaves the expensive kernel's occupancy where it was. It adds a
full-screen surface pass and the G-buffer packing on top.

## Method

- **Machine:** Apple M4, 16 GB, idle. Every run checked for other `model-viewer` processes, and none overlapped a sample.
- **Scene:** Sponza from `sponza.level` (model, sun, lightmap), camera at (−10, 2, 0) looking down +X, EV100 12.
  - Window 3840 × 2036, `--render.max-pixels=8294400`, `--unattended=30`.
  - Model viewer defaults: surfel GI, SSGI, GTAO, subsurface.
- **Viewer:** a scratch app with the model viewer's parameters, built once against `dev` (b7a4aa9bc) and once against
  this branch. The model viewer itself doesn't build on `dev`: the sandbox still uses the old module paths.
  - The scratch viewer doesn't set up MetalFX, so every run renders at native resolution. The 0.67× case wasn't
    measured.
- **Builds and stores:**
  - Saved release binaries with `--render.ghi.features.counters=true`.
  - Each binary and mode reads its own store, baked by the same build with `--render.debug-views.enabled=false`, so
    the shaders match a release run.
- **Sampling:** GPU `frame` and `stage.*` p50 over the presented ticks after 14 s of warm-up, from
  `/metrics?since=`. Four interleaved rounds, alternating order.

## Frame time

| configuration | GPU frame p50, 4 rounds | `stage.material-evaluation` | `stage.material-prepasses` |
|---|---|---|---|
| `dev`, `pipelines` | 25.83 / 25.81 / 25.78 / 25.88 ms | 6.16 ms | 0.97 ms |
| branch, `pipelines` | 25.77 / 25.77 / 25.75 / 25.79 ms | 6.11 ms | 0.98 ms |
| branch, `uber` | 25.00 / 24.97 / 25.02 / (28.21) ms | 6.41 ms | — |
| branch, `deferred` | (28.17) / 26.82 / 26.78 / 26.81 ms | 8.08 ms | — |

Values in parentheses are single slow runs, one each for `uber` and `deferred`. The branch's shared changes cost
nothing: its `pipelines` frame matches `dev`'s within 0.1 ms. Per-pass counters overlap on Metal 4, so read the frame
column. The stage column only agrees with it in direction.

## Why: registers

These are Metal's compiler statistics, from `pipeline_statistics.m` extended to fragment functions with the G-buffer's
attachment formats. The metallibs come from a dry-run bake of Sponza's materials with the shaders.

| shader | temporaries | spilled | instructions | device loads |
|---|---|---|---|---|
| `uber` opaque, compute (monolithic) | 96 (cap) | 64 B | 5,303 | 72 |
| `deferred` surface, fragment | 61 | 0 | 716 | 28 |
| `deferred` lighting, fragment | 96 (cap) | 80 B | 3,886 | 35 |

The plan assumed each half would carry half the register pressure. The surface half does: 61 temporaries, so it can
run more threads at once. The lighting function, though, is what fills the registers: shadows, the light loops,
reflections, and the indirect-diffuse upsample. Reading the G-buffer instead of rebuilding the triangle didn't lower its
peak. So the lighting draw runs at the same capped occupancy as before, and the frame pays for the surface draw and
the G-buffer packing on top.

`gpudebug` occupancy wasn't captured. The register counts already show that the lighting shader can't reach the
targeted 70 %.

## Image parity

At 1280 × 720, from one camera, `deferred` against `pipelines`:
- The whole-image sum is within 0.02 %.
- The mean absolute difference is 0.13 / 255.
- 0.016 % of pixels differ by more than 8 / 255.

Quarry at 4K, `deferred` against `dev`'s `pipelines`, matches by eye, including the pale ground patch both show.

## What this run did not cover

- **Quarry frame times.** Quarry at 4K ends early runs in `Metal 4 GPU execution failed` (`MTL4CommandQueueErrorTimeout`)
  on `dev` too, during the first, cold runs of a binary. Baked stores ran it, but the timeouts and the missing MetalFX
  pass kept the A/B on Sponza.
- **Vulkan and DX12.** These were type-checked only: generous-worker and pc-facundo were unreachable. `todo.md` lists
  them.

## Options, for the user to decide

1. **Keep `deferred` as an opt-in mode.** It's correct on Metal and costs about 1 ms at 4K. It gives later work a
   lighting kernel whose inputs are seven attachments, not the visibility buffer and the material bodies.
2. **Split the lighting function next.** The todo's SSR extraction, and the indirect-diffuse upsample that the earlier
   report measured at about 2 ms, are the lighting shader's heaviest regions. Moving them into their own high-occupancy
   passes is what could bring the lighting kernel under the cap. That applies to `uber` and `pipelines` as much as to
   `deferred`.
3. **Remove `deferred`.** The GHI attachment reads and BESL input attachments stand on their own: the in-tile decals
   in `todo.md` would use them.
