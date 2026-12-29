# DMC3 Mac performance and widescreen progress

The goal is to show more of the world at the display's usable aspect ratio, with 50 PAL updates per second and a 20 ms budget per update. The target panel has 3024 × 1899 usable pixels. The 4:3 picture occupies 2532 × 1899.

## How to read the results

Measurements below use the Apple M4 Pro and a local recording of 90 Mission 1 combat updates in Fast Metal mode. The recording, reference image and generated code stay outside Git. GPU time is average busy time per update. The 95th percentile and maximum describe gaps between GPU completions. They do not measure input latency. The offline replay excludes game simulation and presentation.

## Experiments

| Change | Result | Decision |
| --- | --- | --- |
| Original Fast Metal | 14.22 ms GPU, 18.74 ms p95, 19.03 ms worst | Reference at 2532 × 1899 |
| Increase the upload LRU beyond 8 MiB | 5,796 hits in 5,898 eligible uploads across eight traces, zero evictions | Keep the original limit |
| Join render passes | 14.25 vs 14.28 ms. Dependencies prevented merging | Reverted |
| Gather rendered-surface samples | First build failed due to a macro collision. Corrected version took 14.31 ms | Reverted |
| Omit unused depth attachments | 14.18 vs 14.17 ms. One experimental interval reached 23.19 ms | Reverted |
| Separate depth refresh from the main draw | Repeated HUD and menu captures matched after the change | Kept |
| Replace original GS draws with high-resolution results | Changed 839,778 bytes of GS memory on Cerberus and 496,357 on Vergil | Rejected |
| Persist decoded indexed textures across passes | 12.04–12.23 ms GPU, 15.93–16.62 ms p95, 16.12–17.10 ms worst over three runs | Kept |
| Wait for a coverage threshold before decoding | Cost about 0.5 ms extra by splitting draw batches | Rejected |

### Why texture work came first

With original GS work intact, disabling high-resolution drawing left 4.24 ms. Keeping passes but drawing nothing took 4.98 ms. A trivial fragment shader took 5.63 ms. Replacing only general indexed texture samples with a constant took 10.21 ms. These diagnostic changes alter visibility and overlap. Their savings cannot be added. One diagnostic baseline image differed once and the issue did not recur in nine restored runs.

### Decoded texture cache

The previous per-pass scratch buffer covered about 7.5% of indexed triangle area. The fight used 28 texture and palette pairs. The new Metal array holds 64 slices of 256 × 256 packed colors (16 MiB, previously 2 MiB). Reuse requires matching texture layout and palette contents. Writes to overlapping GS pages invalidate a slice. A slice used by the current pass cannot be evicted.

The final frame and GS memory matched the reference. A temporary comparison found no differences across 1.46 billion fragment samples. Plain clamp was absent from the recording. Mipmapped, nearest-filtered, oversized and region-repeat textures retain the general path. Check other fights and texture churn before generalizing this result.

## Roadmap

1. Specialize common indexed triangle shaders and verify how they interact with pre-decoding.
2. Evaluate hardware filtering against exact GS integer interpolation. Preserve palette and alpha behavior.
3. Measure which original-resolution draws are actually consumed by later passes or game reads. Keep original memory semantics.
4. Trace the camera and culling together. VU1 program 0x2700 at quadword 0x07c is a candidate, not a confirmed camera. Preserve vertical framing, HUD proportions and movie aspect. Test fixed cameras for missing geometry.
5. Profile native geometry processing and remaining CPU translation costs after the GPU changes. Replace individual hot operations only with measured wins.
6. Validate true widescreen in live gameplay, menus, cutscenes and effects-heavy fights. Rendering a recorded 4:3 frame into a wider target measures pixel cost only.

## Indexed shader specialization

The general path now specializes by index width and wrap mode, shares row and column calculations between taps, and uses 16-bit integer weights. Before the decoded cache was added, this took 13.26–13.29 ms versus 14.22 ms for the original. A temporary address check found no mismatches in 151 million cases. The replay covered T4 and T8 repeat and T8 region clamp. Other modes still need scene coverage.

The combined build took 12.20 ms in two runs. Completion intervals reached 16.50–16.57 ms at p95 and 16.75–16.82 ms at worst. Both runs matched the final image and GS memory. The two optimizations overlap. There was no measurable extra win over the cache alone on this fight. Specialization still applies to triangles outside the cache.

A 4-bit texture view, skipping equal palette indices, merging filter branches with 16-bit coordinates and a palette texture view gave no clear gain. Grouping all taps into one load cost about 0.25 ms more. These changes were removed.

The first 3024 × 1899 benchmark request produced a 2532 × 1899 picture because of the 4:3 size constraint. Its 12.23 ms result is excluded from widescreen measurements.
