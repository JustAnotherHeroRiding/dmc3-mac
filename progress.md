# DMC3 Mac performance and widescreen progress

The goal is to show more of the world at the display's usable aspect ratio, with 50 PAL updates per second and a 20 ms budget per update. The target panel has 3024 × 1899 usable pixels. The 4:3 picture occupies 2532 × 1899.

## How to read the results

Unless otherwise indicated, measurements use the Apple M4 Pro and a local recording of 90 Mission 1 combat updates in Fast Metal mode. The recording, reference image and generated code stay outside Git. GPU time is average busy time per update. The 95th percentile and maximum describe gaps between GPU completions. They do not measure input latency. The offline replay excludes game simulation and presentation.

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

1. Completed for Mission 1 — decoded texture reuse, indexed shader specialization and a wider camera. Retain integer filtering and the original GS path based on the experiments below.
2. Implemented for the shop fight — center fixed overlays and preserve full-width fades. Check other draw orders and film borders.
3. Next — test interactive preset changes, menus, movies and fixed cameras. Look for late object appearances near the new edges. Capture an effects-heavy boss and compare slow updates against the shop fight.
4. Use those traces to rank remaining GPU work by time. Revisit original-resolution draws only with evidence that later reads can be served correctly.
5. Profile native geometry processing and CPU translation costs after the GPU changes. Replace individual hot operations only with measured wins.

## Indexed shader specialization

The general path now specializes by index width and wrap mode, shares row and column calculations between taps, and uses 16-bit integer weights. Before the decoded cache was added, this took 13.26–13.29 ms versus 14.22 ms for the original. A temporary address check found no mismatches in 151 million cases. The replay covered T4 and T8 repeat and T8 region clamp. Other modes still need scene coverage.

The combined build took 12.20 ms in two runs. Completion intervals reached 16.50–16.57 ms at p95 and 16.75–16.82 ms at worst. Both runs matched the final image and GS memory. The two optimizations overlap. There was no measurable extra win over the cache alone on this fight. Specialization still applies to triangles outside the cache.

A 4-bit texture view, skipping equal palette indices, merging filter branches with 16-bit coordinates and a palette texture view gave no clear gain. Grouping all taps into one load cost about 0.25 ms more. These changes were removed.

The first 3024 × 1899 benchmark request produced a 2532 × 1899 picture because of the 4:3 size constraint. Its 12.23 ms result is excluded from widescreen measurements.

## Hardware filtering and original GS dependencies

Metal bilinear filtering differed from GS integer rounding by one color level in 9.7% of random samples and 5.2% of smooth samples. The test covered 16.6 million samples per pattern and all 1/16 weight combinations. Keep hardware gather with integer interpolation.

A conservative backward analysis of 10,493 original-resolution batches found no entirely unused batch or tile. Later draws often sample earlier results. Ignoring these texture reads would incorrectly flag roughly 28% of primitive and tile pairs. Removing 512 fully covered entries per update saved no measurable time (12.16–12.23 ms versus 12.07–12.24 ms). The change was reverted. Triangle textures were tracked by whole pages and other buffer formats were conservatively retained.

## Wide Metal surfaces

The offline compare tool now accepts `wide` as its mode. Three 3024 × 1899 replays measured 13.63–13.73 ms GPU and 17.85–18.11 ms p95. Worst intervals were 18.12, 18.81 and 27.53 ms. The 4:3 control measured 12.02–12.03 ms with identical final pixels. GS memory matched for all runs.

This measures fill cost using the original camera. The wider surface alone stretches the recorded scene. It does not measure the additional geometry of a wider camera. This experiment preceded the camera and presentation changes below.

## Widescreen camera and presentation

Choose Window → Widescreen (Fast Metal) with ⌘5 and use ⌃⌘F for fullscreen. Balanced remains the startup preset. The new mode uses the unobstructed display area up to 4096 pixels per side. Original-resolution films and menus retain their 4:3 presentation.

Writing a camera value once per field failed because the game replaced it. Adjusting just one VU1 matrix reached about 0.1% of vertices. Instead, identify perspective matrices as VIF1 uploads them and scale the horizontal projection and matching clipping transform together. A prototype comparison found no changes in 10,108 early menu and movie vertices. In matched gameplay batches about 98.9% of 9.75 million vertices followed the new projection. This comparison excludes batches whose vertex count changed.

With stricter matrix matching, the silent offscreen Mission 1 run at 3024 × 1899 averaged 11.33 ms elapsed and 11.31 ms GPU over fields 2091–3520. The last 100 combat updates averaged 12.11 ms elapsed, 12.03 ms GPU and 5.29 ms game CPU. CPU and GPU overlap. Captures show extra scenery on both sides of the shop. These averages do not establish a worst-case frame time.

Still to check are CPU-side culling at the new edges, effects in other missions, and interactive preset changes. The app and the silent harness use the same camera code. The harness bypasses window presentation.

## Widescreen combat reference

A second silent capture of fields 3521–3620 measured 12.12 ms elapsed and 12.03 ms GPU per update. Replaying those 100 updates at 3024 × 1899 before HUD correction took 12.08 ms GPU on average. Completion intervals were 11.98 ms median, 12.70 ms p95 and 17.74 ms maximum. No interval reached 20 ms. The longest individual command buffer lasted 32.83 ms because buffers can overlap. Throughput alone does not bound latency. Original and high-resolution runs ended with identical GS memory.

The ignored local directory `build/mission1-profile` contains `wide-combat-gs.bin.gz`, the route, profile and replay timings. The capture includes actual widened geometry and can be reused for renderer comparisons.

## HUD, menus and fades

The game clears depth between world effects and overlays in all 3,500 drawing fields of the 3,621-field sample. No perspective-textured primitives followed that clear. Center the overlay in the middle 2532 columns of the wide picture. The first attempt also squeezed fades. The corrected rule keeps all 56,000 untextured full-height strips wide. It also recognizes 347 directly uploaded pictures as likely movie or logo frames.

The silent scene measured 11.98–12.07 ms GPU before and 12.07–12.09 ms after. This change preserves proportions. Three offline replays of the final camera recording averaged 12.04 ms GPU each, with 12.67–12.74 ms p95 and 16.69 ms worst across 300 completion intervals. GS memory matched in every comparison. The 4:3 control averaged 12.06 ms and its last image matched the reference byte for byte. The wide combat image shows an unstretched lock-on ring and centered HUD with scenery on both sides.

The route switched to wide after field 2090. Verify earlier title screens and movie borders separately. Side areas beside centered imagery may retain previous content. A different depth-clear sequence may leave overlays stretched. Check moving lock-on targets and CPU-positioned effects in other rooms.

## Mission 1 stripes and audio interruption

The affected app still ran game code, sound emulation and rendering during a three-second sample. The renderer waited for work in 263 of 349 samples. This excludes a continuing deadlock during that sample. It does not explain the earlier interruption.

A silent original-resolution route reached 21,140 updates without skipped parity, sound-clock drift or stream starvation. The first 12,440-update wide route had no unexpected scanline mask writes or overlong VU1 packets. Neither exercised real audio output. Two tentative fixes for self-sampling and interlace history were withheld because neither explained persistence across a mission restart.

The extended wide route produced malformed commands at field 22,664. Two packets were overlong, one reaching 82,312 quadwords. All 81 stray scanline mask writes left the active bits clear. Deliberately setting SCANMSK to 2 later froze even rows while odd rows changed. That is a symptom reproduction only. The incident and its audio trigger remain unconfirmed.

### Capture an incident

Use Window → Capture Incident (⌘⇧D) before changing modes or quitting. Wait for the window title to show the result. Each capture stays local in `build/incidents` or `~/Library/Logs/DMC3`. It contains pictures before and after readback, a four-field graphics replay, register and audio counters, and up to 30 seconds of timing history. There is no recording of audio samples or saves. Readback may briefly stall or refresh surfaces. If no field arrives for ten seconds only counters are available.

An offline check fed ten updates from the wide combat recording through the app capture code. Both PNGs, diagnostics, history and the replay were written. The four captured fields replayed with identical final graphics memory in both modes. The interactive shortcut and live audio path remain to be checked.

## Widescreen command corruption fixed

The matrix recognition introduced by `afffea3` accepted a window one quadword out of alignment at updates 22,664 and 22,666. Its final column included a GIF packet header. Horizontal scaling changed 0x8001 (one loop with the end bit set) to 0x6b2d (27,437 loops with no end bit). This explains how geometry values reached unrelated graphics registers. The bad packets were also present with Metal drawing disabled.

Reject matrix candidates containing subnormal or nonfinite elements before modifying either matrix. On the same sequence to update 22,700 the guard rejected two matches. The fixed wide run and unchanged-camera control each had zero overlong packets and a maximum of 181 quadwords. No scanline register writes occurred in the fixed run. A subsequent full Metal verification was stopped to avoid competing with live play. The fix is verified at packet generation. The exact user image and audio failure remain unconfirmed. The local input sequence is in `build/mission1-profile/incident-route`.

## Mission 3 cutscene framing

The overlay rule in `e343b01` centered the cutscene bars inside the old 4:3 frame. Each bar consists of eight columns of plain black triangles, each 64 game pixels wide. Keep these untextured black strips full width when they meet the upper or lower edge. Textured HUD and subtitle draws still use the centered area.

On the 3024 × 1900 capture, both 246-pixel margins of the bars went from 0% to 100% black. Scene pixels between the bars matched exactly. Replaying the earlier four dialogue fields in wide mode also filled the side gaps while the center 2520 columns including subtitles matched byte for byte. Both runs preserved GS memory. The dialogue recording used the original camera and checks overlay placement only. Other menus with similarly shaped black panels still need inspection.

## Live confirmation of the striped picture

Capture 225848 came from the process launched at 22:45:12, before the packet and framing fixes were installed. The first masked field logged 403 SCANMSK writes and 25,420 writes to undefined registers. The final mask was 2. Two draw intervals reached 352 and 583 ms. The captured replay showed colored stripes. Clearing just SCANMSK in a temporary copy restored the readable pause menu. This confirms the immediate cause of the stripes. The altered replay had a GS memory mismatch, so clearing the mask alone is not a repair. The capture begins after the triggering VU1 upload and cannot independently prove its origin.

## Mission 3 dialogue and audio starvation

The first live capture covered 1,500 updates over roughly 50 seconds with hundreds of audio gaps. The CPU sample found the game handing off work to a full queue in 254 of 419 samples and the renderer waiting for the GPU in 341. A concurrent offscreen benchmark competed with play and was stopped. A later shot had 1,452 wide updates at 19.98 ms on average with no new audio gaps. The scenes differ, so these are not controlled comparisons.

A four-field dialogue replay traced the main overhead to repeated uploads of subtitle letters to one texture address. The 64 target self-reads cost about 0.5 ms. Small, freshly uploaded 4-bit sprite textures now get separate copies in the command buffer pool so successive letters can share a batch. This uses up to 3 MiB of extra shared buffer storage. Batches fell from 164 to 41. Alternating trials measured median GPU time of 16.75 to 10.13 ms in Balanced and 16.75 to 9.77 ms in Fast Metal.

The merged build passed Metal self-checks. The last picture matched byte for byte against the respective pre-batching reference in Balanced, Fast Metal and wide replays of dialogue, and in the second widescreen shot. Each comparison preserved original GS memory. These short replays verify graphics only. Live audio during dialogue and other small 4-bit sprites still need broader coverage.
