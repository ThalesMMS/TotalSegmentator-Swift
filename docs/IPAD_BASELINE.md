# Physical iPad validation (historical)

Since 2026-11-25 the reference device is the iPhone 13 Pro Max; current evidence is in
[IPHONE_VALIDATION.md](IPHONE_VALIDATION.md). This page keeps the earlier iPad Pro M4 measurements.

Related issues: [baseline #2](https://github.com/ThalesMMS/TotalSegmentator-Swift/issues/2) and [MLX operators #4](https://github.com/ThalesMMS/TotalSegmentator-Swift/issues/4).

## Engineering envelope v1

These are acceptance targets, not measured results or permission to allocate that much memory:

| CT-461-A target | Limit |
| --- | ---: |
| Whole process `phys_footprint` | 3 GiB |
| Increase attributable to segmentation | 2 GiB |
| Complete anatomical result | 180 seconds |

The effective allocation budget must also respect current `os_proc_available_memory`, with explicit reserve for the viewer and system. `recommendedMaxWorkingSetSize` is a Metal performance recommendation; it is not a jetsam limit. CPU and GPU share RAM. Metal allocations are already represented in the process footprint and must not be added to it.

## Hardware and toolchain proven on 2026-09-11

A signed Release application was installed and launched on the connected iPad Pro 13-inch M4 using Xcode 26.6, build 17F113. The device runs iPadOS 27.0 beta, build 24A5430a. The app measured these values directly:

| Measurement | Value |
| --- | ---: |
| `ProcessInfo.physicalMemory` | 7,732,772,864 bytes, about 7.20 GiB |
| `recommendedMaxWorkingSetSize` | 5,726,633,984 bytes, about 5.33 GiB |
| Metal device | Apple M4 GPU |
| Highest Apple family checked and supported | Apple 9 |
| Power condition | Charging |

No simulator was used for GPU validation. No debugger or Instruments profiler was attached to these runs. The sampler and signposts themselves were active. A later Instruments run must be labeled separately.

## Initial empty-host baseline

Four process launches passed: the first after installing the app, followed by three repeat launches. These are not three warm model runs. The fixture allocates a synthetic 128³ Float32 image and UInt8 label buffer, touches the contents, computes a checksum, and discards them. It does not execute a segmentation network or read patient data.

| Stage | Observed footprint |
| --- | ---: |
| Empty host | 10.1–10.4 MiB |
| Synthetic allocation and discard, process peak | 19.9–20.1 MiB |
| Dynamic process memory available | About 4.98 GiB |

The original timer period was 100 ms and observed gaps reached 102.10 ms. The period was first reduced to 90 ms with 1 ms leeway. The subsequent operator run observed a maximum gap of 90.96 ms, but a real-network run still reached 136.46 ms. The current sampler uses 50 ms on a user-initiated queue. The corrected operator run observed 51.02 ms, the nominal FP32 run 51.00 ms, and the nominal FP16 run 84.46 ms. Every report retains the configured interval and largest observed gap so scheduling delays remain visible.

Private evidence: `.mlx-validation/device/baseline-20260911T031918Z-summary.json` and each run's `report.json` and `samples.csv`.

## MLX 3D operators on the physical GPU

The signed Release host linked `TotalSegmentatorMLX`, with MLX Swift pinned to `ab924c82ead3b970caaa1c0ac11171de23f0305a`. Each precision ran once initially and three more times in the same process. The initial 56 checks passed:

- Conv3D with padding and stride 1.
- Conv3D with padding and stride 2.
- Transposed Conv3D with stride 2.
- InstanceNorm with Float32 reductions.
- LeakyReLU, channel concatenation, and spatial mean.

FP32 and mixed Float16 both passed. Convolution outputs in this small integer fixture matched exactly. The largest observed absolute error across the remaining operators was `2.3841858e-7`.

| Measurement | Result |
| --- | ---: |
| First FP32 suite | 1.511 s |
| Warm FP32 suite | 1.95–2.26 ms |
| First mixed Float16 suite | 0.379 s |
| Warm mixed Float16 suite | 1.85–1.96 ms |
| Whole process peak footprint | 55.34 MiB |
| MLX active / cache after unload | 0 / 0 bytes |
| Largest sampler gap | 90.96 ms |

These tiny operator times do not predict full-model or full-volume speed. This proves the required operators run on this physical GPU. It does not prove anatomical accuracy or the CT-461-A envelope.

Private evidence: `.mlx-validation/device/operators-20260911T032434Z-1/report.json` and `samples.csv`.

## Corrected transpose and nominal anatomical patch

The larger network gate exposed incorrect output from the upstream MLX transposed convolution. The backend replaced the model's `kernel=2, stride=2` transpose with eight matrix-multiplication phases and a reshape. A multi-channel phase-ordering test was added. All 64 operator checks passed on the physical iPad after this correction.

The physical host then executed the actual Dataset297 network at its trained 112 × 112 × 128 patch size, twice per precision. It compared all 189,464,576 logits per run against the offline PyTorch reference. The consumer transferred four output channels at a time and read matching reference files. It did not keep full CPU copies of the predicted and reference tensors.

| Physical measurement | FP32 | Mixed Float16 candidate |
| --- | ---: | ---: |
| Peak process footprint | 2.448 GiB | 1.564 GiB |
| Peak MLX allocator bytes | 1,973,791,592 | 1,581,002,364 |
| Exact label agreement | 100% | 99.971911%, 451 different voxels |
| Logits outside `atol=1e-4, rtol=1e-3` | 0 | 88,012,662 |
| Maximum absolute logit error | 0.000114441 | 0.111465454 |
| Mean absolute logit error | 0.000004700 | 0.003392128 |
| First iteration including reference I/O and comparison | 3.111 s | 2.990 s |
| Second iteration including reference I/O and comparison | 2.785 s | 1.926 s |
| MLX active/cache after unload | 0 / 0 bytes | 0 / 0 bytes |
| Largest observed sampler gap | 51.00 ms | 84.46 ms |

Both repetitions produced the same comparison result. FP32 passed the original numerical gate. Mixed Float16 is explicitly recorded as failed against FP32 logit tolerances; the small label difference needs the separately defined whole-volume accuracy gate before a default change. These timing figures include reference-file I/O and CPU comparison; they are not pure inference timings.

The FP32 host footprint is below the 3 GiB process target but its increase above an empty app exceeds the 2 GiB segmentation target. The larger Isis process and a complete CT still need measurement. The nominal patch is a model-correctness gate, not a completed whole-volume or viewer validation.

A prior 32³ diagnostic patch produced 23 out-of-tolerance logits with the earlier backend and exact label agreement. The corrected backend's Mac 32³ diagnostic still has 11 small logit outliers. That diagnostic must remain distinct from the trained-shape gate, which passed all logits on the iPad. Smaller arbitrary patches do not establish parity for the trained patch size.

Private evidence:

- `.mlx-validation/device/corrected-operators-20260911T033622Z-1/report.json`
- `.mlx-validation/device/nominal-fp32-20260911T033950Z-1/report.json`
- `.mlx-validation/device/nominal-fp16-20260911T034244Z-1/report.json`

## Twenty nominal forwards and a separate GPU trace

The physical host completed 20 trained-size forwards in one process for each precision, with all 189,464,576 logits compared per iteration. FP32 passed the unchanged numerical gate on every iteration. Mixed Float16 repeated the same 451 changed labels each time and remains failed against the FP32 logit tolerance.

| Measurement over 20 forwards | FP32 | Mixed Float16 |
| --- | ---: | ---: |
| Peak process footprint | 2.493 GiB | 1.808 GiB |
| Footprint between predictions | 170–190 MiB | 569–575 MiB |
| MLX active/cache after final unload | 0 / 0 bytes | 0 / 0 bytes |
| Total protocol duration, including reference comparison | 55.707 s | 42.228 s |
| Largest observed sampling gap | 51.04 ms | 54.09 ms |

The retained footprint did not grow cumulatively over these 20 repetitions. This is a nominal-patch lifecycle result; full-study repeated use still requires the Isis protocol.

A separate 10-second Metal System Trace attached to a real benchmark process. Exported trace data contains 304 GPU interval rows and zero command-buffer-error rows. Attachment required the physical identifier listed by `xctrace` and the exact running process PID obtained through `devicectl`; matching by app name failed. Profiling runs are excluded from the timing and footprint baseline above. Raw traces and device identifiers remain private.

Private evidence: `.mlx-validation/device/nominal-fp32-20-20260911T035450Z-1/`, `.mlx-validation/device/nominal-fp16-20-20260911T035247Z-1/`, `.mlx-validation/device/nominal-metal-udid-pid.trace`, and `.mlx-validation/device/metal-trace-summary.json`.

## Complete CT in the physical Isis viewer

The private CT-461-A study contains 512 × 512 × 461 voxels. The signed Release lab imported the original ZIP through the normal import pipeline, selected its study and largest CT series in the iPad navigation, and opened the 2D viewer flow. These runs prove the imported volume and overlay state in the Isis process; a real display capture is required to prove the visible, interactive viewer.

The older technical model path failed: its full-volume Double buffers reached a sampled 4.847 GiB, followed by signal 9. The matching iPad jetsam report confirms `per-process-limit`. Its last available-memory sample was 156.7 MiB and its largest sampler gap was 51.06 ms. The interrupted case was not repeated. It provides negative evidence for that legacy path, not a completed technical-inference baseline.

The compact MLX Float16 path then completed the entire CT in a fresh process, installed and selected its model through `MLXModelStore`, applied the compact result to the overlay state and discarded it.

| First complete physical run | Result |
| --- | ---: |
| Full pipeline, including preparation/restoration | 17.562 s |
| Process benchmark, including import and deliberate waits | 30.949 s |
| Peak process footprint | 2.2105 GiB |
| Last footprint sample before the pipeline | 376.5 MiB |
| Increase over that pre-call sample | About 1.843 GiB |
| Largest sampler gap | 50.97 ms |
| Restored compact labels | 120,848,384 bytes |
| Battery / thermal state | Charging, 80% / nominal |

The 3,479,670 prepared Float32 samples match the offline PyTorch input bit for bit. The restored labels meet the same volume gate as the Mac candidate: agreement 99.984887%, minimum eligible Dice 0.995102, correct shape/affine and no disappeared reference structures. The mask and prepared input were copied directly from the real app; no device export was rewritten for the comparison.

The stage named `examOpen` had a transient peak of 514.4 MiB, but its final pre-call footprint was lower. Admission calibration should use the footprint immediately before a call or a short steady baseline, not subtract a transient maximum. The initial 1,400 MiB Float16 reservation was below the measured increase. Admission version `ipad-ct461-v2` now reserves 2,200 MiB for Float16 and 2,850 MiB for Float32, based on the larger observed increases below plus a margin. The 3 GiB process ceiling and 256 MiB system reserve remain unchanged. This measured calibration is not a guarantee for every study or device.

Private evidence: `.mlx-validation/device/isis/7FDB5AAA-D3CF-4D30-B564-B9E233C74097/` and `legacy-jetsam.ips` for the failed technical case; `.mlx-validation/device/isis/6E53CDB4-EDBA-44B3-945A-21D8D7910D23/` and its adjacent comparison report for the successful complete anatomical case.

## Full-study repeated runs and sampling audit

Three independent Float16 processes completed CT-461-A in 17.562, 15.314 and 15.219 seconds. Peak footprints were 2.2105, 2.2639 and 2.2641 GiB, with maximum sampler gaps of 50.97, 54.89 and 51.00 ms. The largest measured increase over the final pre-call sample was about 1,940 MiB. Their exported masks were identical to each other and to the Mac Float16 candidate.

A separate process completed one initial call and ten warm calls, with a warm median of 15.326 seconds and a maximum of 16.915 seconds. All calls remained thermally nominal, and the process peak was 2.2822 GiB. These timings are observed evidence, but this protocol **failed the sampling gate**: two gaps reached 817.07 and 462.12 ms. It is not the final accepted performance protocol. The warmed baseline includes the 3D volume cached by Isis during its first call; cleanup should be compared with that warmed baseline, not with the initial 2D-only state.

A separate Float32 full-study run completed in 25.223 seconds with labels identical to the official PyTorch reference and the Mac Float32 run. Its total footprint was 2.8798 GiB, but its increase over the pre-call baseline was about 2,573 MiB, exceeding the 2 GiB incremental target. Its 106.90 ms maximum sampler gap also failed the cadence gate. The new conservative admission policy may reject this same case; passing under the earlier reservation does not imply acceptance under the new one.

The sampler now uses a separate serial disk writer, drains it before finalizing the report, and counts write failures explicitly. Reports distinguish inference completion from sampling acceptance; gaps above 100 ms or any read/write failure make the combined report fail. The new sampler and admission policy require a fresh physical protocol.

The legacy technical route now checks its validated voxel count and manifest channel count before constructing any Double input volume on iOS. It conservatively estimates source/canonical/restored volumes, score buffers and possible masks, then applies the same 3 GiB ceiling and 256 MiB reserve. Small CPU fixtures and the macOS route retain their behavior. This estimate does not bound every arbitrary graph; the earlier CT jetsam remains recorded as a failure before this protection existed.

Private evidence: the cold-process directories `6E53CDB4-EDBA-44B3-945A-21D8D7910D23`, `E7011347-4B3C-40ED-B49D-B9AFDAE67A5C`, and `221FAC25-0013-4C7E-9D7A-04F3EFCD8731`; the cadence-failed warm protocol `77322B2F-1954-4D4E-A58E-BDBBA9AB0501`; and the Float32 run `BE16000F-6B67-4A77-9552-DC3983432812`, all under `.mlx-validation/device/isis/`.

## Final cold-process protocol

The performance-protocol executable (`d57e27b9…`), with the asynchronous sampler writer, legacy admission guard and admission version `ipad-ct461-v2`, completed three new independent Float16 processes. This executable predates the later thermal/import-intent guards. They ran without profiling or screenshot capture.

| Process | Pipeline | Peak process footprint | Increase over final pre-call sample | Largest sampler gap |
| --- | ---: | ---: | ---: | ---: |
| 1 | 15.604 s | 2.2725 GiB | 1,885 MiB | 51.00 ms |
| 2 | 15.419 s | 2.1883 GiB | 1,782 MiB | 50.96 ms |
| 3 | 15.322 s | 2.2410 GiB | 1,838 MiB | 51.03 ms |

All three passed, with zero footprint-read or sample-write failures, nominal thermal state, and zero MLX active/cache bytes after each completed pipeline.

The separate final process then completed one setup call and ten warm calls. The setup took 15.245 seconds; the ten warm calls had a median of 15.160 seconds and a maximum of 15.331 seconds. The whole process peaked at 2.2655 GiB, with a largest measured per-call increase of 1,865 MiB. All eleven calls ended with zero MLX active/cache bytes. The 220.736-second protocol passed: its largest sampler gap was 54.25 ms, with zero gaps above 100 ms and zero read/write failures. Thermal state remained nominal. Warm pre-call footprints fluctuated from 440 to 603 MiB without cumulative growth. The median discard-stage footprint in the final one-second window after setup was 602.627 MiB (20 samples), versus 582.893 MiB after the tenth warm call (21 samples): a residual change of −19.734 MiB relative to the warmed baseline. This process footprint includes the viewer's retained decoded-volume cache; zero MLX counters do not mean the whole process is empty.

The accepted final cold/warm reports are summarized without patient or device identifiers in [`validation/mlx/ipad-final-protocol.json`](../validation/mlx/ipad-final-protocol.json). The prior cadence-failed protocol remains separate. Reports include the measured executable SHA-256 and source commit/dirty-state information. Source hashes collected after the run are explicitly named `sourceSnapshotAtCollectionSHA256`; they are not claimed to be a compile-time build manifest.

Private evidence: `.mlx-validation/device/isis/D17B2060-E2B6-4331-BD82-4DF3257F4A5C/`, `ED6C8C88-CFA2-4A0B-900D-E79D387CE24D/`, `031324C1-9C6F-483B-A4D5-DA1B3E0498C2/`, warm protocol `6A1E99CE-4F33-4674-8276-F0951F8628C6/`, and `final-cold-summary.json` in that parent directory.

## Cancellation on the physical viewer

With the corrected sampler and calibrated admission, the viewer first produced a complete Float16 mask, then started another inference. The lab acted during `patchInference` through the same cancellation entry point used by the UI.

| Action | Published cancellation acknowledgement | Worker cleanup | Previous mask | MLX active/cache; scratch files |
| --- | ---: | ---: | --- | --- |
| Direct cancel request | 0.035 ms | 54.09 ms | Preserved | 0 / 0 bytes; 0 files |
| Injected UIKit memory-warning notification | 0.030 ms | 68.31 ms | Preserved | 0 / 0 bytes; 0 files |

Both complete reports passed the sampling gate. The acknowledgement is the change of the published UI status to `Cancelando…`; it does not measure when a frame showing that status reached the display. The worker remains marked running until cleanup ends, and queued progress updates cannot overwrite cancellation. The notification test exercises the real UIKit observer and cancellation path but is **not a test of actual system memory pressure**.

Private evidence: `.mlx-validation/device/isis/C7D0DAF3-3E13-43DE-BFCC-91CC941FB531/lifecycle.json` and `.mlx-validation/device/isis/CC42BAAB-2490-4713-AA3C-752F6CCDDF12/lifecycle.json`.

## Physical admission checks

The guarded iOS legacy path refused the same oversized technical CT before creating its Double input. It returned the explicit legacy-budget error with a peak footprint of 511.14 MiB and completed the attempt in 9.53 seconds. The regression test independently verifies that the input factory is never called on rejection. This is a successful protection check; the inference report correctly remains failed.

The calibrated Float32 policy also refused the full CT through its ordinary admission check, with a 555.38 MiB peak and a 9.77-second attempt. No reservation or ceiling was overridden to fit it. Float32 numerical correctness was demonstrated in the earlier full-study run, but that run exceeded the incremental-memory target; the final device profile uses Float16.

Both rejected attempts retained sub-52-ms sample cadence and zero read/write failures. Private evidence: `.mlx-validation/device/isis/BBD962D0-2D6B-4362-B75C-EE52D09FDC14/` for the legacy guard and `0AB989F7-E22F-4F34-9860-D975ABDD9037/` for Float32 admission.

## Final lifecycle guard smoke and scene state

A later incremental build added the shared thermal policy and protected import autorun from a stale viewer/series/scene intention. Its full Float16 smoke passed and exported a mask bit-identical to the accepted earlier physical result. It is a separate executable and does not replace the earlier cold/warm protocol. The seven Mac overlay/admission/policy tests passed; the import-intent test checks the policy predicate, not a real delayed Files import.

The smoke's capture diagnostic found `UIApplication.State.inactive`, one `UIWindowScene` in `foregroundInactive`, and one key window. The capture helper correctly produced no foreground-active PNG. This proves a window existed for this run, but does not prove an interactive foreground display or visible frame completion. The earlier performance executable did not record scene/window states: those states remain unknown, rather than being retroactively labeled active or inactive. Reported pipeline times end when the compact result is published to the overlay state, not when an interactive frame is shown.

The same later build exercised injected `serious` and `critical` thermal policy arguments. Both refused a new run while retaining the previous mask, then cancelled a normal run during `patchInference`: worker cleanup took 55.65 and 53.84 ms, respectively. Both ended with zero MLX active/cache bytes and zero scratch files. The physical thermal state remained nominal; this is policy validation, not evidence of a hot-device stress test.

Sanitized reports: [`ipad-post-lifecycle-smoke.json`](../validation/mlx/ipad-post-lifecycle-smoke.json) and [`ipad-thermal-policy.json`](../validation/mlx/ipad-thermal-policy.json). Private runs: `AC513DD6-3258-47FB-AFAF-7FB3230B1AEF`, `D75BD112-5527-4E10-9F50-3F29D153204C`, and `FA915A70-4595-4851-A472-A0BE5C0EF9AA` under `.mlx-validation/device/isis/`.

## Real background transition

CoreDevice activated Settings during the second inference, then reactivated the same Isis process without forcing termination. The app recorded a real SwiftUI `scenePhase.background` transition before the cancellation request. The worker stopped in 968.86 ms, the previous mask remained intact, MLX active/cache memory was zero, and no scratch files remained. Both the lifecycle and sampling reports passed. No UIKit background notification was injected, no network setting was changed, and no XCTest automation was needed.

This verifies the background transition and resource cleanup. It does not establish foreground touch interaction or screenshot alignment. See [`ipad-background.json`](../validation/mlx/ipad-background.json); private evidence is `.mlx-validation/device/isis/9C58D3B0-4F44-4DE8-A636-E894AF13F780/` and `background-20260911T052545Z/`.

With the matching lab build already installed and the private device configuration prepared, repeat the protocol with an explicit local input:

```bash
python3 scripts/ios_device_background.py --input /absolute/path/to/private-study.zip \
  --model .mlx-models/total-fast-fp16
```

## Allocations diagnostic limitation

Two separate Allocations attempts on the later executable failed before collecting usable allocation stacks. Attaching to the exact process PID returned `Cannot find process`, although CoreDevice still reported that process alive, the physical device appeared online in the Instruments inventory, and the app's signed entitlements included `get-task-allow`. The alternate Instruments-owned launch stalled before creating any Isis process. Graceful stop signals were ignored; only that owned diagnostic process was then terminated.

Neither attempt is part of the performance baseline. These failures do not prove allocation types or the absence of a full Double volume at runtime. Float32 preparation and compact UInt8 output are established by the implementation and value/geometry tests; attribution of large allocations to runtime stacks remains unverified. The earlier successful Metal System Trace belongs to the standalone nominal-patch host and does not fill this separate gap.

See [`ipad-allocations-attempts.json`](../validation/mlx/ipad-allocations-attempts.json). Raw attempts remain in `.mlx-validation/device/isis/allocations-20260911T052659Z/` and `allocations-launch-20260911T052937Z/`.

## Reproduce locally

Keep device selection and signing team in environment variables `TS_BENCHMARK_DEVICE_ID` and `TS_BENCHMARK_TEAM`, or in ignored `.mlx-validation/device/config.json` with keys `device` and `team`. Do not include those identifiers in a published report.

```bash
python3 scripts/ios_device_benchmark.py --case baseline
python3 scripts/ios_device_benchmark.py --case operators --repetitions 1 --run-prefix operators
python3 scripts/ios_device_benchmark.py --case golden --repetitions 1 \
  --model .mlx-models/total-fast-fp32 \
  --golden .mlx-models/golden-public-ct32 --run-prefix golden-fp32
```

The golden mode runs one 32³ diagnostic patch four times in the same process, compares all 118 channels against the offline PyTorch reference, records MLX memory after each prediction, then unloads. It saves numerical failures as failed reports. It never calls the small patch a full anatomical segmentation. `--mixed-float16` selects mixed precision explicitly.

For the trained-shape numerical gate, prepare the reference files offline and run:

```bash
.mlx-export-venv/bin/python scripts/ios_device_prepare_reference.py \
  --source .mlx-models/golden-public-nominal \
  --output .mlx-validation/device/nominal-reference
python3 scripts/ios_device_benchmark.py --case nominal --repetitions 1 \
  --model .mlx-models/total-fast-fp32 \
  --golden .mlx-validation/device/nominal-reference --run-prefix nominal-fp32
```

The nominal gate requires at least 4 GiB of dynamically available process memory before it starts. It runs twice and preserves both comparison outcomes. To evaluate the candidate, select `--model .mlx-models/total-fast-fp16 --mixed-float16`; failures remain failures.

Use `--iterations 20` for the repeated nominal-forward protocol. This differs from `--repetitions`, which starts separate app processes.

The benchmark exports JSON and CSV into its local app container. The script copies them to `.mlx-validation/device`, adds the host Xcode version, source commit, dirty-worktree state and benchmark source hashes. Build and device logs remain private. `--skip-build` and `--skip-install` can reuse an existing build; these flags should only be used when source and installed app match.

For the Isis integration:

```bash
python3 scripts/ios_device_isis.py --input /absolute/path/to/private-study.zip --repeat-four
python3 scripts/ios_device_isis.py --input /absolute/path/to/private-study.zip --collect
```

The script uses a distinct DerivedData directory and a serial, consistent Release build. Overriding only the compiler's whole-module mode can make Xcode expect a dependency file the compiler no longer produces, so the script preserves SwiftPM's Release compilation mode. It copies the ZIP into the isolated lab app, preserves the original, and stages the technical model. The Release hook requires both the lab bundle ID and `--native-benchmark`. It imports through the regular import use case, opens the largest CT series, and runs the normal segmentation entry point. Reports contain stages and resource measurements, not DICOM identifiers or patient names. Add `--mlx --model .mlx-models/total-fast-fp16` to select the separately validated candidate explicitly.

`--iterations 11` runs one initial full-study call followed by ten calls in the same app process. `runs.json` records pipeline duration and thermal state for every completed call. `--wait` requests explicit lab-process exit and collects a report whose execution UUID must match the launched process. The first successful MLX result also writes the compact mask to private `NativeBenchmark/labels.u8`, with actual shape, affine, weight checksum and precision in `result.json`. These large artifacts stay local for comparison against the private reference and must not be published. `--capture` similarly saves private viewer screenshots and belongs in a separate visual run.

Before MLX timing starts, the driver installs and verifies the staged model through `MLXModelStore` in Application Support and persists its selection for normal app launches. Per-call metadata includes battery state, battery level and thermal state; uptime anchors align each call with the continuous memory CSV.

## Remaining baseline gates

The isolated host, corrected physical operator gate, and trained-shape FP32 numerical gate are proven. The following still need their own evidence:

- Real display capture of the anatomical overlay, including navigation/flip/zoom, and observed offline operation.
- A usable Allocations trace for runtime attribution of the large buffers.
- A real UI cancellation/series-change interaction and resource-pressure behavior beyond the completed background and direct-cancellation tests. An injected UIKit memory warning must remain distinct from real system pressure.

No full-volume acceptance is inferred from the empty-host, operator, or single-patch results.
