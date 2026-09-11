# Official total/fast weights for MLX Swift

This workflow prepares the anatomical Dataset297 checkpoint before compilation.
The iOS app loads a local safetensors file through MLX Swift and does not run Python.
No model is downloaded during inference.

## Pinned inputs

| Input | Reference |
| --- | --- |
| TotalSegmentator task configuration | [`a0d35d5996a9c096caed4184cededdbf2ede5268`](https://github.com/wasserth/TotalSegmentator/blob/a0d35d5996a9c096caed4184cededdbf2ede5268/totalsegmentator/map_tasks_config.py) |
| Official checkpoint | [Dataset297, release v2.0.0-weights](https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/Dataset297_TotalSegmentator_total_3mm_1559subj.zip) |
| Layout reference | [`shirtlessman/totalsegmentator-mlx` at aa64d4c](https://github.com/shirtlessman/totalsegmentator-mlx/blob/aa64d4c0b78ad4cd93bdf83bd9fb04ba23cba1af/mlx_port/convert_weights.py) |
| Offline environment | `requirements-mlx-export.txt`, exact package versions, Python 3.14.7 on macOS 26 arm64 |
| Task | `total`, `fast`, Dataset297, fold 0, CT at 3 mm |

The ZIP SHA-256 is `0baa2c8de2975600eb31801dd5c1825cd2b356f794498659cf3348714c073394`.
The checkpoint SHA-256 is `1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac`.
The converter also pins the original `plans.json`, `dataset.json` and license bytes.
It rejects other checkpoints, even if their folder or trainer has the same name.

## Prepare the bundles

Run from the repository root on the Mac:

```bash
python3.14 -m venv .mlx-export-venv
.mlx-export-venv/bin/pip install -r requirements-mlx-export.txt
.mlx-export-venv/bin/python tools/prepare_mlx_model.py \
  --download --output .mlx-models/total-fast-fp32 --dtype float32
.mlx-export-venv/bin/python tools/prepare_mlx_model.py \
  --download --output .mlx-models/total-fast-fp16 --dtype float16
```

Both commands refuse to overwrite an existing output directory. A repeat run should
use a fresh directory. `--source` can replace `--download` when the three verified
model files and `LICENSE-TotalSegmentator.txt` are already in the cache layout.
Downloads go to `.mlx-models/source/`. These directories remain outside Git.

The bundle contains `mlx-manifest.json`, `weights.safetensors`, the original
`plans.json` and `dataset.json`, `LICENSE-TotalSegmentator.txt`, and `NOTICE.txt`.
The manifest records tensor names, source and destination shapes, permutations,
dtypes, individual tensor hashes, the complete label map, package versions and
preprocessing parameters. MLX Swift reads its explicit architecture fields.

The converter uses `torch.load(weights_only=True)`. The pinned official checkpoint
contains NumPy scalars in its training log, so the loader admits only NumPy scalar,
dtype, Float32DType and Float64DType constructors after the exact checkpoint hash
matches. There is no `weights_only=False` fallback and no dynamic trainer import.
The separate reference tool instantiates the reviewed stock DNA `PlainConvUNet`.

## Network and memory contract

The architecture has five encoder stages with 32, 64, 128, 256 and 320 channels,
two convolutions per stage, four decoder stages, and one final 118-channel head.
Channel 0 is background; channels 1 through 117 use the original dataset labels.
The nominal input patch is `[112,112,128]` in depth, height, width order.

Activations use NDHWC. Ordinary convolution weights change from PyTorch
`[out,in,kD,kH,kW]` to `[out,kD,kH,kW,in]`. Transposed convolution weights change
from `[in,out,kD,kH,kW]` to `[out,kD,kH,kW,in]`. Bias and normalization vectors
keep their axes. Instance normalization uses epsilon `1e-5`, population variance,
and affine parameters. Leaky ReLU uses slope `0.01`.

The official state dictionary has 240 entries. The converter checks and removes
152 aliases, then removes six tensors belonging to three unused deep-supervision
heads. All 82 inference tensors remain. This produces these measured files:

| Variant | Bytes | SHA-256 |
| --- | ---: | --- |
| FP32 | 66,210,680 | `036b0def6204266e07d87dfb81a31633f98295313b5700436e3a1c909637f25e` |
| FP16 | 33,109,636 | `f883c389fb26b8af06583e8fd40097ecbf0c71c4a046c98f8809005c973dc6e4` |

These are weight-file sizes, not total runtime memory. Feature maps, logits,
sliding-window accumulation and viewer caches require separate measurement.
FP16 passed native parity on the public corpus and the private CT in the physical
iPad viewer. Operational acceptance still requires the final sampler, lifecycle,
offline and interaction gates; weight-file size does not establish those gates.

## Preprocessing differences that must remain explicit

The source image becomes canonical RAS. The current pinned TotalSegmentator outer
resampler uses SciPy order 1, `mode="nearest"`, and `grid_mode=False`. It reads
Float64 voxels, interpolates, then casts to Int32. When spacing is already 3 mm,
it returns the image before that cast. The older Swift historical recipe used
cubic outer interpolation, which must not be assumed equivalent to this version.

nnU-Net receives reversed spatial axes, crops to the nonzero bounding box and uses
Float32 CT normalization: clip to `[-1004,1588]`, subtract `-50.38697721419439`,
then divide by `503.39235619144`. The plans' inner data interpolation order is 3;
it is an identity when the outer stage has already produced the same 3 mm grid.

The sliding-window step fraction is 0.5 and this trainer has no mirroring axes.
nnU-Net 2.6.2 constructs a Gaussian from a centered impulse with sigma `patch/8`,
scales the maximum to 10, casts to FP16 and replaces zero values with the minimum
nonzero FP16 value. Its accumulator is FP16. Initial full-volume comparison found
a Dice failure with the experimental FP32 accumulator's different rounding. The
native default therefore matches the official FP16 accumulation explicitly.
The manifest names the reference and candidate dtypes separately; patch-forward
agreement alone does not approve a different accumulation policy.

Unlike the reference MLX port, the native plan preserves score interpolation before
argmax. Changing that order changes boundaries. No clinical equivalence is implied
by tensor conversion or patch-forward agreement.

## Local validation

```bash
.mlx-export-venv/bin/python tools/mlx_conversion_test.py
.mlx-export-venv/bin/python tools/mlx_generate_reference.py \
  --output .mlx-models/golden-public-ct32 --size 32 \
  --report validation/mlx/weights/public-ct32-reference.json
.mlx-export-venv/bin/python tools/mlx_preprocessing_reference.py \
  --output .mlx-models/preprocessing-reference \
  --report validation/mlx/weights/public-preprocessing-reference.json
```

The first reference runs the complete trained network on a center patch of the
public upstream CT. It emits raw little-endian Float32 NDHWC input, logits and
selected intermediate activations. Restoring the exported FP32 safetensors into
PyTorch must produce exactly the same forward result. The input uses real public
CT values and official anatomical weights, rather than the old threshold model.
This remains a patch test, not a full-volume segmentation comparison.

The preprocessing reference covers three distinct upstream CT files and records
hashes, axes, spacing, crop bounds and normalized values. Independence of patient
identities has not been established. Source volumes and all image-derived arrays
remain in `.mlx-models/`; only metadata and metrics belong under `validation/`.

The initial run passed five converter tests, exact FP32 round-trip forward on the
public 32-cube, and two deterministic conversions of each precision with identical
weight hashes. A nominal `[112,112,128]` public CT patch is available with
`--nominal`; add `--intermediates` when debugging encoder and decoder stages.

Complete CPU references and comparisons use:

```bash
.mlx-export-venv/bin/python tools/mlx_full_volume_reference.py \
  --output .mlx-models/full-volume-reference --threads 2 \
  --report validation/mlx/weights/full-volume-reference.json
.mlx-export-venv/bin/python tools/mlx_compare_segmentations.py \
  --native-root .mlx-validation/volumes/fp32 --precision fp32 --surface-metrics \
  --output .mlx-validation/volumes/fp32-comparison.json
.mlx-export-venv/bin/python tools/mlx_compare_test.py
```

The CPU reference calls the pinned nnU-Net predictor, including its actual FP16
Gaussian and accumulation. It restores labels to the source shape and affine.
Two runs produced identical labels for all three public files. Each fits one
nominal patch, so this corpus does not validate overlapping patches. The manifest
records padding, patch origins, labels, hashes and timings.

The comparator requires native `result.json` metadata to identify network
precision, weights hash, accumulation policy and original-grid geometry.
It accepts the CLI `ts-mlx-volume-result-v1` format and the iPad viewer's
`ts-private-viewer-labels-v1` schema, checking UInt8 payload size and layout for
the latter. `--precision` cannot relabel a run. The fixed acceptance gates are:

| Check | FP32 network | FP16 network |
| --- | --- | --- |
| Original-grid label agreement | >=0.999 | >=0.995 |
| Dice for each reference structure with >=100 voxels | >=0.995 | >=0.99 |
| Disappearing reference structures, regardless of size | None | None |
| Original shape | Exact | Exact |
| Original affine | Absolute tolerance 1e-5; relative tolerance 0 | Absolute tolerance 1e-5; relative tolerance 0 |

Either profile fails if any reference structure disappears, including small ones.
Small-structure Dice and absolute voxel counts remain in the report. These are
the thresholds in issues #15 and #10; the command does not allow weaker overrides.
Prepared normalized input is checked separately for equal shape and bit-for-bit
Float32 equality, matching the preprocessing reference tests. The official
reference uses FP16 Gaussian accumulation even for an FP32 network; reports
record accumulation and network precision separately.
Physical volume and signed volume differences are reported in mm³. Optional
`--surface-metrics` computes ASD and HD95 in mm from pooled bidirectional distances
between six-neighbor surface voxel centers. It uses each label's union bounding
box plus one voxel of padding and rejects sheared grids. Identical masks return
zero without a distance transform; absent structures return an explicit missing
status and null distances. HD95 can be zero when fewer than 5% of surface samples
move, so the report also retains ASD and voxel disagreement counts.

Native outer resampling matches all three preprocessing references bit for bit.
It follows SciPy's multiplication and summation order before the Int32 cast.
A bounded regression also covers a constant CT field whose sums round below the
next integer. The nominal Gaussian matches the official FP16 map exactly.
The private-viewer comparison has also passed, as detailed below. Final memory
sampling, repeated-run stability and lifecycle remain separate operational gates.

Private DICOM references can be generated entirely offline:

```bash
.mlx-export-venv/bin/python tools/mlx_private_dicom_reference.py \
  --dicom-zip /local/path/ct.zip --output .mlx-validation/private-reference \
  --alias private-ct --threads 2
.mlx-export-venv/bin/python -m unittest discover -s tools -p mlx_private_dicom_test.py
```

The generator selects the largest single-frame CT series, validates slice geometry,
and decodes per-frame rescale slope/intercept through SimpleITK/GDCM. It rejects
nonuniform or sheared grids. It writes source HU and normalized Float32 arrays,
original-grid UInt8 labels and private provenance. Arrays use little-endian,
x-fastest storage; metadata gives shapes, affines, crop bounds and hashes.
The reference uses the same pinned preprocessing and nnU-Net no-TTA predictor as
the public cases, including overlapping patches when the volume requires them.
Use `--preprocess-only` followed by `--resume-inference` to split preparation from
the CPU forward. A completed inference cannot be overwritten by the resume mode.
All files from this command, including metadata and logs, must stay local in the
ignored output directory. Generated JSON reports omit identifying tags and source
filenames. The private `source-dicom` directory contains intact DICOM copies and
is not anonymized; neither that directory nor the complete output is publishable.

The local CT461 Mac comparison exercised eight overlapping patches. FP32 produced
identical labels to the official reference. FP16 achieved agreement 0.9998488685
and minimum eligible Dice 0.9951023715; no reference structure disappeared.
Both passed the fixed gates, including original-grid geometry. Maximum per-structure
ASD was 0 mm for FP32 and 0.04843 mm for FP16; HD95 was 0 mm for both.
Single-run pipeline times were 43.22 s and 36.19 s, respectively, excluding source
NIfTI decoding. These are Mac measurements and do not establish iPad memory use,
latency or repeated-run stability. The
[sanitized summary](../validation/mlx/volumes/ct461-mac-summary.json) records model,
reference and executable checksums with aggregate metrics; it contains no source
geometry, input hashes, source filenames or medical image data.

Four physical iPad FP16 viewer processes also passed. The initial
capture's 3,479,670 normalized Float32 values were bit-identical to the reference;
later processes preserved that input export. All four original-grid label
exports were identical to each other and the Mac FP16 output. Geometry passed
for the normalized capture and each restored label volume. The
[physical fidelity summary](../validation/mlx/volumes/ct461-ipad-fidelity-summary.json)
contains aggregate metrics only. These are first-call exports from separate
processes; resource limits and the complete repeated-run protocol are tracked
separately.

One [physical FP32 export](../validation/mlx/volumes/ct461-ipad-fp32-fidelity-summary.json)
also passed, with labels bit-identical to official PyTorch and Mac FP32 output
(agreement and Dice 1, no disappearing structures, correct original geometry).
That process reused the initial normalized export; it did not produce a new
independent capture of the prepared input.

Compare an unchanged viewer export with the local reference using:

```bash
.mlx-export-venv/bin/python tools/mlx_compare_viewer_benchmark.py \
  --reference-root /local/reference --native-directory /local/viewer-export \
  --precision fp16 --surface-metrics --output /local/viewer-comparison.json
.mlx-export-venv/bin/python tools/mlx_viewer_compare_test.py
```

The helper checks the prepared Float32 buffer and its geometry, then applies the
same full-volume label gates. A one-ULP input difference fails even when the final
labels match. Keep its detailed report local because it includes image-derived
checksums and per-structure metrics.
The [comparator test record](../validation/mlx/weights/comparator-tests.json)
lists the commands and results of 16 synthetic CPU tests, with no failures or skips.

## Installing a prepared model on the device

`MLXModelStore.shared.install(from:to:)` imports a local bundle into the app's
managed model directory. It copies only the six expected files in 1 MiB blocks,
checks pinned model/configuration/license hashes, validates the 82 safetensors
headers and offsets, and publishes a directory named from the content hash by an
atomic move. It holds security-scoped access to the source folder while copying.

Installation does not allocate GPU tensors. Failure or cancellation removes
staging and preserves the existing model. The actor serializes competing imports;
repeated imports reuse the verified directory. Regenerable model assets are
excluded from backup. `installedModels(in:)` returns verified versions, precisions
and byte counts; `remove(_:from:)` can delete only a managed model directory.
New model formats require an explicit update to the supported bundle contract.
Six Store XCTest cases passed against the official FP32 bundle in a macOS Release
test runner, with no skips. The device's offline cold start and load footprint
remain separate acceptance checks.

## Attribution

TotalSegmentator's open `total` task is covered by its upstream Apache-2.0 terms.
The bundle includes the pinned upstream license and attribution. This converter
does not use commercial subtasks or redistribute clinical test data in Git.
The layout transformations were checked against the cited MLX port; its code and
third-party converted weight downloads are not bundled into these artifacts.
