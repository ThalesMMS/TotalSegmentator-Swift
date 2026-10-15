# Official TotalSegmentator weights for MLX Swift

This workflow converts official TotalSegmentator checkpoints before compilation.
The app loads local safetensors files through MLX Swift and does not run Python.
No model is downloaded during inference. The bundled model is the anatomical
Dataset297 (`total` fast). Since Isis issue #2753 the converter takes any open
dataset of the task catalog.

## Pinned inputs

| Input | Reference |
| --- | --- |
| Task configuration | `Sources/TotalSegmentatorCore/Resources/TaskCatalog.json`, generated from upstream `d75c48d` (issue #2752) |
| Archive and file hashes | `tools/mlx_source_pins.json` |
| License | upstream `LICENSE`, SHA-256 `c71d239d…0ab4`, read from the pinned checkout beside Isis (`--license`) |
| Layout reference | [`shirtlessman/totalsegmentator-mlx` at aa64d4c](https://github.com/shirtlessman/totalsegmentator-mlx/blob/aa64d4c0b78ad4cd93bdf83bd9fb04ba23cba1af/mlx_port/convert_weights.py) |
| Offline environment | `requirements-mlx-export.txt`, exact package versions, Python 3.14.7 on macOS 26 arm64 |

The catalog gives, per dataset:

- the release URL and folder name;
- the trainer, plans and nnU-Net configuration (`3d_fullres`, `3d_fullres_high`, `3d_lowres_high`);
- the folds: a list, or `all`, which converts every `fold_N` the archive has;
- the step and outer resampling of the tasks that run the dataset.

The converter refuses a dataset in the following cases:

- the catalog marks it licensed;
- it belongs only to excluded tasks;
- it has no published weights;
- the tasks that run it disagree on these settings.

`tools/mlx_source_pins.json` pins, per dataset, the SHA-256 of the upstream ZIP and
of the `plans.json`, `dataset.json` and `fold_N/checkpoint_final.pth` extracted from it:

- **First conversion:** a dataset without a pin is converted only with `--pin`. The
  measured hashes are written after the conversion succeeds; review them in the diff.
- **Later conversions:** any difference aborts before a checkpoint is loaded.

## Prepare the bundles

Run from `TotalSegmentator-Swift/` on the Mac, with the upstream checkout at `../../TotalSegmentator`:

```bash
python3.14 -m venv .mlx-export-venv
.mlx-export-venv/bin/pip install -r requirements-mlx-export.txt
cd tools
../.mlx-export-venv/bin/python prepare_mlx_model.py --dataset 297 \
  --download --cache ../.mlx-models/source --output ../.mlx-models/v2/297-float16 --dtype float16
# A dataset converted for the first time also takes --pin.
../.mlx-export-venv/bin/python prepare_mlx_model.py --dataset 775 --pin \
  --download --cache ../.mlx-models/source --output ../.mlx-models/v2/775-float16 --dtype float16
```

Conversion rules:

- **No overwrite:** the command refuses an existing output directory.
- **Atomic output:** the bundle is staged and moved into place only when complete.
  A failure, including an unsupported architecture, leaves nothing behind.
- **Extraction:** downloads and extraction stay in the cache, outside Git. Only the
  pinned files are extracted from the archive, never executable files.

**Architecture.** It comes from `plans.json` → `configurations[<configuration>]`,
following `inherits_from`, in both plan formats:

- the old one: `UNet_class_name`, `conv_kernel_sizes`, `pool_op_kernel_sizes`,
  `n_conv_per_stage_encoder`, …;
- the new one: `architecture.arch_kwargs`.

The MLX backend runs a `PlainConvUNet` with one input channel, affine instance
normalization, leaky ReLU after the normalization and convolutions with bias.
Anything else, such as `ResidualEncoderUNet` or batch normalization, stops the
conversion with a `NotImplementedError` naming what is missing.

### Bundle v2 (`ts-mlx-bundle-v2`)

A bundle holds these files:

- `mlx-manifest.json`;
- one `weights-foldN.safetensors` per fold;
- the original `plans.json` and `dataset.json`;
- `LICENSE-TotalSegmentator.txt`;
- `NOTICE.txt`, which names the dataset, the tasks that use it, the folds, the
  source URL and release, and the attribution.

The manifest records:

- **Identity:** the dataset and its folder, the tasks and profiles that run it,
  the catalog format and upstream commit, the trainer, the plans and the configuration.
- **Model:** the explicit architecture, the patch size, dtype and layouts, and the labels.
- **Inference:** the preprocessing plan, the outer resampling from the catalog
  (`null` when the plan alone resamples) and the sliding window. The window takes
  its step from the catalog and runs without mirroring, because TotalSegmentator
  predicts without TTA whatever the trainer allows; the checkpoint's own axes are
  kept per fold as `checkpointMirrorAxes`.
- **Per fold:** the weights file, its SHA-256 and the source checkpoint SHA-256,
  with tensor provenance.
- **Provenance:** the archive and source hashes, the loader settings and the
  environment versions.
- **Files:** the SHA-256 of every other file of the bundle.

The app reads v2 only since Isis issue #2754, and the bundle it ships is the Dataset297
FP16 conversion above.

### Reconversions (2026-09-24)

Two conversions of each dataset below produced identical weights and manifests.
Dataset552 was added for Isis issue #2755, as the open dataset with anisotropic kernels.
For Dataset297 the weights are byte-identical to the bundled ones.

| Dataset | Task | Configuration | Folds | FP16 weights | FP32 weights |
| --- | --- | --- | --- | --- | --- |
| 297 | `total` fast | `3d_fullres`, 3 mm | 0 | `f883c389…` (bundled) | `036b0def…` |
| 298 | `total` fastest | `3d_fullres`, 6 mm | 0 | `15b35b3e…` | `88ec6f58…` |
| 775 | `head_glands_cavities` | `3d_fullres_high`, 0.75 × 0.75 × 1 mm, six stages, last stride 1 × 2 × 2 | 0 | `b9b3eb41…` | `5846b2a9…` |
| 315 | `pleural_pericard_effusion` | `3d_fullres`, 1.5 mm, folds `all` | 0 (the only fold in the archive) | `4899f264…` | `485aace7…` |
| 552 | `ventricle_parts` | `3d_fullres`, 0.44 × 0.44 × 1 mm, first kernel `[1,3,3]`, second stride `[1,2,2]`, patch 64 × 192 × 160 | 0 | `8ebfdb65…` | `8dc2ac0f…` |

No open dataset of the catalog has more than one fold. `pleural_pericard_effusion`
runs `all` folds upstream, but its archive holds only `fold_0`. The other `all` task,
`brain_aneurysm`, is excluded. The per-fold path is covered by the unit tests.

### Equivalence report

```bash
../.mlx-export-venv/bin/python mlx_bundle_equivalence.py --bundle ../.mlx-models/v2/775-float16 \
  --cache ../.mlx-models/source --report ../validation/mlx/conversion/775-float16-equivalence.json
```

For each fold, the report runs two comparisons:

- **Patch:** the logits of the bundle's weights in the Python MLX network
  (`tools/mlx_plain_unet.py`) against the official checkpoint in PyTorch, on a
  patch of the public upstream CT.
- **Volume:** the official nnU-Net CPU predictor runs on a crop of that CT twice,
  once with each network. The two runs share preprocessing, Gaussian, FP16
  accumulation and export, without TTA.

The label maps must pass the full-volume gates below: agreement, eligible Dice,
and no structure disappearing. The report keeps hashes and metrics only. The
reports of the bundles above are in `validation/mlx/conversion/`.

Results on 2026-09-24 (552 on 2026-09-25), fold 0 of each bundle:

| Bundle | CT | Patch max \|Δ\| | Patch argmax | Volume agreement | Min. Dice (n ≥ 100 vox.) | Structures | Missing |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 297 FP32 | public | 1.6e-4 | 1 | 1 | 1 (57) | 61 | none |
| 297 FP16 | public | 6.6e-2 | 0.99996 | 0.99993 | 0.99769 (57) | 61 | none |
| 298 FP32 | public | 3.4e-4 | 1 | 0.999999 | 0.99998 (47) | 61 | none |
| 298 FP16 | public | 9.8e-2 | 0.99958 | 0.99983 | 0.99721 (47) | 61 | none |
| 315 FP32 | public | 1.5e-4 | 1 | 1 | 1 (2) | 2 | none |
| 315 FP16 | public | 1.9e-2 | 0.999998 | 0.99986 | 0.99946 (2) | 2 | none |
| 775 FP32 | head | 1.3e-4 | 1 | 1 | 1 (17) | 17 | none |
| 775 FP16 | head | 4.1e-2 | 0.99999 | 0.99999 | 0.99951 (17) | 17 | none |
| 552 FP32 | head | 3.5e-4 | 1 | 1 | 1 (1) | 2 | none |
| 552 FP16 | head | 6.1e-2 | 1 | 1 | 1 (1) | 2 | none |

- **Other CT:** `--ct` and `--ct-sha256` take another NIfTI CT. The public CT is
  abdominal, so a head task predicts nothing on it. Dataset775 and Dataset552 were therefore
  checked on an anonymized head CT from the local sample corpus, converted to
  NIfTI outside Git; the report keeps only its hash.
- **Memory:** `tools/mlx_plain_unet.py` convolves in depth slabs. MLX unfolds a 3D
  convolution into one matrix product, and a 128³ patch otherwise needs a buffer
  larger than Metal allows.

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

Both hashes were reproduced on 2026-09-19 after the lock moved `torch` from 2.10.0
to 2.13.0 and `torchvision` from 0.25.0 to 0.28.0 for Dependabot alert #24 (issue
#2515). The weight files are byte-identical; the manifest differs only in
`versions.torch`, which records the environment that produced it.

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
managed model directory (Isis issue #2754).

**Trust.** The store accepts a bundle, whether included, downloaded or imported, only
when its manifest matches an entry of `ModelBundles.json` in the core package. The
entry lists, per dataset and precision, the SHA-256 and size of every file. Then:

- every listed file must have that hash and size;
- the manifest must name exactly those files;
- the manifest must agree with the bundle's own `plans.json` (patch, spacing and
  network, in either plan format) and `dataset.json` (labels);
- the manifest must agree with the task catalog: task, profile, dataset, trainer,
  plans, configuration, step, outer resampling and label values;
- each fold's safetensors header must hold exactly the tensors of the declared
  architecture, with contiguous offsets.

Sizes come from the entry, not from a constant. `tools/register_mlx_bundle.py`
writes entries after a conversion and its equivalence report are reviewed.

**Installation.**

- The store copies the listed files in 1 MiB blocks, validates the staged copy,
  and publishes `<dataset>-<identity>` by an atomic move. The identity is the
  SHA-256 of the sorted file names and hashes.
- It holds security-scoped access to the source folder while copying.
- No GPU tensors are allocated. A failure or cancellation removes the staging
  directory and keeps the existing model. The actor serializes competing imports,
  and a repeated import reuses the verified directory.
- Model assets are excluded from backup.
- `installedModels(in:)` returns verified models with their dataset, tasks,
  precision and byte count. `remove(_:from:)` deletes only a managed directory,
  never the included model.

**Tests.** `MLXModelStoreTests` covers:

- a read-only included folder;
- corrupted weights;
- an untrusted manifest and a missing file;
- another dataset trusted or not;
- a declared architecture its tensors do not have;
- a manifest that disagrees with its plans;
- concurrent, corrupt, cancelled and symlinked imports.

The tests use the included bundle, and the converted Dataset775 when it is present
under `.mlx-models/v2/`. The device's offline cold start and load footprint remain
separate acceptance checks.

## Attribution

TotalSegmentator's open `total` task is covered by its upstream Apache-2.0 terms.
The bundle includes the pinned upstream license and attribution. This converter
does not use commercial subtasks or redistribute clinical test data in Git.
The layout transformations were checked against the cited MLX port; its code and
third-party converted weight downloads are not bundled into these artifacts.
