# Local backend validation, 2026-09-11

These results use the official Dataset297 weights converted by the repository's preparation tools, MLX Swift revision `ab924c82ead3b970caaa1c0ac11171de23f0305a`, Release builds with Xcode 26.6 and an Apple M4 Mac. Public CT fixtures are separate from the user's DICOM ZIP. The model input and reference output are Float32 NDHWC. The FP32 weights hash is `036b0def6204266e07d87dfb81a31633f98295313b5700436e3a1c909637f25e`.

| Case | Logits outside `1e-4 + 1e-3 * abs(reference)` | Labels different | Maximum absolute error | Peak active MLX bytes |
| --- | ---: | ---: | ---: | ---: |
| FP32 nominal patch, 112 × 112 × 128 | 0 / 189,464,576 | 0 / 1,605,632 | 0.00011444 | 1,973,791,592 |
| FP32 diagnostic patch, 32³ | 11 / 3,866,624 | 0 / 32,768 | 0.00028610 | 109,423,464 |
| Mixed FP16, FP32 source weights, nominal patch | 76,819,330 / 189,464,576 | 448 / 1,605,632 | 0.10140991 | 1,581,002,364 |
| Mixed FP16, FP16 source weights, nominal patch | 88,012,662 / 189,464,576 | 451 / 1,605,632 | 0.11146545 | 1,581,002,364 |

The FP32 nominal patch passed the original numerical tolerance and produced identical logits across repeated runs. The smaller diagnostic patch retains eleven tolerance failures, despite identical labels. The tolerance was not changed. Neither mixed-precision row passes the FP32 logit criterion; mixed precision remains experimental. Peak MLX memory excludes CPU copies, DICOM storage and app overhead. The full-logits diagnostic API adds a CPU array that the chunked volume path avoids.

One verified numerical difference is the reduction policy. [PyTorch's CPU batch-normalization implementation](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cpu/batch_norm_kernel.cpp) accumulates statistics for Float32 input using Double before storing Float32 means and variance sums. This backend computes the statistics in Float32 on the GPU. The 32³ diagnostic reaches a 2³ bottleneck, where small numerical differences can be amplified. That is a plausible contributor to its eleven outliers, not proof that every outlier has the same cause. The implementation does not transfer activations to the CPU to reproduce Double accumulation.

Thirty chunks cover all 118 channels. Their values matched the full-output path exactly for the FP32 diagnostic patch and the FP16 nominal patch. Attempting to unload the model from the suspended consumer failed as intended. A consumer cancellation propagated, released the output, and left the loaded model usable; the next prediction matched exactly. After cleanup, active MLX bytes returned to the weights alone: 66,226,648 for FP32 and 33,164,524 for FP16, with zero cache bytes in those runs.

The separate `cancellationCheck` callback was exercised before the second convolution block. Its error stopped the forward before any output chunk reached the consumer. GPU output and temporaries were released; the next prediction with the same loaded model matched exactly. This connects external cancellation tokens to block boundaries without sending MLX arrays outside their actor.

The original `convTransposed3d` call passed the small operator test but failed the nominal patch with nondeterministic maximum errors above 30. The Swift matrix-multiplication implementation removed that failure. This is a required nominal-size regression case, not an optional performance comparison. Its suspected upstream cause is temporary-buffer lifetime in the specialized transposed-convolution implementation; that cause has not been proved with an upstream patch.

Raw local reports are in `.mlx-validation/mac/`: `nominal-fp32-matmultranspose.json`, `patch32-fp32-matmultranspose.json`, `nominal-fp16-matmultranspose.json`, `chunks32-fp32.json`, and `nominal-fp16-bundle-chunks.json`. Physical-device results belong to the benchmark host reports. Mac results do not establish physical iPad acceptance, full-volume equivalence, or clinical accuracy.

The final Release test run passed three backend manifest/hash/path tests and all six model-store tests with the official FP32 bundle, with no skips. The store tests cover concurrent installation, cancellation, corrupt input, normalization changes, symlinks, removal and staging cleanup. The command used `ENABLE_TESTABILITY=YES` and `TEST_RUNNER_TS_MLX_BUNDLE` so the bundle path reaches Xcode's test process. The local build/test log is `/tmp/ts-mlx-tests-final.log`; the result bundle is under `/tmp/ts-mlx-mac-build/Logs/Test/`.

## Additional Python MLX comparison

The unmodified `shirtlessman/totalsegmentator-mlx` port at
`aa64d4c0b78ad4cd93bdf83bd9fb04ba23cba1af` ran the same public nominal patch with
MLX Python 0.30.6 and the reviewed FP32 bundle. All 189,464,576 logits passed the
original PyTorch tolerance; maximum absolute error was 0.0001449585 and labels
were identical. A direct Swift-to-Python-MLX comparison also passed all logits,
with maximum absolute error 0.0001487732 and identical labels.

`validation/mlx/weights/python-port-nominal-comparison.json` and
`swift-python-port-nominal-comparison.json` preserve per-channel failure counts,
mean/max errors and explicitly sampled error percentiles. The Python port performs
NumPy transfers between layers. Its time and memory are not measurements of the
Swift runtime or iPad app. These observations do not establish why native
transposed convolution failed in the earlier Swift implementation.

Reproduce the additional reference on the Mac:

```sh
.mlx-export-venv/bin/python tools/mlx_python_port_compare.py \
  --report .mlx-validation/python-port/report.json \
  --output-logits .mlx-validation/python-port/reference-logits.f32
# Use the Release ts-mlx-validate executable built as described in README.md.
ts-mlx-validate --model .mlx-models/total-fast-fp32 \
  --shape 112,112,128 \
  --input .mlx-models/golden-public-nominal/patch112x112x128-input.f32 \
  --reference .mlx-validation/python-port/reference-logits.f32 \
  --report .mlx-validation/python-port/swift-comparison.json
```

The tool downloads only the two pinned, hash-verified Python source files into
ignored validation storage. It requires a public reference and refuses to
overwrite an existing output-logits file. Python stays outside the app bundle.
