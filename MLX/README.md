# TotalSegmentator MLX Swift

Apple-only Swift 6 package. Add the local `MLX` directory to an Xcode app and link the `TotalSegmentatorMLX` library once. The root CPU package has no MLX dependency. Deployment declarations are iOS 17/macOS 14; the pinned dependency currently requires the Swift 6.3 toolchain. GPU evaluation requires Apple Silicon hardware; simulator calls fail explicitly.

The backend implements the audited Dataset297 `PlainConvUNet` for `total` at 3 mm. It accepts only the architecture in `mlx-manifest.json`, verifies the safetensors SHA-256 and all 82 tensor names/shapes, and returns 118 channels of logits. Converted weights are prepared with Python on the development machine. No Python, downloader, or remote inference runs in the app.

```swift
import TotalSegmentatorMLX

let session = MLXSegmentationSession.shared
let report = try await session.load(bundleURL: modelDirectory)
try await session.predictChunks(input: patch, shapeDHW: [112, 112, 128]) { channels, values in
    // values are NDHWC Float32, C = channels.count (four by default).
    // Add these channels to the corresponding overlap-weighted accumulator.
}
try await session.unload()
```

The input patch is already normalized, contiguous Float32 NDHWC with batch/channel size one. D, H, W map to the model axes, not directly to an assumed DICOM anatomical orientation. The full production patch is `[112,112,128]`; smaller multiples of 16 are accepted for numerical diagnostics, and do not establish volume parity.

`MLXSegmentationSession.shared` owns one GPU stream, the model and process-wide MLX cache settings. Synchronous actor-isolated model operations have no suspension points. The chunk consumer may suspend; a busy guard rejects loading, unloading or a second prediction while its GPU output is alive. Task cancellation and the optional `cancellationCheck` callback are checked between convolution blocks and channel chunks, after materializing GPU work. The callback connects memory-pressure or background notifications to the core's cancellation token. Cancellation does not interrupt an already submitted Metal command.

Weights load once. Safetensors IO runs on the CPU, then convolutions evaluate on the explicit GPU stream using Apple unified memory. Layer results are materialized after each conv/norm/activation block so lazy graphs do not accumulate between blocks or patches. Consumed skip connections are removed. FP32 is the reference policy; `.mixedFloat16` is an experimental policy with FP16 convolution and FP32 instance-normalization statistics. Channel extraction casts only each output chunk to Float32; it does not allocate a full CPU 118-channel volume. Full `predict` and `referenceStages` are diagnostics APIs.

The decoder's kernel-2, stride-2 transposed convolutions use one matrix multiplication for the eight spatial phases followed by an axis interleave. This is algebraically exact because these output phases do not overlap. It also avoids a problem observed in the pinned MLX `convTransposed3d` implementation: the nominal patch produced nondeterministic logits with absolute errors above 30, despite the small operator smoke passing. The replacement passed all 189,464,576 nominal-patch FP32 logit comparisons against PyTorch on the Mac. Retest the nominal patch before replacing this implementation with an upstream convolution call.

The cache limit defaults to 64 MiB. After each patch, the backend releases its GPU output and clears the allocator cache if it exceeded that limit. `MLXMemoryMetrics` reports allocator active, cache and peak bytes, not process footprint or the operating system's available memory. The iOS host must sample those separately and enforce its own admission policy. Allocator cache limits can transiently be exceeded; they are not process RAM limits. No claim of anatomical accuracy or iPad memory viability follows from the operator smoke.

## Local GPU validation

Metal resources must be built with Xcode, not `swift run`:

```sh
cd MLX
xcodebuild -scheme ts-mlx-validate -configuration Release \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath /tmp/ts-mlx-mac-build -jobs 3 build

/tmp/ts-mlx-mac-build/Build/Products/Release/ts-mlx-validate \
  --model ../.mlx-models/total-fast-fp32 \
  --input ../.mlx-models/golden-public-ct32/patch32-input.f32 \
  --reference ../.mlx-models/golden-public-ct32/patch32-logits.f32 \
  --shape 32,32,32 --repetitions 20 --report /tmp/ts-mlx-report.json
```

With no model argument, the executable validates eight operator cases against independent scalar calculations. `--precision fp16` selects the experimental precision; it does not relax the FP32 comparison gate. `--capture-stages /tmp/ts-stages` exports intermediate tensors only for a bounded 32-cubed diagnostic. `--verify-chunks` checks channel ordering and exact equivalence to the full prediction, rejects a reentrant model unload, and verifies recovery after a consumer cancels. Logits comparison initially uses `atol=1e-4`, `rtol=1e-3`, reports every mismatch and returns nonzero when the gate fails. Passing labels alone does not silently override the logits gate.

Upstream references: [MLX Swift revision](https://github.com/ml-explore/mlx-swift/tree/ab924c82ead3b970caaa1c0ac11171de23f0305a), [Dataset297 MLX port](https://github.com/shirtlessman/totalsegmentator-mlx/blob/aa64d4c0b78ad4cd93bdf83bd9fb04ba23cba1af/mlx_port/mlx_unet.py). Architecture and converted layouts were inspected against the original nnU-Net checkpoint. This implementation keeps tensors in MLX throughout the forward pass.
