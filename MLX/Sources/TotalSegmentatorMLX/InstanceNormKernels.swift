//
//  InstanceNormKernels.swift
//  TotalSegmentatorMLX
//
//  InstanceNorm and LeakyReLU of `convolution + bias` in three Metal passes: per-channel Float32
//  sums, sums of squared deviations, then normalization and activation written directly in the
//  output type. The unfused graph held a Float32 copy, the centered values and their squares of the
//  whole tensor at once, several times the size of the Float16 activation it produces.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import MLX

/// InstanceNorm and LeakyReLU of `convolution + bias` in three Metal passes:
/// per-channel Float32 sums, sums of squared deviations, then normalization and
/// activation written directly in the output type. The unfused graph held a
/// Float32 copy, the centered values and their squares of the whole tensor at
/// once, several times the size of the Float16 activation it produces.
enum InstanceNormKernels {
    /// Rows summed sequentially by one thread before the partial sums are reduced.
    private static let rowsPerChunk = 512

    private static let sums = MLXFast.metalKernel(
        name: "ts_instance_norm_sums", inputNames: ["x", "bias"], outputNames: ["partial"],
        source: """
            uint c = thread_position_in_grid.x;
            uint chunk = thread_position_in_grid.y;
            if (c >= uint(C)) { return; }
            size_t start = size_t(chunk) * L;
            size_t end = min(start + size_t(L), size_t(N));
            float b = static_cast<float>(bias[c]);
            float total = 0.0f;
            for (size_t row = start; row < end; ++row) {
                total += static_cast<float>(static_cast<T>(static_cast<float>(x[row * C + c]) + b));
            }
            partial[size_t(chunk) * C + c] = total;
            """)

    private static let squaredDeviations = MLXFast.metalKernel(
        name: "ts_instance_norm_squared_deviations", inputNames: ["x", "bias", "mean"], outputNames: ["partial"],
        source: """
            uint c = thread_position_in_grid.x;
            uint chunk = thread_position_in_grid.y;
            if (c >= uint(C)) { return; }
            size_t start = size_t(chunk) * L;
            size_t end = min(start + size_t(L), size_t(N));
            float b = static_cast<float>(bias[c]);
            float center = mean[c];
            float total = 0.0f;
            for (size_t row = start; row < end; ++row) {
                float deviation = static_cast<float>(static_cast<T>(static_cast<float>(x[row * C + c]) + b)) - center;
                float square = deviation * deviation;
                total += square;
            }
            partial[size_t(chunk) * C + c] = total;
            """)

    private static let apply = MLXFast.metalKernel(
        name: "ts_instance_norm_apply", inputNames: ["x", "bias", "alpha", "beta", "slope"], outputNames: ["out"],
        source: """
            size_t index = thread_position_in_grid.x;
            if (index >= size_t(N) * C) { return; }
            uint c = index % C;
            float value = static_cast<float>(static_cast<T>(static_cast<float>(x[index]) + static_cast<float>(bias[c])));
            float scaled = value * alpha[c];
            float normalized = scaled + beta[c];
            out[index] = static_cast<O>(max(normalized, normalized * slope[0]));
            """)

    /// `convolution` is `[1, D, H, W, C]`; `bias` has the convolution type, and
    /// `scale`/`shift` are the Float32 affine parameters of the normalization.
    static func normalizedActivation(_ convolution: MLXArray, bias: MLXArray, scale: MLXArray, shift: MLXArray,
                                     epsilon: Float, negativeSlope: Float, outputType: DType,
                                     stream: StreamOrDevice) -> MLXArray {
        let channels = convolution.dim(-1)
        let rows = convolution.size / channels
        let rowsPerChunk = min(Self.rowsPerChunk, rows)
        let chunks = (rows + rowsPerChunk - 1) / rowsPerChunk
        let template: [(String, any KernelTemplateArg)] = [
            ("T", convolution.dtype), ("C", channels), ("N", rows), ("L", rowsPerChunk)
        ]
        let reductionGrid = (channels, chunks, 1), reductionGroup = (min(channels, 32), 8, 1)
        let partialSums = sums([convolution, bias], template: template, grid: reductionGrid,
                               threadGroup: reductionGroup, outputShapes: [[chunks, channels]],
                               outputDTypes: [.float32], stream: stream)[0]
        let mean = divide(partialSums.sum(axis: 0, stream: stream), Float(rows), stream: stream)
        let partialSquares = squaredDeviations([convolution, bias, mean], template: template, grid: reductionGrid,
                                               threadGroup: reductionGroup, outputShapes: [[chunks, channels]],
                                               outputDTypes: [.float32], stream: stream)[0]
        let variance = divide(partialSquares.sum(axis: 0, stream: stream), Float(rows), stream: stream)
        let alpha = multiply(rsqrt(add(variance, epsilon, stream: stream), stream: stream),
                             scale.reshaped([channels], stream: stream), stream: stream)
        let beta = subtract(shift.reshaped([channels], stream: stream), multiply(mean, alpha, stream: stream),
                            stream: stream)
        return apply([convolution, bias, alpha, beta, MLXArray([negativeSlope])],
                     template: template + [("O", outputType)], grid: (rows * channels, 1, 1),
                     threadGroup: (256, 1, 1), outputShapes: [convolution.shape], outputDTypes: [outputType],
                     stream: stream)[0]
    }
}
