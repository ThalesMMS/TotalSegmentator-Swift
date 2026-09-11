import Foundation
import MLX

// Owned exclusively by MLXSegmentationSession. MLXArray never crosses its actor boundary.
final class PlainConvUNet {
    let manifest: MLXModelManifest
    private let weights: [String: MLXArray]
    private let stream: StreamOrDevice
    private let convolutionType: DType
    private let normalizeAndActivate: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray

    init(manifest: MLXModelManifest, weightsURL: URL, precision: MLXPrecision, stream: StreamOrDevice) throws {
        self.manifest = manifest
        self.stream = stream
        convolutionType = precision == .float32 ? .float32 : .float16
        let outputType: DType = precision == .float32 ? .float32 : .float16
        normalizeAndActivate = { (input: MLXArray, scale: MLXArray, bias: MLXArray) in
            let normalized = instanceNormalize(input, scale: scale, bias: bias,
                                               epsilon: manifest.instanceNormEpsilon, stream: stream)
            return maximum(normalized, multiply(normalized, manifest.negativeSlope, stream: stream), stream: stream)
                .asType(outputType, stream: stream)
        }
        // Safetensors decoding is a CPU IO primitive. Apple unified memory is used by GPU convolutions.
        let loaded = try loadArrays(url: weightsURL, stream: .cpu)
        let expected = Self.expectedShapes(manifest)
        guard Set(loaded.keys) == Set(expected.keys) else {
            let missing = Set(expected.keys).subtracting(loaded.keys).sorted()
            let extra = Set(loaded.keys).subtracting(expected.keys).sorted()
            throw MLXSegmentationError.invalidBundle("Tensor names differ. Missing: \(missing); extra: \(extra)")
        }
        var converted: [String: MLXArray] = [:]
        for (name, shape) in expected {
            try Task.checkCancellation()
            guard let value = loaded[name], value.shape == shape,
                  value.dtype == .float32 || value.dtype == .float16 else {
                throw MLXSegmentationError.invalidBundle("Unexpected tensor shape or dtype: \(name), expected \(shape)")
            }
            guard precision != .float32 || value.dtype == .float32 else {
                throw MLXSegmentationError.invalidBundle("The FP32 reference policy requires unquantized Float32 weights: \(name)")
            }
            let type: DType = name.contains(".norm.") ? .float32 : convolutionType
            let cast = value.asType(type, stream: stream)
            eval(cast)
            converted[name] = cast
        }
        weights = converted
    }

    static func expectedShapes(_ m: MLXModelManifest) -> [String: [Int]] {
        var result: [String: [Int]] = [:]
        func block(_ name: String, input: Int, output: Int, kernel: [Int]) {
            result[name + ".conv.weight"] = [output] + kernel + [input]
            result[name + ".conv.bias"] = [output]
            result[name + ".norm.weight"] = [output]
            result[name + ".norm.bias"] = [output]
        }
        for stage in m.featuresPerStage.indices {
            let output = m.featuresPerStage[stage]
            for index in 0..<m.convolutionsPerStage[stage] {
                let input = index > 0 ? output : (stage == 0 ? m.inputChannels : m.featuresPerStage[stage - 1])
                block("encoder.stages.\(stage).0.convs.\(index)", input: input, output: output, kernel: m.kernels[stage])
            }
        }
        let count = m.featuresPerStage.count - 1
        for stage in 0..<count {
            let encoderStage = count - stage - 1
            let output = m.featuresPerStage[encoderStage]
            let input = m.featuresPerStage[encoderStage + 1]
            result["decoder.transpconvs.\(stage).weight"] = [output] + m.strides[encoderStage + 1] + [input]
            result["decoder.transpconvs.\(stage).bias"] = [output]
            for index in 0..<m.convolutionsPerDecoderStage[stage] {
                block("decoder.stages.\(stage).convs.\(index)", input: index == 0 ? output * 2 : output,
                      output: output, kernel: m.kernels[encoderStage])
            }
        }
        result["decoder.seg_layers.\(count - 1).weight"] = [m.outputChannels, 1, 1, 1, m.featuresPerStage[0]]
        result["decoder.seg_layers.\(count - 1).bias"] = [m.outputChannels]
        return result
    }

    private func weight(_ name: String) -> MLXArray { weights[name]! }

    private func block(_ input: MLXArray, prefix: String, kernel: [Int], stride: [Int],
                       cancellationCheck: @Sendable () throws -> Void) throws -> MLXArray {
        try Task.checkCancellation()
        try cancellationCheck()
        return try withError {
            let convolution = conv3d(input, weight(prefix + ".conv.weight"), stride: IntOrTriple(stride),
                                     padding: IntOrTriple(kernel.map { ($0 - 1) / 2 }), stream: stream)
            let biased = add(convolution, weight(prefix + ".conv.bias"), stream: stream)
            let activated = normalizeAndActivate(biased, weight(prefix + ".norm.weight"), weight(prefix + ".norm.bias"))
            // Materialization drops each block's lazy graph before the next block is constructed.
            eval(activated)
            try Task.checkCancellation()
            try cancellationCheck()
            return activated
        }
    }

    func forward(_ input: MLXArray, cancellationCheck: @Sendable () throws -> Void = {},
                 capture: ((String, MLXArray) -> Void)? = nil) throws -> MLXArray {
        var value = input.asType(convolutionType, stream: stream)
        var skips: [MLXArray] = []
        for stage in manifest.featuresPerStage.indices {
            for index in 0..<manifest.convolutionsPerStage[stage] {
                value = try block(value, prefix: "encoder.stages.\(stage).0.convs.\(index)",
                                  kernel: manifest.kernels[stage], stride: index == 0 ? manifest.strides[stage] : [1, 1, 1],
                                  cancellationCheck: cancellationCheck)
            }
            skips.append(value)
            if stage == 0 { capture?("encoder0", value) }
        }
        value = skips.removeLast()
        capture?("bottleneck", value)
        let count = manifest.featuresPerStage.count - 1
        for stage in 0..<count {
            try Task.checkCancellation()
            try cancellationCheck()
            let upsampled = add(strideTwoTranspose(value, weight: weight("decoder.transpconvs.\(stage).weight"), stream: stream),
                                weight("decoder.transpconvs.\(stage).bias"), stream: stream)
            let skip = skips.removeLast()
            guard Array(upsampled.shape.prefix(4)) == Array(skip.shape.prefix(4)) else {
                throw MLXSegmentationError.invalidInput("Decoder skip spatial dimensions do not match.")
            }
            value = concatenated([upsampled, skip], axis: 4, stream: stream)
            for index in 0..<manifest.convolutionsPerDecoderStage[stage] {
                value = try block(value, prefix: "decoder.stages.\(stage).convs.\(index)",
                                  kernel: manifest.kernels[count - stage - 1], stride: [1, 1, 1], cancellationCheck: cancellationCheck)
            }
            if stage == 0 { capture?("decoder0", value) }
        }
        let prefix = "decoder.seg_layers.\(count - 1)"
        let output = add(conv3d(value, weight(prefix + ".weight"), stream: stream), weight(prefix + ".bias"), stream: stream)
        eval(output)
        try Task.checkCancellation()
        try cancellationCheck()
        capture?("logits", output)
        return output
    }
}

// Kernel=2 and stride=2 have no overlapping output contributions. One GEMM
// computes the eight spatial phases, followed by interleaving their axes.
func strideTwoTranspose(_ input: MLXArray, weight: MLXArray, stream: StreamOrDevice) -> MLXArray {
    let n = input.dim(0), d = input.dim(1), h = input.dim(2), w = input.dim(3)
    let inputChannels = input.dim(4), outputChannels = weight.dim(0)
    let matrix = weight.transposed(4, 1, 2, 3, 0, stream: stream)
        .reshaped([inputChannels, 8 * outputChannels], stream: stream)
    let phases = matmul(input.reshaped([-1, inputChannels], stream: stream), matrix, stream: stream)
        .reshaped([n, d, h, w, 2, 2, 2, outputChannels], stream: stream)
    return phases.transposed(0, 1, 4, 2, 5, 3, 6, 7, stream: stream)
        .reshaped([n, d * 2, h * 2, w * 2, outputChannels], stream: stream)
}

func instanceNormalize(_ input: MLXArray, scale: MLXArray, bias: MLXArray,
                       epsilon: Float, stream: StreamOrDevice) -> MLXArray {
    let full = input.asType(.float32, stream: stream)
    let average = mean(full, axes: [1, 2, 3], keepDims: true, stream: stream)
    let centered = subtract(full, average, stream: stream)
    let variance = mean(square(centered, stream: stream), axes: [1, 2, 3], keepDims: true, stream: stream)
    let alpha = multiply(rsqrt(add(variance, epsilon, stream: stream), stream: stream), scale, stream: stream)
    let beta = subtract(bias, multiply(average, alpha, stream: stream), stream: stream)
    return add(multiply(full, alpha, stream: stream), beta, stream: stream)
}
