//
//  OperatorSmoke.swift
//  TotalSegmentatorMLX
//
//  Exercises MLX GPU operators against synthetic reference values and reports precision and memory
//  metrics.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import MLX
import Metal

public struct MLXOperatorResult: Codable, Sendable {
    public let name: String
    public let shape: [Int]
    public let maximumAbsoluteError: Float
    public let passed: Bool
}

public struct MLXOperatorSmokeReport: Codable, Sendable {
    public let gpu: String
    public let mlxRevision: String
    public let precision: MLXPrecision
    public let elapsedSeconds: Double
    public let results: [MLXOperatorResult]
    public let memory: MLXMemoryMetrics
    public var passed: Bool { results.allSatisfy(\.passed) }
}

extension MLXSegmentationSession {
    public func operatorSmoke(precision: MLXPrecision = .float32) throws -> MLXOperatorSmokeReport {
        try requireIdle()
        try Task.checkCancellation()
        let execution = try stream()
        let stream = StreamOrDevice.stream(execution)
        let started = Date()
        let type: DType = precision == .float32 ? .float32 : .float16
        let tolerance: Float = precision == .float32 ? 0.0001 : 0.02
        var results: [MLXOperatorResult] = []
        try withError {
            func verify(_ name: String, _ value: MLXArray, _ expected: [Float]) {
                let actual = value.asType(.float32, stream: stream).asArray(Float.self)
                let maximum = zip(actual, expected).map { abs($0 - $1) }.max() ?? .infinity
                results.append(MLXOperatorResult(name: name, shape: value.shape, maximumAbsoluteError: maximum,
                    passed: actual.count == expected.count && actual.allSatisfy(\.isFinite) && maximum <= tolerance))
            }
            let values = (1...27).map(Float.init)
            let input = MLXArray(values, [1, 3, 3, 3, 1]).asType(type, stream: stream)
            let kernel = MLXArray(Array(repeating: Float(1), count: 27), [1, 3, 3, 3, 1]).asType(type, stream: stream)
            let convolution = conv3d(input, kernel, padding: 1, stream: stream)
            var expected: [Float] = []
            for z in 0..<3 { for y in 0..<3 { for x in 0..<3 {
                var total: Float = 0
                for dz in -1...1 { for dy in -1...1 { for dx in -1...1 {
                    let zz = z + dz, yy = y + dy, xx = x + dx
                    if (0..<3).contains(zz) && (0..<3).contains(yy) && (0..<3).contains(xx) {
                        total += values[(zz * 3 + yy) * 3 + xx]
                    }
                } } }
                expected.append(total)
            } } }
            verify("conv3d_padding1", convolution, expected)
            let down = conv3d(input, kernel, stride: 2, padding: 1, stream: stream)
            verify("conv3d_stride2", down, [60, 68, 84, 92, 132, 140, 156, 164])
            let tpInput = MLXArray((1...8).map(Float.init), [1, 2, 2, 2, 1]).asType(type, stream: stream)
            let tpKernel = MLXArray(Array(repeating: Float(1), count: 8), [1, 2, 2, 2, 1]).asType(type, stream: stream)
            let up = convTransposed3d(tpInput, tpKernel, stride: 2, stream: stream)
            var repeated: [Float] = []
            for z in 0..<4 { for y in 0..<4 { for x in 0..<4 {
                repeated.append(Float(((z / 2) * 2 + y / 2) * 2 + x / 2 + 1))
            } } }
            verify("convTransposed3d_stride2", up, repeated)
            let multiInputValues = (1...16).map { Float($0) / 16 }
            let multiWeights = (1...32).map { Float($0) / 32 }
            let multiInput = MLXArray(multiInputValues, [1, 2, 2, 2, 2]).asType(type, stream: stream)
            let multiKernel = MLXArray(multiWeights, [2, 2, 2, 2, 2]).asType(type, stream: stream)
            let multiOutput = strideTranspose(multiInput, weight: multiKernel, stride: [2, 2, 2], stream: stream)
            var phaseExpected: [Float] = []
            for z in 0..<4 { for y in 0..<4 { for x in 0..<4 { for output in 0..<2 {
                let inputBase = (((z / 2) * 2 + y / 2) * 2 + x / 2) * 2
                let weightBase = (((output * 2 + z % 2) * 2 + y % 2) * 2 + x % 2) * 2
                phaseExpected.append(multiInputValues[inputBase] * multiWeights[weightBase]
                    + multiInputValues[inputBase + 1] * multiWeights[weightBase + 1])
            } } } }
            verify("strideTwoTransposeGEMM_multichannel", multiOutput, phaseExpected)
            let average = values.reduce(0, +) / Float(values.count)
            let variance = values.map { ($0 - average) * ($0 - average) }.reduce(0, +) / Float(values.count)
            let normalizedExpected = values.map { ($0 - average) / sqrt(variance + 1e-5) * 2 + 0.5 }
            func fused(slope: Float) -> MLXArray {
                InstanceNormKernels.normalizedActivation(
                    input, bias: MLXArray([Float(0)]).asType(type, stream: stream), scale: MLXArray([Float(2)]),
                    shift: MLXArray([Float(0.5)]), epsilon: 1e-5, negativeSlope: slope, outputType: .float32,
                    stream: stream)
            }
            // A slope of one leaves the normalization itself.
            let norm = fused(slope: 1)
            verify("instanceNorm3d_fp32_reduction", norm, normalizedExpected)
            let activated = fused(slope: 0.01)
            let activatedExpected = normalizedExpected.map { max($0, $0 * 0.01) }
            verify("leakyReLU", activated, activatedExpected)
            let concat = concatenated([norm, activated], axis: 4, stream: stream)
            verify("channel_concatenation", concat, zip(normalizedExpected, activatedExpected).flatMap { [$0, $1] })
            verify("spatial_mean", mean(norm, axes: [1, 2, 3], stream: stream), [0.5])
        }
        execution.synchronize()
        try Task.checkCancellation()
        return MLXOperatorSmokeReport(gpu: MTLCreateSystemDefaultDevice()?.name ?? "unknown", mlxRevision: MLXBackendInfo.revision,
            precision: precision, elapsedSeconds: Date().timeIntervalSince(started), results: results, memory: .current())
    }
}
