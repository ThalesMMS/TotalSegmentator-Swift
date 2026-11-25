//
//  CompactSlidingWindow.swift
//  TotalSegmentatorCore
//
//  Zero padding to at least one patch, centered as upstream, and the patch origins in DHW order.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

public typealias CompactScoreConsumer = @Sendable (Range<Int>, [Float]) async throws -> Void
public typealias CompactPatchPrediction = @Sendable ([Float], [Int], CompactScoreConsumer) async throws -> Void

/// Zero padding to at least one patch, centered as upstream, and the patch origins in DHW order.
public struct CompactWindowGeometry: Sendable {
    public let patch: VolumeDimensions
    public let padded: VolumeDimensions
    public let beforeXYZ: [Int]
    public let startsDHW: [[Int]]
    public var patchCount: Int { startsDHW.reduce(1) { $0 * $1.count } }

    public init(input: VolumeDimensions, patchDHW: [Int], stepFraction: Double) throws {
        let window = try SlidingWindow(patchSize: patchDHW, stepFraction: stepFraction, mirrorAxes: [], gaussian: true)
        patch = try VolumeDimensions(Array(patchDHW.reversed()))
        padded = try VolumeDimensions(zip(input.xyz, patch.xyz).map(max))
        beforeXYZ = zip(padded.xyz, input.xyz).map { ($0 - $1) / 2 }
        startsDHW = try window.steps(for: padded.dhw)
    }
}

public enum CompactSlidingWindow {
    public static func predict(_ input: FloatVolume, patchDHW: [Int], stepFraction: Double,
                               channelLabels: [Int], scratchDirectory: URL,
                               accumulation: ScoreAccumulationPrecision = .float32,
                               cancellation: CancellationToken? = nil,
                               predict: CompactPatchPrediction,
                               progress: @Sendable (Int, Int) -> Void = { _, _ in }) async throws -> [UInt16] {
        let geometry = try CompactWindowGeometry(input: input.dimensions, patchDHW: patchDHW, stepFraction: stepFraction)
        let patch = geometry.patch, shape = geometry.padded, before = geometry.beforeXYZ
        let starts = geometry.startsDHW
        let total = geometry.patchCount
        let accumulator = try DiskScoreAccumulator(directory: scratchDirectory, dimensions: shape,
                                                   patchDimensions: patch, channelCount: channelLabels.count,
                                                   importance: gaussian(patch), precision: accumulation, cancellation: cancellation)
        var done = 0
        for z in starts[0] { for y in starts[1] { for x in starts[2] {
            try Task.checkCancellation()
            try cancellation?.check()
            var values = [Float](repeating: 0, count: patch.count)
            for pz in 0..<patch.depth { for py in 0..<patch.height { for px in 0..<patch.width {
                let ix = x + px - before[0], iy = y + py - before[1], iz = z + pz - before[2]
                if ix >= 0, ix < input.dimensions.width, iy >= 0, iy < input.dimensions.height,
                   iz >= 0, iz < input.dimensions.depth {
                    values[patch.index(x: px, y: py, z: pz)] = input.samples[input.dimensions.index(x: ix, y: iy, z: iz)]
                }
            } } }
            try await accumulator.beginPatch(originXYZ: [x, y, z])
            try await predict(values, patchDHW) { channels, chunk in
                try Task.checkCancellation()
                try await accumulator.add(channels: channels, values: chunk)
            }
            try await accumulator.endPatch()
            done += 1; progress(done, total)
        } } }
        return try await accumulator.labels(cropOriginXYZ: before, cropDimensions: input.dimensions, channelLabels: channelLabels)
    }

    /// Upstream Gaussian: sigma=patch/8, maximum=10, then Float16 quantization.
    /// Values rounded to zero are replaced by the smallest positive value in the map.
    public static func gaussian(_ dimensions: VolumeDimensions) -> [Float] {
        let axes = dimensions.xyz.map { count in (0..<count).map { i in
            exp(-pow(Double(i - count / 2) / (Double(count) / 8), 2) / 2)
        } }
        var values = [Float](repeating: 0, count: dimensions.count)
        var minimum = Float.infinity
        for z in 0..<dimensions.depth { for y in 0..<dimensions.height { for x in 0..<dimensions.width {
            let value = HalfPrecision.value(HalfPrecision.bits(10 * axes[0][x] * axes[1][y] * axes[2][z]))
            values[dimensions.index(x: x, y: y, z: z)] = value
            if value > 0 { minimum = min(minimum, value) }
        } } }
        for index in values.indices where values[index] == 0 { values[index] = minimum }
        return values
    }
}
