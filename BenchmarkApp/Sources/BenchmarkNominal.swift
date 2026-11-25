//
//  BenchmarkNominal.swift
//  BenchmarkApp
//
//  Compares benchmark logits and labels with reference outputs and records numerical error metrics.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import TotalSegmentatorMLX

struct NominalComparison: Codable, Sendable {
    let maximumAbsoluteError: Float
    let meanAbsoluteError: Double
    let toleranceFailureCount: Int
    let labelAgreement: Double
    let logitCount: Int
    var passed: Bool { toleranceFailureCount == 0 }
}

actor NominalComparator {
    private let directory: URL
    private let voxelCount = 112 * 112 * 128
    private var actualBest: [Float]
    private var referenceBest: [Float]
    private var actualLabels: [UInt8]
    private var referenceLabels: [UInt8]
    private var errorSum = 0.0
    private var maximum: Float = 0
    private var failures = 0
    private var logits = 0
    private var nextChannel = 0

    init(directory: URL) {
        self.directory = directory
        actualBest = Array(repeating: -.infinity, count: voxelCount)
        referenceBest = Array(repeating: -.infinity, count: voxelCount)
        actualLabels = Array(repeating: 0, count: voxelCount)
        referenceLabels = Array(repeating: 0, count: voxelCount)
    }

    func consume(_ channels: Range<Int>, values: [Float]) throws {
        guard channels.lowerBound == nextChannel, values.count == voxelCount * channels.count else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let data = try Data(contentsOf: directory.appendingPathComponent("channels-\(channels.lowerBound).f32"))
        guard data.count == values.count * 4 else { throw CocoaError(.fileReadCorruptFile) }
        try data.withUnsafeBytes { bytes in
            for voxel in 0..<voxelCount {
                if voxel % 8192 == 0 { try Task.checkCancellation() }
                for offset in 0..<channels.count {
                    let index = voxel * channels.count + offset
                    let expected = bytes.loadUnaligned(fromByteOffset: index * 4, as: Float.self)
                    let actual = values[index]
                    let error = abs(actual - expected)
                    maximum = max(maximum, error)
                    errorSum += Double(error)
                    if !actual.isFinite || !expected.isFinite || error > 0.0001 + 0.001 * abs(expected) { failures += 1 }
                    if actual > actualBest[voxel] {
                        actualBest[voxel] = actual
                        actualLabels[voxel] = UInt8(channels.lowerBound + offset)
                    }
                    if expected > referenceBest[voxel] {
                        referenceBest[voxel] = expected
                        referenceLabels[voxel] = UInt8(channels.lowerBound + offset)
                    }
                }
            }
        }
        logits += values.count
        nextChannel = channels.upperBound
    }

    func result() throws -> NominalComparison {
        guard nextChannel == 118 else { throw CocoaError(.fileReadCorruptFile) }
        let matching = zip(actualLabels, referenceLabels).reduce(0) { $0 + ($1.0 == $1.1 ? 1 : 0) }
        return NominalComparison(maximumAbsoluteError: maximum, meanAbsoluteError: errorSum / Double(logits),
            toleranceFailureCount: failures, labelAgreement: Double(matching) / Double(voxelCount), logitCount: logits)
    }
}
