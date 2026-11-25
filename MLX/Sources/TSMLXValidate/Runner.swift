//
//  Runner.swift
//  TSMLXValidate
//
//  Runs MLX operator and model validation against reference tensors and writes comparison reports.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import os
import TotalSegmentatorMLX

struct Comparison: Codable {
    let maximumAbsoluteError: Float
    let meanAbsoluteError: Double
    let mismatchedLogits: Int
    let totalLogits: Int
    let mismatchedLabels: Int
    let totalVoxels: Int
    let passed: Bool
}

struct ForwardReport: Codable {
    let iteration: Int
    let elapsedSeconds: Double
    let shape: [Int]
    let memoryAfterForward: MLXMemoryMetrics
    let memoryAfterRelease: MLXMemoryMetrics
    let comparison: Comparison?
}

struct ValidationReport: Codable {
    let platform: String
    let smoke: MLXOperatorSmokeReport
    let load: MLXLoadReport?
    let forwards: [ForwardReport]
    let chunks: ChunkReport?
}

struct ChunkReport: Codable {
    let maximumAbsoluteDifferenceFromFull: Float
    let receivedChannels: Int
    let expectedChannels: Int
    let receivedChunks: Int
    let reentrantUnloadRejected: Bool
    let cancellationPreservedModel: Bool
    let externalCancellationObservedBetweenBlocks: Bool
    let memoryAfterChunks: MLXMemoryMetrics
}

actor ChunkVerifier {
    let reference: [Float]
    let outputChannels: Int
    private var maximum: Float = 0
    private var channels = 0
    private var chunks = 0
    init(reference: [Float], outputChannels: Int) {
        self.reference = reference
        self.outputChannels = outputChannels
    }
    func consume(_ range: Range<Int>, _ values: [Float]) throws {
        let voxels = reference.count / outputChannels
        guard range.lowerBound == channels, values.count == voxels * range.count else {
            throw MLXSegmentationError.invalidInput("Chunk order or dimensions do not match full prediction.")
        }
        for voxel in 0..<voxels {
            for (offset, channel) in range.enumerated() {
                maximum = max(maximum, abs(values[voxel * range.count + offset]
                    - reference[voxel * outputChannels + channel]))
            }
        }
        channels = range.upperBound
        chunks += 1
    }
    func result() -> (Float, Int, Int) { (maximum, channels, chunks) }
}

@main enum Runner {
    static func main() async {
        do {
            let arguments = Array(CommandLine.arguments.dropFirst())
            func option(_ name: String) -> String? {
                guard let index = arguments.firstIndex(of: name), index + 1 < arguments.count else { return nil }
                return arguments[index + 1]
            }
            let precision: MLXPrecision = option("--precision") == "fp16" ? .mixedFloat16 : .float32
            let repetitions = Int(option("--repetitions") ?? "1") ?? 1
            let channelsPerGroup = Int(option("--channels-per-group") ?? "4") ?? 0
            guard (1...16).contains(channelsPerGroup) else {
                throw MLXSegmentationError.invalidInput("Expected 1...16 channels per group.")
            }
            guard repetitions > 0 else { throw MLXSegmentationError.invalidInput("Repetitions must be positive.") }
            let session = MLXSegmentationSession.shared
            let smoke = try await session.operatorSmoke(precision: precision)
            var reports: [ForwardReport] = []
            var load: MLXLoadReport?
            var chunkReport: ChunkReport?
            if let path = option("--model") {
                let directory = URL(fileURLWithPath: path, isDirectory: true)
                let outputChannels = try MLXModelManifest.read(from: directory).outputChannels
                load = try await session.load(bundleURL: directory, configuration: .init(precision: precision))
                let shapeDHW = (option("--shape") ?? "32,32,32").split(separator: ",").compactMap { Int($0) }
                guard shapeDHW.count == 3 else { throw MLXSegmentationError.invalidInput("Shape must be D,H,W.") }
                let shape = [1] + shapeDHW + [1]
                let input: [Float]
                if let path = option("--input") { input = try readFloats(URL(fileURLWithPath: path)) }
                else { input = (0..<shapeDHW.reduce(1, *)).map { sin(Float($0) * 0.013) } }
                let reference = try option("--reference").map { try readFloats(URL(fileURLWithPath: $0)) }
                if let capture = option("--capture-stages") {
                    let url = URL(fileURLWithPath: capture, isDirectory: true)
                    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
                    let stages = try await session.referenceStages(input: input, shape: shape)
                    for (name, values) in stages {
                        try values.withUnsafeBytes { try Data($0).write(to: url.appendingPathComponent(name + ".f32"), options: .atomic) }
                    }
                }
                for iteration in 0..<repetitions {
                    let prediction = try await session.predict(input: input, shape: shape)
                    let comparison = try reference.map { try compare(prediction.logits, $0, channels: outputChannels) }
                    if let output = option("--output-logits"), iteration == 0 {
                        try prediction.logits.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: output), options: .atomic) }
                    }
                    reports.append(ForwardReport(iteration: iteration, elapsedSeconds: prediction.elapsedSeconds,
                        shape: prediction.shape, memoryAfterForward: prediction.memory,
                        memoryAfterRelease: await session.memoryMetrics(), comparison: comparison))
                }
                if arguments.contains("--verify-chunks") {
                    let prediction = try await session.predict(input: input, shape: shape)
                    let verifier = ChunkVerifier(reference: prediction.logits, outputChannels: outputChannels)
                    // Attempting an unload while the consumer suspends must be rejected.
                    try await session.predictChunks(input: input, shapeDHW: shapeDHW,
                                                    channelsPerChunk: channelsPerGroup) { range, values in
                        if range.lowerBound == 0 {
                            do {
                                try await session.unload()
                                throw MLXSegmentationError.invalidInput("Reentrant unload was incorrectly accepted.")
                            } catch MLXSegmentationError.unavailable { }
                        }
                        try await verifier.consume(range, values)
                    }
                    let result = await verifier.result()
                    do {
                        try await session.predictChunks(input: input, shapeDHW: shapeDHW) { _, _ in throw CancellationError() }
                        throw MLXSegmentationError.invalidInput("Consumer cancellation was not propagated.")
                    } catch is CancellationError { }
                    let cancellationChecks = OSAllocatedUnfairLock(initialState: 0)
                    do {
                        try await session.predictChunks(input: input, shapeDHW: shapeDHW, cancellationCheck: {
                            let shouldCancel = cancellationChecks.withLock { count in
                                count += 1
                                return count >= 4
                            }
                            if shouldCancel { throw CancellationError() }
                        }) { _, _ in
                            throw MLXSegmentationError.invalidInput("A chunk was delivered after external cancellation.")
                        }
                        throw MLXSegmentationError.invalidInput("External cancellation was not propagated.")
                    } catch is CancellationError { }
                    let afterCancellation = try await session.predict(input: input, shape: shape)
                    let cancellationComparison = try compare(afterCancellation.logits, prediction.logits,
                                                             channels: outputChannels)
                    chunkReport = ChunkReport(maximumAbsoluteDifferenceFromFull: result.0, receivedChannels: result.1,
                        expectedChannels: outputChannels,
                        receivedChunks: result.2, reentrantUnloadRejected: true,
                        cancellationPreservedModel: cancellationComparison.maximumAbsoluteError == 0,
                        externalCancellationObservedBetweenBlocks: cancellationChecks.withLock { $0 } == 4,
                        memoryAfterChunks: await session.memoryMetrics())
                }
                try await session.unload()
            }
            let report = ValidationReport(platform: ProcessInfo.processInfo.operatingSystemVersionString,
                                           smoke: smoke, load: load, forwards: reports, chunks: chunkReport)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(report)
            if let path = option("--report") { try data.write(to: URL(fileURLWithPath: path), options: .atomic) }
            print(String(decoding: data, as: UTF8.self))
            if !smoke.passed || reports.contains(where: { $0.comparison?.passed == false })
                || chunkReport.map({ $0.maximumAbsoluteDifferenceFromFull != 0 || !$0.cancellationPreservedModel || $0.receivedChannels != $0.expectedChannels }) == true { exit(2) }
        } catch {
            FileHandle.standardError.write(Data("MLX validation failed: \(error.localizedDescription)\n".utf8))
            exit(1)
        }
    }

    static func readFloats(_ url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        guard data.count % 4 == 0 else { throw MLXSegmentationError.invalidInput("Float32 file byte count is invalid.") }
        return data.withUnsafeBytes { bytes in
            (0..<(data.count / 4)).map { Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
        }
    }

    static func compare(_ actual: [Float], _ reference: [Float], channels: Int) throws -> Comparison {
        guard actual.count == reference.count, actual.count % channels == 0 else {
            throw MLXSegmentationError.invalidInput("Golden and predicted logits have different shapes.")
        }
        var maximum: Float = 0, sum: Double = 0
        var mismatch = 0, mismatchedLabels = 0
        for (a, b) in zip(actual, reference) {
            let error = abs(a - b)
            maximum = max(maximum, error)
            sum += Double(error)
            if !a.isFinite || !b.isFinite || error > 0.0001 + 0.001 * abs(b) { mismatch += 1 }
        }
        for base in stride(from: 0, to: actual.count, by: channels) {
            var aWinner = 0, bWinner = 0
            for channel in 1..<channels {
                if actual[base + channel] > actual[base + aWinner] { aWinner = channel }
                if reference[base + channel] > reference[base + bWinner] { bWinner = channel }
            }
            if aWinner != bWinner { mismatchedLabels += 1 }
        }
        return Comparison(maximumAbsoluteError: maximum, meanAbsoluteError: sum / Double(actual.count),
            mismatchedLogits: mismatch, totalLogits: actual.count, mismatchedLabels: mismatchedLabels,
            totalVoxels: actual.count / channels, passed: mismatch == 0)
    }
}
