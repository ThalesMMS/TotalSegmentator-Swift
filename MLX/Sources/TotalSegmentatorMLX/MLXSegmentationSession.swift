//
//  MLXSegmentationSession.swift
//  TotalSegmentatorMLX
//
//  Owns MLX model state, execution streams, and segmentation arrays within a serialized inference
//  session.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import Metal
import MLX

public enum MLXPrecision: String, Codable, Sendable { case float32, mixedFloat16 }

public struct MLXSessionConfiguration: Codable, Sendable {
    public var precision: MLXPrecision
    public var cacheLimitBytes: Int
    /// Whether the session bounds and clears MLX's buffer cache while its weights are loaded. A host whose other
    /// MLX models share the allocator passes false, or true only while it holds exclusive GPU ownership for the
    /// run: the session restores the host's cache limit when it unloads.
    public var managesSharedAllocator: Bool
    public init(precision: MLXPrecision = .float32, cacheLimitBytes: Int = 64 * 1_048_576, managesSharedAllocator: Bool = true) {
        self.precision = precision
        self.cacheLimitBytes = cacheLimitBytes
        self.managesSharedAllocator = managesSharedAllocator
    }
}

public struct MLXMemoryMetrics: Codable, Sendable {
    public let activeBytes: Int
    public let cacheBytes: Int
    public let peakBytes: Int
    static func current() -> Self {
        Self(activeBytes: Memory.activeMemory, cacheBytes: Memory.cacheMemory, peakBytes: Memory.peakMemory)
    }
}

public struct MLXPrediction: Sendable {
    public let logits: [Float]
    public let shape: [Int]
    public let elapsedSeconds: Double
    public let memory: MLXMemoryMetrics
}

public struct MLXLoadReport: Codable, Sendable {
    public let gpu: String
    public let revision: String
    public let precision: MLXPrecision
    public let weightsSHA256: String
    /// Folds loaded; a run averages them.
    public let folds: Int
    public let elapsedSeconds: Double
    public let memory: MLXMemoryMetrics
}

/// Owns segmentation arrays/stream. Shared hosts disable allocator mutations.
/// No GPU work runs on MainActor. Public values contain no MLXArray references.
public actor MLXSegmentationSession {
    public static let shared = MLXSegmentationSession()
    /// One network per fold of the bundle; runs average their logits, as the nnU-Net ensemble does.
    private var models: [PlainConvUNet] = []
    private var executionStream: MLX.Stream?
    private var busy = false
    private var configuration = MLXSessionConfiguration()
    /// The host's cache limit, put back at unload when the session managed the allocator.
    private var hostCacheLimit: Int?
    private init() {}

    func stream() throws -> MLX.Stream {
        #if targetEnvironment(simulator)
        throw MLXSegmentationError.unavailable("MLX segmentation requires a physical Apple GPU; the simulator is unsupported.")
        #else
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple7) else {
            throw MLXSegmentationError.unavailable("MLX segmentation requires a supported Apple Silicon GPU.")
        }
        if let executionStream { return executionStream }
        let created = MLX.Stream(.gpu)
        executionStream = created
        return created
        #endif
    }

    func requireIdle() throws {
        guard !busy else { throw MLXSegmentationError.unavailable("The MLX session is already processing a patch.") }
    }

    public func load(bundleURL: URL, configuration: MLXSessionConfiguration = .init()) throws -> MLXLoadReport {
        try requireIdle()
        guard configuration.cacheLimitBytes >= 0 else {
            throw MLXSegmentationError.invalidInput("Cache limit must be nonnegative.")
        }
        try Task.checkCancellation()
        let stream = try stream()
        let started = Date()
        let manifest = try MLXModelManifest.read(from: bundleURL)
        let weightsURLs = try manifest.verifyWeights(in: bundleURL)
        self.configuration = configuration
        models = []
        stream.synchronize()
        if configuration.managesSharedAllocator {
            Memory.clearCache()
            hostCacheLimit = hostCacheLimit ?? Memory.cacheLimit
            Memory.cacheLimit = configuration.cacheLimitBytes
            Memory.peakMemory = 0
        }
        do {
            models = try weightsURLs.map { url in
                try withError {
                    try PlainConvUNet(manifest: manifest, weightsURL: url, precision: configuration.precision,
                                     stream: .stream(stream))
                }
            }
        } catch {
            models = []
            stream.synchronize()
            restoreHostAllocator()
            throw error
        }
        stream.synchronize()
        return MLXLoadReport(gpu: MTLCreateSystemDefaultDevice()?.name ?? "unknown", revision: MLXBackendInfo.revision,
                             precision: configuration.precision, weightsSHA256: manifest.weightsSHA256,
                             folds: models.count, elapsedSeconds: Date().timeIntervalSince(started), memory: .current())
    }

    public func unload() throws {
        try requireIdle()
        executionStream?.synchronize()
        models = []
        restoreHostAllocator()
    }

    private func restoreHostAllocator() {
        guard configuration.managesSharedAllocator else { return }
        Memory.clearCache()
        if let hostCacheLimit { Memory.cacheLimit = hostCacheLimit }
        hostCacheLimit = nil
    }

    public func trimCache() throws -> MLXMemoryMetrics {
        try requireIdle()
        executionStream?.synchronize()
        if configuration.managesSharedAllocator { Memory.clearCache() }
        return .current()
    }

    public func memoryMetrics() -> MLXMemoryMetrics { .current() }

    /// Bounded diagnostic captures for locating numerical drift against reference stages.
    public func referenceStages(input: [Float], shape: [Int]) throws -> [String: [Float]] {
        try requireIdle()
        guard let model = models.first else { throw MLXSegmentationError.notLoaded }
        guard shape == [1, 32, 32, 32, 1], input.count == 32 * 32 * 32,
              input.allSatisfy(\.isFinite) else {
            throw MLXSegmentationError.invalidInput("Stage captures are restricted to finite 32-cubed reference patches.")
        }
        let stream = StreamOrDevice.stream(try stream())
        var result: [String: [Float]] = [:]
        _ = try withError {
            try model.forward(MLXArray(input, shape), capture: { name, array in
                result[name] = array.asType(.float32, stream: stream).asArray(Float.self)
            })
        }
        return result
    }

    private func validate(input: [Float], shape: [Int]) throws -> [PlainConvUNet] {
        guard let manifest = models.first?.manifest else { throw MLXSegmentationError.notLoaded }
        guard shape.count == 5, shape[0] == 1, shape[4] == manifest.inputChannels,
              zip(shape[1...3], manifest.downsampling).allSatisfy({ $0 > 0 && $0 % $1 == 0 }),
              zip(shape[1...3], manifest.patchSize).allSatisfy({ $0 <= $1 }),
              shape.reduce(1, *) == input.count, input.allSatisfy(\.isFinite) else {
            throw MLXSegmentationError.invalidInput("Expected a finite NDHWC patch with batch 1 and channel 1, whose "
                + "dimensions are multiples of the network's downsampling \(manifest.downsampling) and no larger than the trained patch.")
        }
        return models
    }

    private func forward(input: [Float], shape: [Int], cancellationCheck: @Sendable () throws -> Void = {}) throws -> MLXArray {
        try cancellationCheck()
        let models = try validate(input: input, shape: shape)
        let stream = try stream()
        let output = try withError {
            let outputs = try models.map { try $0.forward(MLXArray(input, shape), cancellationCheck: cancellationCheck) }
            return Self.mean(outputs, stream: .stream(stream))
        }
        let isOutputFinite = try withError {
            let finite = all(isFinite(output, stream: .stream(stream)), stream: .stream(stream))
            eval(finite)
            return finite.item(Bool.self)
        }
        guard isOutputFinite else { throw MLXSegmentationError.nonFiniteOutput }
        stream.synchronize()
        return output
    }

    /// Full CPU logits are intended for bounded reference patches, not volume inference.
    public func predict(input: [Float], shape: [Int]) throws -> MLXPrediction {
        try requireIdle()
        busy = true
        var output: MLXArray?
        defer {
            output = nil
            if configuration.managesSharedAllocator && Memory.cacheMemory > configuration.cacheLimitBytes { Memory.clearCache() }
            busy = false
        }
        let started = Date()
        output = try forward(input: input, shape: shape)
        let resultShape = output!.shape
        let values = try withError { output!.asType(.float32, stream: .stream(try stream())).asArray(Float.self) }
        try Task.checkCancellation()
        return MLXPrediction(logits: values, shape: resultShape, elapsedSeconds: Date().timeIntervalSince(started), memory: .current())
    }

    /// Segments a normalized volume with a Gaussian sliding window whose scores stay on the GPU.
    /// Returns the first output channel with the highest normalized score for each input voxel,
    /// X fastest. `beforePatch` runs between patches, where the host checks memory headroom.
    public func segment(volume: [Float], plan: MLXSlidingWindowPlan, channelsPerChunk: Int = 4,
                        cancellationCheck: @Sendable () throws -> Void = {},
                        beforePatch: @Sendable () throws -> Void = {},
                        progress: @Sendable (Int, Int) -> Void = { _, _ in }) throws -> [UInt8] {
        var labels = [UInt8](repeating: 0, count: volume.count)
        let plane = plan.inputXYZ[0] * plan.inputXYZ[1]
        try slide(volume: volume, plan: plan, channelsPerChunk: channelsPerChunk, cancellationCheck: cancellationCheck,
                  beforePatch: beforePatch, progress: progress) { window, first, count, rows, columns in
            labels.replaceSubrange(first * plane ..< (first + count) * plane,
                                   with: try window.labels(z: first + plan.beforeXYZ[2], count: count, rows: rows,
                                                           columns: columns))
        }
        return labels
    }

    /// The same sliding window, returning every input voxel's normalized scores, X then channels fastest, for
    /// a host that resamples them before the argmax (Isis issue #2756).
    public func segmentScores(volume: [Float], plan: MLXSlidingWindowPlan, channelsPerChunk: Int = 4,
                              cancellationCheck: @Sendable () throws -> Void = {},
                              beforePatch: @Sendable () throws -> Void = {},
                              progress: @Sendable (Int, Int) -> Void = { _, _ in }) throws -> [Float] {
        guard let channels = models.first?.manifest.outputChannels else { throw MLXSegmentationError.notLoaded }
        var scores = [Float](repeating: 0, count: volume.count * channels)
        let plane = plan.inputXYZ[0] * plan.inputXYZ[1] * channels
        try slide(volume: volume, plan: plan, channelsPerChunk: channelsPerChunk, cancellationCheck: cancellationCheck,
                  beforePatch: beforePatch, progress: progress) { window, first, count, rows, columns in
            scores.replaceSubrange(first * plane ..< (first + count) * plane,
                                   with: try window.scores(z: first + plan.beforeXYZ[2], count: count, rows: rows,
                                                           columns: columns))
        }
        return scores
    }

    /// Runs the window and hands each run of finished input planes, relative to the input, to `finish`.
    private func slide(volume: [Float], plan: MLXSlidingWindowPlan, channelsPerChunk: Int,
                       cancellationCheck: @Sendable () throws -> Void, beforePatch: @Sendable () throws -> Void,
                       progress: @Sendable (Int, Int) -> Void,
                       finish: (MLXScoreWindow, Int, Int, Range<Int>, Range<Int>) throws -> Void) throws {
        try requireIdle()
        guard let model = models.first else { throw MLXSegmentationError.notLoaded }
        let models = self.models
        let channelCount = model.manifest.outputChannels
        guard (1...16).contains(channelsPerChunk), channelCount <= 256,
              volume.count == plan.inputXYZ.reduce(1, *), volume.allSatisfy(\.isFinite),
              zip(plan.patchDHW, model.manifest.downsampling).allSatisfy({ $0 % $1 == 0 }),
              zip(plan.patchDHW, model.manifest.patchSize).allSatisfy({ $0 <= $1 }) else {
            throw MLXSegmentationError.invalidInput("Expected a finite volume, 1...16 channels per chunk and a patch "
                + "that is a multiple of the network's downsampling, no larger than the trained patch.")
        }
        busy = true
        defer {
            if configuration.managesSharedAllocator && Memory.cacheMemory > configuration.cacheLimitBytes { Memory.clearCache() }
            busy = false
        }
        let gpu = try stream()
        let stream = StreamOrDevice.stream(gpu)
        let (width, height, depth) = (plan.inputXYZ[0], plan.inputXYZ[1], plan.inputXYZ[2])
        let padded = plan.paddedXYZ, before = plan.beforeXYZ
        let (patchDepth, patchHeight, patchWidth) = (plan.patchDHW[0], plan.patchDHW[1], plan.patchDHW[2])
        try withError { error in
            // Zero padding in normalized intensity, as the CPU patch extraction uses.
            let image = MLX.padded(MLXArray(volume, [depth, height, width]).asType(model.convolutionType, stream: stream),
                                   widths: (0..<3).map { axis in
                                       IntOrPair((before[2 - axis], padded[2 - axis] - plan.inputXYZ[2 - axis] - before[2 - axis]))
                                   }, stream: stream)
            let importance = MLXArray(plan.importance, [patchDepth, patchHeight, patchWidth])
            let voxelImportance = expandedDimensions(importance, axis: -1, stream: stream)
            // Each fold adds its share of the average; one fold adds its scores unchanged.
            let foldImportance = models.count == 1
                ? voxelImportance : multiply(voxelImportance, 1 / Float(models.count), stream: stream)
            eval(image, importance, voxelImportance, foldImportance)
            let window = MLXScoreWindow(depth: patchDepth, height: padded[1], width: padded[0],
                                        channels: channelCount, roundsToFloat16: plan.roundsToFloat16, stream: gpu)
            var finished = 0
            // Planes below the next Z origin receive no later patches.
            func finishPlanes(below limit: Int) throws {
                let first = max(finished, before[2]), last = min(limit, before[2] + depth)
                if first < last {
                    try finish(window, first - before[2], last - first, before[1] ..< before[1] + height,
                               before[0] ..< before[0] + width)
                }
                if finished < limit { window.clear(z: finished, count: limit - finished) }
                finished = limit
                try error.check()
            }
            let total = plan.startsDHW.reduce(1) { $0 * $1.count }
            var done = 0
            for z in plan.startsDHW[0] {
                try finishPlanes(below: z)
                for y in plan.startsDHW[1] {
                    for x in plan.startsDHW[2] {
                        try Task.checkCancellation()
                        try cancellationCheck()
                        try beforePatch()
                        let patch = image[z ..< z + patchDepth, y ..< y + patchHeight, x ..< x + patchWidth, stream: stream]
                            .reshaped([1, patchDepth, patchHeight, patchWidth, 1], stream: stream)
                        window.addWeights(importance, z: z, y: y, x: x)
                        for fold in models {
                            let features = try MLXInterruptedCommandBuffer.retrying {
                                try fold.features(patch, cancellationCheck: cancellationCheck)
                            }
                            for lower in stride(from: 0, to: channelCount, by: channelsPerChunk) {
                                try Task.checkCancellation()
                                try cancellationCheck()
                                let channels = lower ..< min(lower + channelsPerChunk, channelCount)
                                let logits = fold.logits(features, channels: channels)
                                    .reshaped([patchDepth, patchHeight, patchWidth, channels.count], stream: stream)
                                // One Float32 product and one rounded Float32 sum, as in the CPU accumulator.
                                window.addScores(multiply(logits.asType(.float32, stream: stream), foldImportance,
                                                          stream: stream), z: z, y: y, x: x, channels: channels)
                                try error.check()
                            }
                        }
                        done += 1
                        progress(done, total)
                    }
                }
            }
            try finishPlanes(below: padded[2])
        }
    }

    /// Calculates only one output channel group at a time, retaining the final decoder features.
    /// The consumer receives NDHWC values with C equal to channelRange.count.
    public func predictChunks(input: [Float], shapeDHW: [Int], channelsPerChunk: Int = 4,
                              cancellationCheck: @Sendable () throws -> Void = {},
                              consume: @Sendable (Range<Int>, [Float]) async throws -> Void) async throws {
        try requireIdle()
        guard channelsPerChunk > 0 && channelsPerChunk <= 16 else {
            throw MLXSegmentationError.invalidInput("Channel chunks must contain 1...16 channels.")
        }
        busy = true
        var features: [MLXArray] = []
        defer {
            features = []
            if configuration.managesSharedAllocator && Memory.cacheMemory > configuration.cacheLimitBytes { Memory.clearCache() }
            busy = false
        }
        try cancellationCheck()
        let shape = [1] + shapeDHW + [1]
        let models = try validate(input: input, shape: shape)
        features = try withError {
            try models.map { try $0.features(MLXArray(input, shape), cancellationCheck: cancellationCheck) }
        }
        let channelCount = models[0].manifest.outputChannels
        for lower in stride(from: 0, to: channelCount, by: channelsPerChunk) {
            try Task.checkCancellation()
            try cancellationCheck()
            let range = lower..<min(lower + channelsPerChunk, channelCount)
            let values = try withError {
                let stream = StreamOrDevice.stream(try stream())
                let output = Self.mean(zip(models, features).map { $0.logits($1, channels: range) }, stream: stream)
                let finite = all(isFinite(output, stream: stream), stream: stream)
                eval(finite)
                guard finite.item(Bool.self) else { throw MLXSegmentationError.nonFiniteOutput }
                return output.asType(.float32, stream: stream).asArray(Float.self)
            }
            try await consume(range, values)
        }
        try Task.checkCancellation()
        try cancellationCheck()
    }

    /// The average of the folds' logits in Float32; one fold's logits unchanged.
    private static func mean(_ outputs: [MLXArray], stream: StreamOrDevice) -> MLXArray {
        guard outputs.count > 1 else { return outputs[0] }
        let sum = outputs.dropFirst().reduce(outputs[0].asType(.float32, stream: stream)) {
            add($0, $1.asType(.float32, stream: stream), stream: stream)
        }
        return divide(sum, Float(outputs.count), stream: stream)
    }
}
