import Foundation
import Metal
import MLX

public enum MLXPrecision: String, Codable, Sendable { case float32, mixedFloat16 }

public struct MLXSessionConfiguration: Codable, Sendable {
    public var precision: MLXPrecision
    public var cacheLimitBytes: Int
    public init(precision: MLXPrecision = .float32, cacheLimitBytes: Int = 64 * 1_048_576) {
        self.precision = precision
        self.cacheLimitBytes = cacheLimitBytes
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
    public let elapsedSeconds: Double
    public let memory: MLXMemoryMetrics
}

/// The single process-wide owner of MLX arrays, stream, and allocator settings.
/// No GPU work runs on MainActor. Public values contain no MLXArray references.
public actor MLXSegmentationSession {
    public static let shared = MLXSegmentationSession()
    private var model: PlainConvUNet?
    private var executionStream: MLX.Stream?
    private var busy = false
    private var configuration = MLXSessionConfiguration()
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
        let weightsURL = try manifest.verifyWeights(in: bundleURL)
        model = nil
        stream.synchronize()
        Memory.clearCache()
        Memory.cacheLimit = configuration.cacheLimitBytes
        Memory.peakMemory = 0
        do {
            model = try withError {
                try PlainConvUNet(manifest: manifest, weightsURL: weightsURL, precision: configuration.precision,
                                 stream: .stream(stream))
            }
        } catch {
            model = nil
            stream.synchronize()
            Memory.clearCache()
            throw error
        }
        self.configuration = configuration
        stream.synchronize()
        return MLXLoadReport(gpu: MTLCreateSystemDefaultDevice()?.name ?? "unknown", revision: MLXBackendInfo.revision,
                             precision: configuration.precision, weightsSHA256: manifest.weightsSHA256,
                             elapsedSeconds: Date().timeIntervalSince(started), memory: .current())
    }

    public func unload() throws {
        try requireIdle()
        executionStream?.synchronize()
        model = nil
        Memory.clearCache()
    }

    public func trimCache() throws -> MLXMemoryMetrics {
        try requireIdle()
        executionStream?.synchronize()
        Memory.clearCache()
        return .current()
    }

    public func memoryMetrics() -> MLXMemoryMetrics { .current() }

    /// Bounded diagnostic captures for locating numerical drift against reference stages.
    public func referenceStages(input: [Float], shape: [Int]) throws -> [String: [Float]] {
        try requireIdle()
        guard let model else { throw MLXSegmentationError.notLoaded }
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

    private func forward(input: [Float], shape: [Int], cancellationCheck: @Sendable () throws -> Void = {}) throws -> MLXArray {
        try cancellationCheck()
        guard let model else { throw MLXSegmentationError.notLoaded }
        guard shape.count == 5, shape[0] == 1, shape[4] == model.manifest.inputChannels,
              shape[1...3].allSatisfy({ $0 > 0 && $0 % 16 == 0 }),
              zip(shape[1...3], model.manifest.patchSize).allSatisfy({ $0 <= $1 }),
              shape.reduce(1, *) == input.count, input.allSatisfy(\.isFinite) else {
            throw MLXSegmentationError.invalidInput("Expected a finite NDHWC patch with batch 1, channel 1 and dimensions divisible by 16, no larger than the trained patch.")
        }
        let stream = try stream()
        let output = try withError { try model.forward(MLXArray(input, shape), cancellationCheck: cancellationCheck) }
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
            if Memory.cacheMemory > configuration.cacheLimitBytes { Memory.clearCache() }
            busy = false
        }
        let started = Date()
        output = try forward(input: input, shape: shape)
        let resultShape = output!.shape
        let values = try withError { output!.asType(.float32, stream: .stream(try stream())).asArray(Float.self) }
        try Task.checkCancellation()
        return MLXPrediction(logits: values, shape: resultShape, elapsedSeconds: Date().timeIntervalSince(started), memory: .current())
    }

    /// Keeps the logits on the GPU and transfers only a bounded channel batch to the consumer.
    /// The consumer receives NDHWC values with C equal to channelRange.count.
    public func predictChunks(input: [Float], shapeDHW: [Int], channelsPerChunk: Int = 4,
                              cancellationCheck: @Sendable () throws -> Void = {},
                              consume: @Sendable (Range<Int>, [Float]) async throws -> Void) async throws {
        try requireIdle()
        guard channelsPerChunk > 0 && channelsPerChunk <= 16 else {
            throw MLXSegmentationError.invalidInput("Channel chunks must contain 1...16 channels.")
        }
        busy = true
        var output: MLXArray?
        defer {
            output = nil
            if Memory.cacheMemory > configuration.cacheLimitBytes { Memory.clearCache() }
            busy = false
        }
        output = try forward(input: input, shape: [1] + shapeDHW + [1], cancellationCheck: cancellationCheck)
        let channelCount = output!.dim(4)
        for lower in stride(from: 0, to: channelCount, by: channelsPerChunk) {
            try Task.checkCancellation()
            try cancellationCheck()
            let range = lower..<min(lower + channelsPerChunk, channelCount)
            let values = try withError {
                let stream = StreamOrDevice.stream(try stream())
                return output![.ellipsis, range, stream: stream].asType(.float32, stream: stream).asArray(Float.self)
            }
            try await consume(range, values)
        }
        try Task.checkCancellation()
        try cancellationCheck()
    }
}
