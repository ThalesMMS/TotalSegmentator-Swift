import Darwin
import Foundation
import os
import TotalSegmentatorCore
import TotalSegmentatorMLX

public enum MLXVolumeStage: String, Sendable {
    case prepare, loadWeights, patchInference, blending, restore
}

/// Owns a complete volume run, including gaps between GPU patches. A second
/// viewer cannot replace the model while the first run is blending channels.
public actor MLXVolumePipeline {
    public static let shared = MLXVolumePipeline()
    public nonisolated static let memoryAdmissionVersion = "ipad-ct461-v2"
    public nonisolated static let float16AdditionalBytes = 2_200 * 1_048_576
    public nonisolated static let float32AdditionalBytes = 2_850 * 1_048_576
    private var running = false
    private init() {}

    public func memoryMetrics() async -> MLXMemoryMetrics {
        await MLXSegmentationSession.shared.memoryMetrics()
    }

    public func run(source: ScalarVolumeView, bundleURL: URL, scratchDirectory: URL,
                    cancellation: CancellationToken,
                    accumulation: ScoreAccumulationPrecision = .referenceFloat16,
                    preparedInput: @Sendable (FloatVolume) throws -> Void = { _ in },
                    stage: @escaping @Sendable (MLXVolumeStage) -> Void = { _ in },
                    progress: @escaping @Sendable (Int, Int) -> Void = { _, _ in }) async throws -> LabelVolume {
        guard !running else { throw TSError.invalid("Já existe uma segmentação em execução neste aplicativo") }
        running = true
        defer { running = false }
        let scoped = bundleURL.startAccessingSecurityScopedResource()
        defer { if scoped { bundleURL.stopAccessingSecurityScopedResource() } }
        let pressure = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: .global(qos: .utility))
        pressure.setEventHandler { cancellation.cancel() }
        pressure.resume()
        defer { pressure.cancel() }
        let model = MLXSegmentationSession.shared
        do {
            try cancellation.check()
            try Task.checkCancellation()
            let config = try CompactTaskConfiguration.read(from: bundleURL)
            stage(.prepare)
            let prepared = try config.prepare(source, cancellation: cancellation)
            try cancellation.check()
            try preparedInput(prepared.image)
            try cancellation.check()
            let mixed = config.dtype == "float16"
            try Self.checkMemory(requiredAdditionalBytes: mixed ? Self.float16AdditionalBytes : Self.float32AdditionalBytes)
            stage(.loadWeights)
            _ = try await model.load(bundleURL: bundleURL, configuration: .init(precision: mixed ? .mixedFloat16 : .float32))
            let labels = try await CompactSlidingWindow.predict(prepared.image, patchDHW: config.patchSize,
                stepFraction: config.preprocessing.step_fraction, channelLabels: Array(0..<config.outputChannels),
                scratchDirectory: scratchDirectory, accumulation: accumulation, cancellation: cancellation,
                predict: { input, shape, consume in
                    try cancellation.check()
                    try Self.checkMemory(requiredAdditionalBytes: 0)
                    stage(.patchInference)
                    try await model.predictChunks(input: input, shapeDHW: shape, channelsPerChunk: 4,
                                                  cancellationCheck: { try cancellation.check() }) { channels, values in
                        try cancellation.check()
                        stage(.blending)
                        try await consume(channels, values)
                    }
                    try cancellation.check()
                }, progress: progress)
            try await model.unload()
            try cancellation.check()
            try Task.checkCancellation()
            stage(.restore)
            return try CompactLabelRestoration.restore(labels, prepared: prepared, labels: config.labelNames,
                                                        cancellation: cancellation)
        } catch {
            try? await model.unload()
            throw error
        }
    }

    /// Conservative initial admission envelope, to be calibrated from physical
    /// device reports. Process footprint already includes GPU allocations.
    private static func checkMemory(requiredAdditionalBytes: Int) throws {
        #if os(iOS)
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        let margin = 256 * 1_048_576
        guard result == KERN_SUCCESS,
              info.phys_footprint + UInt64(requiredAdditionalBytes) <= 3 * 1_073_741_824,
              os_proc_available_memory() >= requiredAdditionalBytes + margin else {
            throw TSError.invalid("Memória disponível insuficiente para o perfil selecionado. Feche outros exames antes de tentar novamente.")
        }
        #endif
    }
}
