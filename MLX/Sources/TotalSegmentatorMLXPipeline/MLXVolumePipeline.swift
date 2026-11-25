//
//  MLXVolumePipeline.swift
//  TotalSegmentatorMLXPipeline
//
//  Coordinates complete volume segmentation runs, memory admission, patch inference, and label
//  restoration.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import TotalSegmentatorCore
import TotalSegmentatorMLX

public enum MLXVolumeStage: String, Sendable {
    case prepare, loadWeights, patchInference, restore
}

/// Refusals a caller can explain in its own words.
public enum MLXVolumePipelineError: Error, Equatable, CustomStringConvertible {
    /// Another volume of this process is still being segmented.
    case alreadyRunning
    /// The next allocation plus the reserve would pass this process's memory limit.
    case insufficientMemory(requiredBytes: Int, availableBytes: Int)

    public var description: String {
        switch self {
        case .alreadyRunning:
            "Another segmentation is already running in this app"
        case let .insufficientMemory(required, available):
            "Not enough memory for the selected profile (\(required / 1_048_576) MiB needed, "
                + "\(available / 1_048_576) MiB free)"
        }
    }
}

/// Owns a complete volume run, including gaps between GPU patches. A second
/// viewer cannot replace the model while the first run is still accumulating.
public actor MLXVolumePipeline {
    public static let shared = MLXVolumePipeline()
    public nonisolated static let memoryAdmissionVersion = "process-limit-v4"
    /// Kept free below the process limit at admission and before every patch.
    public nonisolated static let reserveBytes = 256 * 1_048_576
    private var running = false
    private init() {}

    public func memoryMetrics() async -> MLXMemoryMetrics {
        await MLXSegmentationSession.shared.memoryMetrics()
    }

    public func run(source: ScalarVolumeView, bundleURL: URL,
                    cancellation: CancellationToken,
                    options: MLXInferenceOptions = .init(),
                    accumulation: ScoreAccumulationPrecision = .referenceFloat16,
                    preparedInput: @Sendable (FloatVolume) throws -> Void = { _ in },
                    stage: @escaping @Sendable (MLXVolumeStage) -> Void = { _ in },
                    progress: @escaping @Sendable (Int, Int) -> Void = { _, _ in }) async throws -> LabelVolume {
        try await runOnWorkingGrid(source: source, bundleURL: bundleURL, cancellation: cancellation, options: options,
                                   accumulation: accumulation, preparedInput: preparedInput, stage: stage,
                                   progress: progress).restored(cancellation: cancellation)
    }

    /// The same run, returning the labels on the model's working grid, where upstream postprocesses them.
    public func runOnWorkingGrid(source: ScalarVolumeView, bundleURL: URL,
                                 cancellation: CancellationToken,
                                 options: MLXInferenceOptions = .init(),
                                 accumulation: ScoreAccumulationPrecision = .referenceFloat16,
                                 preparedInput: @Sendable (FloatVolume) throws -> Void = { _ in },
                                 stage: @escaping @Sendable (MLXVolumeStage) -> Void = { _ in },
                                 progress: @escaping @Sendable (Int, Int) -> Void = { _, _ in }) async throws
        -> CompactWorkingLabels {
        guard !running else { throw MLXVolumePipelineError.alreadyRunning }
        running = true
        defer { running = false }
        let scoped = bundleURL.startAccessingSecurityScopedResource()
        defer { if scoped { bundleURL.stopAccessingSecurityScopedResource() } }
        let model = MLXSegmentationSession.shared
        do {
            try cancellation.check()
            try Task.checkCancellation()
            let config = try CompactTaskConfiguration.read(from: bundleURL)
            let patchSize = try options.resolvedPatchSize(trainedPatchSize: config.patchSize,
                                                          downsampling: config.downsampling)
            stage(.prepare)
            // Preparation's copies come before the budget of the prepared grid (Isis issue #2761).
            try Self.checkMemory(requiredAdditionalBytes: Self.estimate(
                dimensionsXYZ: source.dimensions.xyz, spacingXYZ: source.affine.spacing, bundleURL: bundleURL,
                options: options).prepareBytes)
            let prepared = try config.prepare(source, cancellation: cancellation)
            try cancellation.check()
            try preparedInput(prepared.image)
            try cancellation.check()
            let geometry = try CompactWindowGeometry(input: prepared.image.dimensions, patchDHW: patchSize,
                                                     stepFraction: config.preprocessing.step_fraction)
            let budget = MLXMemoryBudget(geometry: geometry, input: prepared.image.dimensions,
                                         originalVoxelCount: prepared.originalDimensions.count,
                                         workingVoxelCount: prepared.workingDimensions.count,
                                         weightsBytes: try Self.weightsBytes(config, in: bundleURL),
                                         encoderChannelsPerVoxel: config.encoderChannelsPerVoxel,
                                         channels: config.outputChannels, channelsPerGroup: options.channelsPerGroup,
                                         float16Network: config.dtype == "float16",
                                         float16Scores: accumulation == .referenceFloat16,
                                         resampledCropVoxelCount: prepared.scoreResampling.map { _ in
                                             prepared.cropDimensions.count },
                                         transposes: prepared.transposeForward != [0, 1, 2])
            try Self.checkMemory(requiredAdditionalBytes: budget.runBytes)
            stage(.loadWeights)
            _ = try await model.load(bundleURL: bundleURL,
                                     configuration: .init(precision: config.dtype == "float16" ? .mixedFloat16 : .float32,
                                                          managesSharedAllocator: options.managesSharedAllocator))
            let plan = try MLXSlidingWindowPlan(inputXYZ: prepared.image.dimensions.xyz, paddedXYZ: geometry.padded.xyz,
                                                beforeXYZ: geometry.beforeXYZ, patchDHW: patchSize,
                                                startsDHW: geometry.startsDHW,
                                                importance: CompactSlidingWindow.gaussian(geometry.patch),
                                                roundsToFloat16: accumulation == .referenceFloat16)
            stage(.patchInference)
            let checkCancellation: @Sendable () throws -> Void = { try cancellation.check() }
            let beforePatch: @Sendable () throws -> Void = {
                try Self.checkMemory(requiredAdditionalBytes: budget.patchBytes)
            }
            if prepared.scoreResampling != nil {
                // The plan resampled the crop: nnU-Net resamples the scores back before the argmax.
                let scores = try await model.segmentScores(volume: prepared.image.samples, plan: plan,
                                                           channelsPerChunk: options.channelsPerGroup,
                                                           cancellationCheck: checkCancellation,
                                                           beforePatch: beforePatch, progress: progress)
                try await model.unload()
                try cancellation.check()
                try Task.checkCancellation()
                stage(.restore)
                return try CompactLabelRestoration.working(scores: scores, channels: config.outputChannels,
                                                            prepared: prepared, labels: config.labelNames,
                                                            roundsToFloat16: accumulation == .referenceFloat16,
                                                            cancellation: cancellation)
            }
            let channels = try await model.segment(volume: prepared.image.samples, plan: plan,
                                                   channelsPerChunk: options.channelsPerGroup,
                                                   cancellationCheck: checkCancellation,
                                                   beforePatch: beforePatch, progress: progress)
            try await model.unload()
            try cancellation.check()
            try Task.checkCancellation()
            stage(.restore)
            // Output channels are the label values themselves.
            return try CompactLabelRestoration.working(channels: channels, prepared: prepared, labels: config.labelNames,
                                                        cancellation: cancellation)
        } catch {
            try? await model.unload()
            throw error
        }
    }

    /// The weights of every fold, which a run keeps loaded together, twice: loading holds the decoded file and
    /// its cast copy at once. For the Dataset297 FP16 bundle this is the 64 MiB the budget used before.
    private nonisolated static func weightsBytes(_ config: CompactTaskConfiguration, in bundleURL: URL) throws -> Int {
        try config.folds.reduce(0) { total, fold in
            let url = bundleURL.appendingPathComponent(fold.weightsFile)
            return total + 2 * (try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0)
        }
    }

    /// Compares the next allocation with this process's own limit, which the
    /// operating system reports per device. Metal allocations count toward it.
    private static func checkMemory(requiredAdditionalBytes: Int) throws {
        #if os(iOS)
        let available = MLXProcessMemory.current()?.availableBytes ?? 0
        guard available >= UInt64(requiredAdditionalBytes + reserveBytes) else {
            throw MLXVolumePipelineError.insufficientMemory(requiredBytes: requiredAdditionalBytes + reserveBytes,
                                                           availableBytes: Int(clamping: available))
        }
        #endif
    }

    /// What a run of one bundle on a `dimensionsXYZ` volume at `spacingXYZ` mm asks for, without the reserve:
    /// while it prepares the volume and at its peak, which includes preparation, with the size of its working
    /// grid, before the volume is prepared. All are upper bounds:
    /// preparation crops the resampled grid to the body, which can only make it smaller, and the volume's axes,
    /// whose canonical order is known only then, take their most demanding assignment to the anisotropic outer
    /// and plan spacings.
    nonisolated static func estimate(dimensionsXYZ: [Int], spacingXYZ: [Double], bundleURL: URL,
                                     options: MLXInferenceOptions) throws
        -> (peakBytes: Int, prepareBytes: Int, workingVoxelCount: Int) {
        guard dimensionsXYZ.count == 3, spacingXYZ.count == 3, spacingXYZ.allSatisfy({ $0.isFinite && $0 > 0 }) else {
            throw TSError.invalid("Expected three dimensions and three positive spacings")
        }
        let config = try CompactTaskConfiguration.read(from: bundleURL)
        let patchSize = try options.resolvedPatchSize(trainedPatchSize: config.patchSize,
                                                          downsampling: config.downsampling)
        let plan = config.preprocessing
        // The plan's spacing and axis order over canonical X, Y, Z.
        let planSpacing = (0..<3).map { plan.spacing[plan.transposeBackward[2 - $0]] }
        func resized(_ dimensions: [Int], _ from: [Double], _ to: [Double]) -> [Int] {
            (0..<3).map { max(1, Int((Double(dimensions[$0]) * from[$0] / to[$0]).rounded(.toNearestOrEven))) }
        }
        var worst = (peakBytes: 0, prepareBytes: 0, workingVoxelCount: 0)
        for axes in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            let dimensions = axes.map { dimensionsXYZ[$0] }, spacing = axes.map { spacingXYZ[$0] }
            let outerSpacing = config.outerResampling?.spacing ?? spacing
            let working = resized(dimensions, spacing, outerSpacing)
            let planGrid = resized(working, outerSpacing, planSpacing)
            let network = try VolumeDimensions(plan.transpose_forward.map { planGrid[2 - $0] }.reversed())
            let geometry = try CompactWindowGeometry(input: network, patchDHW: patchSize,
                                                     stepFraction: plan.step_fraction)
            let budget = MLXMemoryBudget(geometry: geometry, input: network,
                                         originalVoxelCount: dimensionsXYZ.reduce(1, *),
                                         workingVoxelCount: working.reduce(1, *),
                                         weightsBytes: try weightsBytes(config, in: bundleURL),
                                         encoderChannelsPerVoxel: config.encoderChannelsPerVoxel,
                                         channels: config.outputChannels, channelsPerGroup: options.channelsPerGroup,
                                         float16Network: config.dtype == "float16", float16Scores: true,
                                         resampledCropVoxelCount: planGrid == working ? nil : working.reduce(1, *),
                                         transposes: plan.transpose_forward != [0, 1, 2])
            worst = (max(worst.peakBytes, budget.runBytes, budget.prepareBytes),
                     max(worst.prepareBytes, budget.prepareBytes), max(worst.workingVoxelCount, working.reduce(1, *)))
        }
        return worst
    }
}

/// Conservative extra memory for a run, from its geometry and the network peak. The network's part was
/// measured on the MELANIX whole-body CT with 80³, 96³ and 112×112×128 patches of the Dataset297 network
/// (Mac, fused normalization): about 210 B per patch voxel plus a fixed part, with roughly 20% margin, which is
/// 7.05 B per encoder channel of a block voxel in FP16 (Isis issue #2761). Recalibrate when the network code
/// changes.
struct MLXMemoryBudget {
    /// FP16 network bytes per block voxel and per channel of `encoderChannelsPerVoxel`.
    static let networkBytesPerChannelVoxel = 7.05
    /// The process's share of a GPU run outside MLX's count: Metal pipelines, command buffers and host copies,
    /// 100–300 MiB above MLX's peak in the measurements of issue #2761.
    static let processOverheadBytes = 192 * 1_048_576
    /// Network activations and one channel group's accumulation temporaries.
    let patchBytes: Int
    /// Weights, GPU image, score window, labels and the first patch.
    let runBytes: Int
    /// Preparation, before the model loads: the resampled working grid, the crop cut from it and, when the plan
    /// resamples the crop, its Float64 copies and the plan's grid, then the transposed copy.
    let prepareBytes: Int

    /// `resampledCropVoxelCount` is the crop's size when the plan resampled it: the run then keeps every
    /// voxel's scores on the host and resamples them to the crop before the argmax. `workingVoxelCount` is the
    /// working grid's, where the labels are pasted before they are restored.
    init(geometry: CompactWindowGeometry, input: VolumeDimensions, originalVoxelCount: Int, workingVoxelCount: Int,
         weightsBytes: Int, encoderChannelsPerVoxel: Double,
         channels: Int, channelsPerGroup: Int, float16Network: Bool, float16Scores: Bool,
         resampledCropVoxelCount: Int? = nil, transposes: Bool = false) {
        let patchVoxels = geometry.patch.count
        let plane = geometry.padded.width * geometry.padded.height
        let scoreBytes = float16Scores ? 2 : 4
        let perVoxel = Int((encoderChannelsPerVoxel * Self.networkBytesPerChannelVoxel).rounded(.up))
        let networkBytes = (256 * 1_048_576 + patchVoxels * perVoxel) * (float16Network ? 1 : 2)
        // Logits, their Float32 product, the window block in Float32 and its rounded copy.
        let groupBytes = patchVoxels * channelsPerGroup * (2 + 4 + 4 + 4 + scoreBytes)
        patchBytes = networkBytes + groupBytes
        let imageBytes = geometry.padded.count * 2 + input.count * 4
        let windowBytes = geometry.patch.depth * plane * (channels + 1) * scoreBytes
        // Four planes of Float32 sums and normalized scores while reducing, and the labels or scores kept.
        let hostScoreBytes = resampledCropVoxelCount == nil ? 0 : input.count * channels * 4
        let labelBytes = 4 * plane * channels * (4 + 4 + scoreBytes)
            + (resampledCropVoxelCount == nil ? input.count : hostScoreBytes)
        let gpuPhase = weightsBytes + imageBytes + windowBytes + labelBytes + patchBytes + Self.processOverheadBytes
        // The crop's labels, the working grid they are pasted into, and the original grid restored from it.
        let restorePhase = (resampledCropVoxelCount.map { hostScoreBytes + $0 } ?? input.count * 2)
            + workingVoxelCount + originalVoxelCount
        runBytes = max(gpuPhase, restorePhase)
        let crop = resampledCropVoxelCount ?? input.count
        prepareBytes = 4 * workingVoxelCount + 4 * crop
            + (resampledCropVoxelCount == nil ? 0 : 8 * crop + 12 * input.count) + (transposes ? 4 * input.count : 0)
    }
}
