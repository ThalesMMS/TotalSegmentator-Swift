import Foundation
import TotalSegmentatorCore

/// Runs a task of the catalog (Isis issue #2757): when the task crops, the crop model first segments the
/// whole volume; the union of the region's labels, grown by the catalog's margin, bounds the box the task's
/// model runs on, and its labels are pasted back into the original grid (`--robust_crop` upstream). The task's
/// postprocessing runs on the model's working grid, after its parts are combined there (Isis issue #2760).
/// One run at a time; each model loads, runs with its own memory admission, and unloads before the next.
public actor MLXPresetPipeline {
    /// Runs one bundle on a volume, reporting its stages and blocks, and returns labels on its working grid.
    public typealias ModelRun = @Sendable (_ source: ScalarVolumeView, _ bundleURL: URL,
                                           _ stage: @escaping @Sendable (MLXVolumeStage) -> Void,
                                           _ progress: @escaping @Sendable (Int, Int) -> Void) async throws
        -> CompactWorkingLabels

    public static let shared = MLXPresetPipeline()
    private var running = false

    public init() {}

    /// `bundle` returns the bundle of a dataset: the task's own and its crop model's. A `reusedRegion` of the
    /// crop model's dataset, on the source's grid, replaces running the crop model. `smallBlobCubicMillimeters`
    /// removes smaller components of every label (`--remove_small_blobs`).
    public func run(source: ScalarVolumeView, task: String, profile: TaskCatalog.ProfileName, catalog: TaskCatalog,
                    bundle: @Sendable (Int) throws -> URL, reusedRegion: MLXReusedRegion? = nil,
                    smallBlobCubicMillimeters: Double? = nil,
                    cancellation: CancellationToken,
                    options: MLXInferenceOptions = .init(),
                    accumulation: ScoreAccumulationPrecision = .referenceFloat16,
                    step: @escaping @Sendable (MLXPresetStep) -> Void = { _ in },
                    stage: @escaping @Sendable (MLXVolumeStage) -> Void = { _ in },
                    progress: @escaping @Sendable (Int, Int) -> Void = { _, _ in }) async throws -> MLXPresetResult {
        try await run(source: source, task: task, profile: profile, catalog: catalog, bundle: bundle,
                      reusedRegion: reusedRegion, smallBlobCubicMillimeters: smallBlobCubicMillimeters,
                      cancellation: cancellation, step: step, stage: stage, progress: progress) {
            source, bundleURL, stage, progress in
            try await MLXVolumePipeline.shared.runOnWorkingGrid(source: source, bundleURL: bundleURL,
                                                                cancellation: cancellation, options: options,
                                                                accumulation: accumulation, stage: stage,
                                                                progress: progress)
        }
    }

    /// The same run with `model` in place of the MLX volume pipeline.
    func run(source: ScalarVolumeView, task: String, profile: TaskCatalog.ProfileName, catalog: TaskCatalog,
             bundle: @Sendable (Int) throws -> URL, reusedRegion: MLXReusedRegion? = nil,
             smallBlobCubicMillimeters: Double? = nil, cancellation: CancellationToken,
             step: @escaping @Sendable (MLXPresetStep) -> Void, stage: @escaping @Sendable (MLXVolumeStage) -> Void,
             progress: @escaping @Sendable (Int, Int) -> Void, model: ModelRun) async throws -> MLXPresetResult {
        guard !running else { throw MLXVolumePipelineError.alreadyRunning }
        running = true
        defer { running = false }
        let reused = reusedRegion.flatMap { $0.labels.dimensions == source.dimensions ? $0 : nil }
        let plan = Plan(catalog: catalog, reused: reused, count: try Self.modelCount(task, profile, catalog, reused))
        var next = 0
        return try await execute(source: source, task: task, profile: profile, plan: plan, next: &next,
                                 smallBlobCubicMillimeters: smallBlobCubicMillimeters, bundle: bundle,
                                 cancellation: cancellation, step: step, stage: stage, progress: progress, model: model)
    }

    /// The memory a run of `task` asks for at admission, reserve included, before the volume is prepared (Isis
    /// issue #2761): the most demanding of its models, each with what the run holds while it runs, and of its
    /// postprocessing. Every model is bounded as if it ran on the whole volume, since the crop box is known only
    /// after the region's model. A `reusedRegionDataset` stands in for running that crop model.
    public nonisolated static func estimatedAdmissionBytes(dimensionsXYZ: [Int], spacingXYZ: [Double], task: String,
                                                           profile: TaskCatalog.ProfileName, catalog: TaskCatalog,
                                                           bundle: (Int) throws -> URL,
                                                           reusedRegionDataset: Int? = nil,
                                                           smallBlobCubicMillimeters: Double? = nil,
                                                           options: MLXInferenceOptions = .init()) throws -> Int {
        try withoutActuallyEscaping(bundle) { bundle in
            let estimate = Estimate(dimensionsXYZ: dimensionsXYZ, spacingXYZ: spacingXYZ, catalog: catalog,
                                    bundle: bundle, reusedRegionDataset: reusedRegionDataset, options: options)
            return try estimate.peakBytes(task, profile, held: 0, smallBlobCubicMillimeters: smallBlobCubicMillimeters)
        } + MLXVolumePipeline.reserveBytes
    }

    /// Walks a task's models as `execute` runs them.
    private struct Estimate {
        let dimensionsXYZ: [Int]
        let spacingXYZ: [Double]
        let catalog: TaskCatalog
        let bundle: (Int) throws -> URL
        let reusedRegionDataset: Int?
        let options: MLXInferenceOptions

        /// Labels on the volume's grid, at most two bytes a voxel.
        var labelBytes: Int { 2 * dimensionsXYZ.reduce(1, *) }

        /// `LabelVolume` values widened to UInt16, the component map, the search stack and the result: the most
        /// a postprocessing rule or the vertebral-body refinement holds per voxel of its grid.
        static let postprocessingBytesPerVoxel = 16

        func model(_ dataset: Int) throws -> (peakBytes: Int, prepareBytes: Int, workingVoxelCount: Int) {
            try MLXVolumePipeline.estimate(dimensionsXYZ: dimensionsXYZ, spacingXYZ: spacingXYZ,
                                           bundleURL: bundle(dataset), options: options)
        }

        /// The peak of `task` while the run already holds `held` bytes.
        func peakBytes(_ task: String, _ profile: TaskCatalog.ProfileName?, held: Int,
                       smallBlobCubicMillimeters: Double? = nil) throws -> Int {
            let (record, settings) = try MLXPresetPipeline.settings(task, profile, catalog)
            var held = held, peak = 0
            if let region = record.crop {
                if let dataset = region.model.dataset {
                    if dataset != reusedRegionDataset { peak = try held + model(dataset).peakBytes }
                } else {
                    peak = try peakBytes(region.model.task, region.model.profile, held: held)
                }
                // The region's labels, until the box is cut.
                held += labelBytes
            }
            var working = 0
            for (index, dataset) in (settings.parts?.map(\.dataset) ?? [settings.datasets[0]]).enumerated() {
                let own = try model(dataset)
                // After the first part, the combined labels on the parts' working grid.
                peak = max(peak, held + own.peakBytes + (index == 0 ? 0 : 2 * own.workingVoxelCount))
                working = max(working, own.workingVoxelCount)
            }
            let postprocessing = CompactPostprocessing(record: record, smallBlobCubicMillimeters: smallBlobCubicMillimeters)
            if postprocessing.changesModelGrid {
                peak = max(peak, held + Self.postprocessingBytesPerVoxel * working)
            }
            if let refinement = postprocessing.vertebraeBodyRefinement, let dataset = refinement.dataset {
                // The restored labels while the vertebral-body model runs, then both and the dilation.
                peak = max(peak, try held + labelBytes + model(dataset).peakBytes,
                           held + labelBytes + Self.postprocessingBytesPerVoxel * dimensionsXYZ.reduce(1, *))
            }
            return peak
        }
    }

    /// What every stage of a run shares.
    private struct Plan {
        let catalog: TaskCatalog
        let reused: MLXReusedRegion?
        /// Models the run loads, for the steps it reports.
        let count: Int
    }

    private static func settings(_ task: String, _ profile: TaskCatalog.ProfileName?, _ catalog: TaskCatalog) throws
        -> (TaskCatalog.Record, TaskCatalog.Profile) {
        guard let record = catalog.record(task), record.availability.status == .supported,
              let profile = profile ?? (record.profiles.count == 1 ? record.profiles.keys.first : .standard),
              let settings = record.profiles[profile] else {
            throw TSError.unsupported("The task catalog does not run \(task) \(profile?.rawValue ?? "")")
        }
        if let reason = settings.unsupportedReason { throw TSError.unsupported(reason) }
        guard !(settings.parts?.isEmpty ?? (settings.datasets.count != 1)) else {
            throw TSError.unsupported("The task catalog declares no model for \(task)")
        }
        return (record, settings)
    }

    /// The models a task loads: its crop model or first stage, unless a saved result replaces it, its parts and
    /// the model that refines them.
    private static func modelCount(_ task: String, _ profile: TaskCatalog.ProfileName?, _ catalog: TaskCatalog,
                                   _ reused: MLXReusedRegion?) throws -> Int {
        let (record, settings) = try settings(task, profile, catalog)
        let own = (settings.parts?.count ?? 1) + (record.postprocessing?.vertebraeBodyRefinement == nil ? 0 : 1)
        guard let region = record.crop else { return own }
        guard let dataset = region.model.dataset else {
            return own + (try modelCount(region.model.task, region.model.profile, catalog, reused))
        }
        return own + (reused?.dataset == dataset ? 0 : 1)
    }

    /// Runs `task` on `source`: its region first (the crop model, a saved result or a whole first-stage preset),
    /// then its model or parts on the region's box, postprocessed on their working grid and pasted back into
    /// `source`'s grid. A first stage runs without `--remove_small_blobs`, as upstream's does.
    private func execute(source: ScalarVolumeView, task: String, profile: TaskCatalog.ProfileName?, plan: Plan,
                         next: inout Int, smallBlobCubicMillimeters: Double? = nil,
                         bundle: @Sendable (Int) throws -> URL, cancellation: CancellationToken,
                         step: @escaping @Sendable (MLXPresetStep) -> Void,
                         stage: @escaping @Sendable (MLXVolumeStage) -> Void,
                         progress: @escaping @Sendable (Int, Int) -> Void, model: ModelRun) async throws -> MLXPresetResult {
        let (record, settings) = try Self.settings(task, profile, plan.catalog)
        var input = source
        var crop: CompactCrop?
        var reusedSource: String?
        if let region = record.crop {
            let organs: LabelVolume
            if let dataset = region.model.dataset, let reused = plan.reused, reused.dataset == dataset {
                organs = reused.labels
                reusedSource = reused.source
            } else if let dataset = region.model.dataset {
                step(MLXPresetStep(index: next, count: plan.count, purpose: .locatingRegion, task: region.model.task))
                next += 1
                organs = try await model(source, try bundle(dataset), stage, progress).restored(cancellation: cancellation)
            } else {
                // Two stages: the region comes from another task's whole preset (`teeth` upstream).
                switch try await execute(source: source, task: region.model.task, profile: region.model.profile,
                                         plan: plan, next: &next, bundle: bundle, cancellation: cancellation,
                                         step: step, stage: stage, progress: progress, model: model) {
                case let .segmented(labels, _): organs = labels
                case let .regionNotFound(labels): return .regionNotFound(regionLabels: labels)
                }
            }
            try cancellation.check()
            try Task.checkCancellation()
            let values = organs.labels.filter { region.labels.contains($0.value) }.map(\.key)
            guard values.count == Set(region.labels).count else {
                throw TSError.invalid("The crop model does not predict every label of the region")
            }
            guard let box = try CompactCrop.around(organs, labels: Set(values),
                                                   marginMillimeters: region.marginMillimeters,
                                                   cancellation: cancellation) else {
                return .regionNotFound(regionLabels: region.labels)
            }
            input = try source.cropped(box)
            crop = box
        }
        var working: CompactWorkingLabels
        if let parts = settings.parts {
            // Parts share the input, so they share its working grid, where upstream combines them.
            let finalLabels = Dictionary(record.labels.map { ($0.value, $0.key) }, uniquingKeysWith: { first, _ in first })
            var combination: CompactPartCombination?
            var original: (dimensions: VolumeDimensions, affine: Affine, canonical: VolumeDimensions)?
            for part in parts {
                step(MLXPresetStep(index: next, count: plan.count, purpose: .segmenting, task: task,
                                   reusedRegionSource: reusedSource))
                next += 1
                let predicted = try await model(input, try bundle(part.dataset), stage, progress)
                try cancellation.check()
                try Task.checkCancellation()
                if combination == nil {
                    combination = CompactPartCombination(dimensions: predicted.labels.dimensions,
                                                         affine: predicted.labels.affine,
                                                         largestLabel: record.labels.keys.max() ?? 0)
                }
                try combination?.add(predicted.labels, finalLabels: part.labels.compactMapValues { finalLabels[$0] })
                original = original ?? (predicted.originalDimensions, predicted.originalAffine,
                                         predicted.canonicalDimensions)
            }
            guard let combination, let original else {
                throw TSError.unsupported("The task catalog declares no model for \(task)")
            }
            working = CompactWorkingLabels(labels: try combination.volume(labels: record.labels),
                                           originalDimensions: original.dimensions, originalAffine: original.affine,
                                           canonicalDimensions: original.canonical)
        } else {
            step(MLXPresetStep(index: next, count: plan.count, purpose: .segmenting, task: task,
                               reusedRegionSource: reusedSource))
            next += 1
            working = try await model(input, try bundle(settings.datasets[0]), stage, progress)
        }
        try cancellation.check()
        let postprocessing = CompactPostprocessing(record: record, smallBlobCubicMillimeters: smallBlobCubicMillimeters)
        if postprocessing.changesModelGrid {
            working.labels = try postprocessing.modelGrid(working.labels, cancellation: cancellation)
        }
        var labels = try working.restored(cancellation: cancellation)
        if let crop {
            labels = try labels.uncropped(crop, into: source.dimensions, affine: source.affine)
        }
        if let refinement = postprocessing.vertebraeBodyRefinement, let dataset = refinement.dataset {
            // `vertebrae_pp_refined`: the vertebral-body model on the whole volume bounds the dilated vertebrae.
            step(MLXPresetStep(index: next, count: plan.count, purpose: .refining, task: refinement.task))
            next += 1
            let bodies = try await model(source, try bundle(dataset), stage, progress).restored(cancellation: cancellation)
            try cancellation.check()
            labels = try CompactPostprocessing.refined(labels, bodies: bodies, cancellation: cancellation)
        }
        return .segmented(labels, crop: crop)
    }
}
