//
//  Runner.swift
//  TSMLXVolumeValidate
//
//  Runs volume segmentation validation, checks model stores, and exports outputs and performance
//  evidence.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import TotalSegmentatorCore
import TotalSegmentatorMLXPipeline

@main
struct Runner {
    static func main() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        if args.first == "--store-check" {
            // Validates each bundle as the app's model store does (Isis issue #2762), before it is published.
            for path in args.dropFirst() {
                let model = try await MLXModelStore.shared.bundledModel(at: URL(fileURLWithPath: path, isDirectory: true))
                print("store-accepted \(model.dataset)-\(model.precision) \(model.id.dropFirst("bundled-".count)) \(path)")
            }
            return
        }
        guard args.count >= 3, (args.count - 3).isMultiple(of: 2) else {
            throw TSError.invalid("Usage: ts-mlx-volume-validate MODEL_BUNDLE INPUT.nii.gz OUTPUT_DIRECTORY [--patch D,H,W | --patch-scale S] [--channels-per-group N] [--task NAME --profile standard|fast|fastest [--crop-bundle BUNDLE [--crop-labels LABELS.u8]] [--bundles-root DIR] [--remove-small-blobs MM3] [--roi-subset NAME,NAME...]] | --store-check BUNDLE...")
        }
        var patchSize: [Int]?
        var patchScale: Double?
        var channelsPerGroup = 4
        var task: String?, profile: TaskCatalog.ProfileName?, cropBundle: URL?, cropLabels: URL?, bundlesRoot: URL?
        var smallBlobs: Double?
        var roiSubset: Set<String>?
        for index in stride(from: 3, to: args.count, by: 2) {
            switch args[index] {
            case "--patch":
                patchSize = try args[index + 1].split(separator: ",", omittingEmptySubsequences: false).map {
                    guard let value = Int($0) else { throw TSError.invalid("Expected --patch D,H,W") }
                    return value
                }
            // Each model's own block times S, as the app's reduced and small blocks (Isis issue #2790).
            case "--patch-scale":
                guard let value = Double(args[index + 1]), value > 0, value <= 1 else {
                    throw TSError.invalid("Expected --patch-scale in (0, 1]")
                }
                patchScale = value
            case "--channels-per-group":
                guard let value = Int(args[index + 1]) else { throw TSError.invalid("Expected a channel count") }
                channelsPerGroup = value
            case "--task": task = args[index + 1]
            case "--profile":
                guard let value = TaskCatalog.ProfileName(rawValue: args[index + 1]) else {
                    throw TSError.invalid("Expected --profile standard, fast or fastest")
                }
                profile = value
            case "--crop-bundle": cropBundle = URL(fileURLWithPath: args[index + 1])
            case "--crop-labels": cropLabels = URL(fileURLWithPath: args[index + 1])
            // Other models of the task (parts, stages) as DIR/<dataset>-<dtype of MODEL_BUNDLE>.
            case "--bundles-root": bundlesRoot = URL(fileURLWithPath: args[index + 1], isDirectory: true)
            case "--remove-small-blobs":
                guard let value = Double(args[index + 1]), value > 0 else { throw TSError.invalid("Expected mm³") }
                smallBlobs = value
            // `--roi_subset` upstream: structures of total or total_mr (TotalSegmentator-Swift #18).
            case "--roi-subset": roiSubset = Set(args[index + 1].split(separator: ",").map(String.init))
            default: throw TSError.invalid("Unknown option: \(args[index])")
            }
        }
        let options = MLXInferenceOptions(patchSize: patchSize, patchScale: patchScale, channelsPerGroup: channelsPerGroup)
        let bundle = URL(fileURLWithPath: args[0]), inputURL = URL(fileURLWithPath: args[1])
        let output = URL(fileURLWithPath: args[2], isDirectory: true)
        let configuration = try CompactTaskConfiguration.read(from: bundle)
        let resolvedPatch = try options.resolvedPatchSize(trainedPatchSize: configuration.patchSize,
                                                          downsampling: configuration.downsampling)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        // Validation-only NIfTI reader; the viewer supplies its existing scalar bytes.
        let input = try NIfTI.read(inputURL)
        let dimensions = try VolumeDimensions(input.data.shape)
        let source = try ScalarVolumeView(dimensions: dimensions, affine: input.affine) { x, y, z in
            input.data.values[(x * dimensions.height + y) * dimensions.depth + z]
        }
                let before = MLXProcessMemory.current()
        let clock = RunMonitor()
        let started = Date()
        let result: LabelVolume
        var presetReport: [String: Any] = [:]
        if let task {
            // The task's catalog run, cropping by the crop bundle's model when the task crops (Isis issue #2757).
            let datasets = [configuration.dataset: bundle].merging(
                try cropBundle.map { [try CompactTaskConfiguration.read(from: $0).dataset: $0] } ?? [:]) { own, _ in own }
            // Saved crop model labels (u8, X fastest, the input's grid) stand in for its run (Isis issue #2758).
            let reused = try cropLabels.map { url -> MLXReusedRegion in
                guard let cropBundle else { throw TSError.invalid("--crop-labels needs --crop-bundle") }
                let crop = try CompactTaskConfiguration.read(from: cropBundle)
                return MLXReusedRegion(dataset: crop.dataset, labels: try LabelVolume(
                    dimensions: source.dimensions, affine: source.affine, labels: crop.labelNames,
                    storage: .uint8([UInt8](try Data(contentsOf: url)))), source: url.lastPathComponent)
            }
            let bundleOf: @Sendable (Int) throws -> URL = { [bundlesRoot] dataset in
                if let url = datasets[dataset] { return url }
                guard let bundlesRoot else { throw TSError.invalid("No bundle for dataset \(dataset)") }
                return bundlesRoot.appendingPathComponent("\(dataset)-\(configuration.dtype)", isDirectory: true)
            }
            // What the app's panel compares with the free memory (Isis issue #2761).
            presetReport["estimatedAdmissionBytes"] = try MLXPresetPipeline.estimatedAdmissionBytes(
                dimensionsXYZ: source.dimensions.xyz, spacingXYZ: source.affine.spacing, task: task,
                profile: profile ?? .standard, catalog: TaskCatalog.bundled(), bundle: bundleOf,
                reusedRegionDataset: reused?.dataset, roiSubset: roiSubset, smallBlobCubicMillimeters: smallBlobs,
                options: options)
            let outcome = try await MLXPresetPipeline.shared.run(
                source: source, task: task, profile: profile ?? .standard, catalog: TaskCatalog.bundled(),
                bundle: bundleOf, reusedRegion: reused, roiSubset: roiSubset, smallBlobCubicMillimeters: smallBlobs,
                cancellation: CancellationToken(), options: options,
                step: { clock.step(); print("model=\($0.index + 1)/\($0.count) \($0.purpose) \($0.task) region=\($0.reusedRegionSource ?? "run")") },
                stage: { clock.stage($0); print("stage=\($0.rawValue)") },
                progress: { clock.block($0, of: $1); print("patch=\($0)/\($1)") })
            switch outcome {
            case let .segmented(labels, crop):
                result = labels
                presetReport.merge(["task": task, "roiSubset": roiSubset?.sorted() as Any, "cropLowerXYZ": crop?.lower as Any,
                                    "cropUpperXYZ": crop?.upper as Any]) { _, new in new }
            case let .regionNotFound(region):
                result = try LabelVolume(dimensions: source.dimensions, affine: source.affine,
                                         labels: configuration.labelNames,
                                         storage: .uint8([UInt8](repeating: 0, count: source.dimensions.count)))
                presetReport.merge(["task": task, "regionNotFound": region]) { _, new in new }
            }
        } else {
            result = try await MLXVolumePipeline.shared.run(source: source, bundleURL: bundle,
                cancellation: CancellationToken(), options: options,
                stage: { clock.stage($0); print("stage=\($0.rawValue)") },
                progress: { clock.block($0, of: $1); print("patch=\($0)/\($1)") })
        }
        let seconds = Date().timeIntervalSince(started)
        let after = MLXProcessMemory.current()
        let filename: String
        let bytes: Data
        switch result.storage {
        case .uint8(let values): filename = "labels.u8"; bytes = Data(values)
        case .uint16(let values): filename = "labels.u16"; bytes = values.withUnsafeBytes { Data($0) }
        }
        try bytes.write(to: output.appendingPathComponent(filename), options: .atomic)
        let memory = await MLXVolumePipeline.shared.memoryMetrics()
        let report: [String: Any] = ["format": "ts-mlx-volume-result-v1", "shapeXYZ": result.dimensions.xyz,
            "patchSizeDHW": resolvedPatch, "channelsPerGroup": options.channelsPerGroup,
            "peakMLXBytes": memory.peakBytes, "activeMLXBytesAfterRun": memory.activeBytes,
            "cacheMLXBytesAfterRun": memory.cacheBytes,
            "accumulation": "referenceFloat16",
            "networkPrecision": configuration.dtype == "float16" ? "fp16" : "fp32",
            "weightsSHA256": configuration.weightsSHA256,
            "layout": "x-fastest", "affineRAS": result.affine.values, "file": filename,
            "seconds": seconds, "labelBytes": result.payloadByteCount,
            "preset": presetReport, "blocks": clock.report(),
            // The ledger peak includes reading the NIfTI; the run's own peak is above `footprintBeforeRunBytes`
            // only when `peakFootprintAfterRunBytes` exceeds `peakFootprintBeforeRunBytes`.
            "footprintBeforeRunBytes": before?.footprintBytes as Any,
            "peakFootprintBeforeRunBytes": before?.peakFootprintBytes as Any,
            "peakFootprintAfterRunBytes": after?.peakFootprintBytes as Any]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            .write(to: output.appendingPathComponent("result.json"), options: .atomic)
    }
}
