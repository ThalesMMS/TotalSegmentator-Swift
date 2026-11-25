//
//  MLXPresetPipelineTests.swift
//  TotalSegmentatorMLXPipelineTests
//
//  The preset orchestrator with small synthetic models and no weights (IsiX issues #2757, #2759 and
//  #2760).
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import TotalSegmentatorCore
@testable import TotalSegmentatorMLXPipeline
import XCTest

/// The preset orchestrator with small synthetic models and no weights (Isis issues #2757, #2759 and #2760).
final class MLXPresetPipelineTests: XCTestCase {
    /// The models a run called, in order: bundle dataset and input dimensions.
    private actor Calls {
        private(set) var models: [(dataset: Int, dimensions: [Int], origin: [Double])] = []
        func record(_ url: URL, _ source: ScalarVolumeView) {
            models.append((Int(url.lastPathComponent)!, source.dimensions.xyz, source.affine.transform([0, 0, 0])))
        }
    }

    private enum Failure: Error { case unexpected }

    private static let catalog = try! TaskCatalog.bundled()
    private let catalog = MLXPresetPipelineTests.catalog
    // 5 mm voxels: the 20 mm margin is 4 voxels.
    private let source = try! ScalarVolumeView(dimensions: VolumeDimensions([40, 30, 20]),
                                               affine: Affine([5, 0, 0, 100, 0, 5, 0, 200, 0, 0, 5, 300, 0, 0, 0, 1])) {
        _, _, _ in 0
    }

    private static func bundle(_ dataset: Int) throws -> URL { URL(fileURLWithPath: "/bundles/\(dataset)") }

    /// A crop model output with the upper left lobe (10) and the lower right lobe (14) at `lungs`.
    private static func organs(_ source: ScalarVolumeView, lungs: [[Int]]) throws -> LabelVolume {
        var values = [UInt8](repeating: 0, count: source.dimensions.count)
        for (index, voxel) in lungs.enumerated() {
            values[source.dimensions.index(x: voxel[0], y: voxel[1], z: voxel[2])] = index == 0 ? 10 : 14
        }
        let names = Self.catalog.record("total")!.labels
        return try LabelVolume(dimensions: source.dimensions, affine: source.affine, labels: names,
                               storage: .uint8(values))
    }

    private static func filled(_ source: ScalarVolumeView) throws -> LabelVolume {
        try LabelVolume(dimensions: source.dimensions, affine: source.affine, labels: [1: "pleural_effusion"],
                        storage: .uint8([UInt8](repeating: 1, count: source.dimensions.count)))
    }

    func test_croppingTask_runsTheCropModelThenTheTaskOnTheGrownBoxAndPastesItBack() async throws {
        let calls = Calls()
        let steps = LockedSteps()
        let result = try await MLXPresetPipeline().run(
            source: source, task: "pleural_pericard_effusion", profile: .standard, catalog: catalog, bundle: Self.bundle,
            cancellation: CancellationToken(), step: { steps.append($0) }, stage: { _ in }, progress: { _, _ in }
        ) { source, url, _, _ in
            await calls.record(url, source)
            return url.lastPathComponent == "297"
                ? try Self.organs(source, lungs: [[20, 15, 10], [22, 16, 12]]).onItsGrid : try Self.filled(source).onItsGrid
        }
        let models = await calls.models
        XCTAssertEqual(models.map(\.dataset), [297, 315])
        XCTAssertEqual(models[0].dimensions, [40, 30, 20])
        // Box [16, 11, 6] ..< [27, 21, 17]; the task model sees it with its origin moved.
        XCTAssertEqual(models[1].dimensions, [11, 10, 11])
        XCTAssertEqual(models[1].origin, [180, 255, 330])
        XCTAssertEqual(steps.values.map(\.purpose), [.locatingRegion, .segmenting])
        XCTAssertEqual(steps.values.map(\.task), ["total", "pleural_pericard_effusion"])
        guard case let .segmented(labels, crop) = result else { return XCTFail("Expected labels") }
        XCTAssertEqual(crop, try CompactCrop(lower: [16, 11, 6], upper: [27, 21, 17]))
        XCTAssertEqual(labels.dimensions.xyz, [40, 30, 20])
        XCTAssertEqual(labels.affine.values, source.affine.values)
        let dimensions = labels.dimensions
        XCTAssertEqual(labels.label(at: dimensions.index(x: 16, y: 11, z: 6)), 1)
        XCTAssertEqual(labels.label(at: dimensions.index(x: 26, y: 20, z: 16)), 1)
        XCTAssertEqual(labels.label(at: dimensions.index(x: 15, y: 11, z: 6)), 0)
        XCTAssertEqual(labels.label(at: dimensions.index(x: 26, y: 20, z: 17)), 0)
        XCTAssertEqual((0..<dimensions.count).filter { labels.label(at: $0) == 1 }.count, 11 * 10 * 11)
    }

    func test_reusedRegion_replacesTheCropModelWithTheSameResult() async throws {
        // Issue #2758: a saved result of the crop model gives the same box and labels without running it.
        let lungs = [[20, 15, 10], [22, 16, 12]]
        let ran = try await MLXPresetPipeline().run(
            source: source, task: "pleural_pericard_effusion", profile: .standard, catalog: catalog,
            bundle: Self.bundle, cancellation: CancellationToken(), step: { _ in }, stage: { _ in }, progress: { _, _ in }
        ) { source, url, _, _ in
            url.lastPathComponent == "297" ? try Self.organs(source, lungs: lungs).onItsGrid : try Self.filled(source).onItsGrid
        }
        let calls = Calls()
        let steps = LockedSteps()
        let reused = try await MLXPresetPipeline().run(
            source: source, task: "pleural_pericard_effusion", profile: .standard, catalog: catalog,
            bundle: Self.bundle,
            reusedRegion: MLXReusedRegion(dataset: 297, labels: try Self.organs(source, lungs: lungs), source: "SEG 1.2.3"),
            cancellation: CancellationToken(), step: { steps.append($0) }, stage: { _ in }, progress: { _, _ in }
        ) { source, url, _, _ in
            await calls.record(url, source)
            return try Self.filled(source).onItsGrid
        }
        let models = await calls.models
        XCTAssertEqual(models.map(\.dataset), [315], "the crop model's weights are never loaded")
        XCTAssertEqual(steps.values, [MLXPresetStep(index: 0, count: 1, purpose: .segmenting,
                                                    task: "pleural_pericard_effusion", reusedRegionSource: "SEG 1.2.3")])
        guard case let .segmented(first, firstCrop) = ran, case let .segmented(second, secondCrop) = reused else {
            return XCTFail("Expected labels")
        }
        XCTAssertEqual(firstCrop, secondCrop)
        XCTAssertEqual((0..<first.dimensions.count).map(first.label(at:)),
                       (0..<second.dimensions.count).map(second.label(at:)))
        // A result of another dataset or grid is not the crop model's, so the crop model runs.
        let other = Calls()
        _ = try await MLXPresetPipeline().run(
            source: source, task: "pleural_pericard_effusion", profile: .standard, catalog: catalog,
            bundle: Self.bundle,
            reusedRegion: MLXReusedRegion(dataset: 298, labels: try Self.organs(source, lungs: lungs), source: "SEG 4.5"),
            cancellation: CancellationToken(), step: { _ in }, stage: { _ in }, progress: { _, _ in }
        ) { source, url, _, _ in
            await other.record(url, source)
            return url.lastPathComponent == "297" ? try Self.organs(source, lungs: lungs).onItsGrid : try Self.filled(source).onItsGrid
        }
        let otherModels = await other.models
        XCTAssertEqual(otherModels.map(\.dataset), [297, 315])
    }

    func test_emptyRegion_endsWithoutRunningTheTaskModel() async throws {
        let calls = Calls()
        let result = try await MLXPresetPipeline().run(
            source: source, task: "pleural_pericard_effusion", profile: .standard, catalog: catalog, bundle: Self.bundle,
            cancellation: CancellationToken(), step: { _ in }, stage: { _ in }, progress: { _, _ in }
        ) { source, url, _, _ in
            await calls.record(url, source)
            return try Self.organs(source, lungs: []).onItsGrid
        }
        let models = await calls.models
        XCTAssertEqual(models.map(\.dataset), [297])
        guard case let .regionNotFound(region) = result else { return XCTFail("Expected an empty region") }
        XCTAssertEqual(region.count, 5)
    }

    func test_cancellationDuringTheCropModel_neverRunsTheTaskModel() async throws {
        let calls = Calls()
        let token = CancellationToken()
        do {
            _ = try await MLXPresetPipeline().run(
                source: source, task: "pleural_pericard_effusion", profile: .standard, catalog: catalog,
                bundle: Self.bundle, cancellation: token, step: { _ in }, stage: { _ in }, progress: { _, _ in }
            ) { source, url, _, _ in
                await calls.record(url, source)
                // The volume pipeline checks the token between blocks.
                token.cancel()
                try token.check()
                throw Failure.unexpected
            }
            XCTFail("A cancelled crop model must end the run")
        } catch TSError.cancelled {}
        let models = await calls.models
        XCTAssertEqual(models.map(\.dataset), [297])
    }

    func test_cancellationBetweenModels_neverRunsTheTaskModel() async throws {
        let calls = Calls()
        let token = CancellationToken()
        do {
            _ = try await MLXPresetPipeline().run(
                source: source, task: "pleural_pericard_effusion", profile: .standard, catalog: catalog,
                bundle: Self.bundle, cancellation: token, step: { _ in }, stage: { _ in }, progress: { _, _ in }
            ) { source, url, _, _ in
                await calls.record(url, source)
                token.cancel()
                return try Self.organs(source, lungs: [[20, 15, 10], [22, 16, 12]]).onItsGrid
            }
            XCTFail("Cancellation after the crop model must end the run")
        } catch TSError.cancelled {}
        let models = await calls.models
        XCTAssertEqual(models.map(\.dataset), [297])
    }

    func test_memoryRefusedBeforeTheTaskModel_endsTheRunAndFreesThePipeline() async throws {
        let pipeline = MLXPresetPipeline()
        do {
            _ = try await pipeline.run(
                source: source, task: "pleural_pericard_effusion", profile: .standard, catalog: catalog,
                bundle: Self.bundle, cancellation: CancellationToken(), step: { _ in }, stage: { _ in }, progress: { _, _ in }
            ) { source, url, _, _ in
                // The volume pipeline admits each model before loading its weights.
                guard url.lastPathComponent == "297" else {
                    throw MLXVolumePipelineError.insufficientMemory(requiredBytes: 2_000_000_000,
                                                                    availableBytes: 1_000_000_000)
                }
                return try Self.organs(source, lungs: [[20, 15, 10], [22, 16, 12]]).onItsGrid
            }
            XCTFail("A refused admission must end the run")
        } catch MLXVolumePipelineError.insufficientMemory {}
        // The next run is accepted.
        let result = try await pipeline.run(
            source: source, task: "total", profile: .fast, catalog: catalog, bundle: Self.bundle,
            cancellation: CancellationToken(), step: { _ in }, stage: { _ in }, progress: { _, _ in }
        ) { source, _, _, _ in try Self.filled(source).onItsGrid }
        guard case .segmented = result else { return XCTFail("Expected labels") }
    }

    func test_taskWithoutCrop_runsOneModelOnTheWholeVolume() async throws {
        let calls = Calls()
        let steps = LockedSteps()
        _ = try await MLXPresetPipeline().run(
            source: source, task: "total", profile: .fast, catalog: catalog, bundle: Self.bundle,
            cancellation: CancellationToken(), step: { steps.append($0) }, stage: { _ in }, progress: { _, _ in }
        ) { source, url, _, _ in
            await calls.record(url, source)
            return try Self.filled(source).onItsGrid
        }
        let models = await calls.models
        XCTAssertEqual(models.map(\.dataset), [297])
        XCTAssertEqual(steps.values, [MLXPresetStep(index: 0, count: 1, purpose: .segmenting, task: "total")])
    }

    /// One voxel per entry, at the given local label, on `source`'s grid.
    private static func labels(_ source: ScalarVolumeView, _ voxels: [[Int]: UInt8], names: [Int: String]) throws
        -> LabelVolume {
        var values = [UInt8](repeating: 0, count: source.dimensions.count)
        for (voxel, label) in voxels { values[source.dimensions.index(x: voxel[0], y: voxel[1], z: voxel[2])] = label }
        return try LabelVolume(dimensions: source.dimensions, affine: source.affine, labels: names,
                               storage: .uint8(values))
    }

    func test_parts_mapTheirLabelsAndLaterPartsOverwrite() async throws {
        // Issue #2759: total standard runs parts 291-295 on the same grid.
        let calls = Calls()
        let steps = LockedSteps()
        let result = try await MLXPresetPipeline().run(
            source: source, task: "total", profile: .standard, catalog: catalog, bundle: Self.bundle,
            cancellation: CancellationToken(), step: { steps.append($0) }, stage: { _ in }, progress: { _, _ in }
        ) { source, url, _, _ in
            await calls.record(url, source)
            let names = (1...200).reduce(into: [Int: String]()) { $0[$1] = "local \($1)" }
            switch url.lastPathComponent {
            // Organs: spleen (1) and liver (5).
            case "291": return try Self.labels(source, [[1, 1, 1]: 1, [2, 2, 2]: 5], names: names).onItsGrid
            // Vertebrae: sacrum (1) over the liver voxel, and a local label the part map lacks.
            case "292": return try Self.labels(source, [[2, 2, 2]: 1, [3, 3, 3]: 200], names: names).onItsGrid
            default: return try Self.labels(source, [:], names: names).onItsGrid
            }
        }
        let models = await calls.models
        XCTAssertEqual(models.map(\.dataset), [291, 292, 293, 294, 295])
        XCTAssertEqual(steps.values.map(\.index), [0, 1, 2, 3, 4])
        XCTAssertTrue(steps.values.allSatisfy { $0.count == 5 && $0.purpose == .segmenting && $0.task == "total" })
        guard case let .segmented(labels, crop) = result else { return XCTFail("Expected labels") }
        XCTAssertNil(crop)
        let dimensions = labels.dimensions
        XCTAssertEqual(labels.label(at: dimensions.index(x: 1, y: 1, z: 1)), 1, "spleen")
        XCTAssertEqual(labels.label(at: dimensions.index(x: 2, y: 2, z: 2)), 25, "the later sacrum overwrites the liver")
        XCTAssertEqual(labels.label(at: dimensions.index(x: 3, y: 3, z: 3)), 0, "an unmapped local label is dropped")
        XCTAssertEqual(labels.labels[25], "sacrum")
        XCTAssertEqual(labels.labels.count, catalog.record("total")!.labels.count)
    }

    func test_roiSubset_cropsByTheFastModelRunsOnlyThePertinentPartsAndKeepsOnlyTheSubset() async throws {
        // TotalSegmentator-Swift #18, `--roi_subset` upstream: spleen is in part 291 (organs), sacrum in 292.
        let calls = Calls()
        let steps = LockedSteps()
        let names = (1...200).reduce(into: [Int: String]()) { $0[$1] = "local \($1)" }
        let result = try await MLXPresetPipeline().run(
            source: source, task: "total", profile: .standard, catalog: catalog, bundle: Self.bundle,
            roiSubset: ["spleen", "sacrum"],
            cancellation: CancellationToken(), step: { steps.append($0) }, stage: { _ in }, progress: { _, _ in }
        ) { source, url, _, _ in
            await calls.record(url, source)
            switch url.lastPathComponent {
            case "297":
                return try Self.labels(source, [[10, 10, 10]: 1, [12, 12, 12]: 25],
                                       names: Self.catalog.record("total")!.labels).onItsGrid
            // Spleen (1) and liver (5) on the box's grid, which starts at [6, 6, 6].
            case "291": return try Self.labels(source, [[4, 4, 4]: 1, [5, 5, 5]: 5], names: names).onItsGrid
            case "292": return try Self.labels(source, [[6, 6, 6]: 1], names: names).onItsGrid
            default: throw Failure.unexpected
            }
        }
        let models = await calls.models
        XCTAssertEqual(models.map(\.dataset), [297, 291, 292], "only the parts that predict the subset run")
        XCTAssertEqual(models[1].dimensions, [11, 11, 11])
        XCTAssertEqual(steps.values.map(\.purpose), [.locatingRegion, .segmenting, .segmenting])
        XCTAssertTrue(steps.values.allSatisfy { $0.count == 3 })
        guard case let .segmented(labels, crop) = result else { return XCTFail("Expected labels") }
        XCTAssertEqual(crop, try CompactCrop(lower: [6, 6, 6], upper: [17, 17, 17]))
        let dimensions = labels.dimensions
        XCTAssertEqual(labels.label(at: dimensions.index(x: 10, y: 10, z: 10)), 1, "spleen")
        XCTAssertEqual(labels.label(at: dimensions.index(x: 12, y: 12, z: 12)), 25, "sacrum")
        XCTAssertEqual(labels.label(at: dimensions.index(x: 11, y: 11, z: 11)), 0, "liver is outside the subset")
        XCTAssertEqual(labels.labels, [1: "spleen", 25: "sacrum"])
    }

    func test_roiSubset_refusesUnknownStructuresAndOtherTasks() async throws {
        for (task, subset) in [("total", Set(["not_a_structure"])), ("pleural_pericard_effusion", ["pleural_effusion"])] {
            do {
                _ = try await MLXPresetPipeline().run(
                    source: source, task: task, profile: .standard, catalog: catalog, bundle: Self.bundle,
                    roiSubset: subset, cancellation: CancellationToken(), step: { _ in }, stage: { _ in },
                    progress: { _, _ in }) { _, _, _, _ in throw Failure.unexpected }
                XCTFail("\(task) with \(subset) must be refused")
            } catch is Failure {
                XCTFail("\(task) ran a model")
            } catch {}
        }
    }

    func test_body_keepsTheLargestTrunkAndDropsSmallExtremitiesOnTheWorkingGrid() async throws {
        // Issue #2760: the rules run on the model's 10 mm grid (1000 mm³ a voxel), before the labels are restored.
        let working = try VolumeDimensions([20, 15, 10])
        var values = [UInt8](repeating: 0, count: working.count)
        func fill(_ label: UInt8, _ lower: [Int], _ upper: [Int]) {
            for z in lower[2]..<upper[2] { for y in lower[1]..<upper[1] { for x in lower[0]..<upper[0] {
                values[working.index(x: x, y: y, z: z)] = label
            } } }
        }
        fill(1, [0, 0, 0], [1, 1, 1])        // a small trunk blob, dropped
        fill(1, [4, 4, 4], [6, 6, 6])        // the largest trunk blob, kept
        fill(2, [10, 0, 0], [15, 2, 4])      // 40 000 mm³ of extremity, dropped
        fill(2, [10, 5, 0], [15, 8, 4])      // 60 000 mm³, kept
        let names = catalog.record("body")!.labels
        let grid = try CompactWorkingLabels(
            labels: LabelVolume(dimensions: working, affine: Affine([10, 0, 0, 0, 0, 10, 0, 0, 0, 0, 10, 0, 0, 0, 0, 1]),
                                labels: names, storage: .uint8(values)),
            originalDimensions: source.dimensions, originalAffine: source.affine, canonicalDimensions: source.dimensions)
        let result = try await MLXPresetPipeline().run(
            source: source, task: "body", profile: .standard, catalog: catalog, bundle: Self.bundle,
            cancellation: CancellationToken(), step: { _ in }, stage: { _ in }, progress: { _, _ in }
        ) { _, _, _, _ in grid }
        guard case let .segmented(labels, _) = result else { return XCTFail("Expected labels") }
        values = [UInt8](repeating: 0, count: working.count)
        fill(1, [4, 4, 4], [6, 6, 6])
        fill(2, [10, 5, 0], [15, 8, 4])
        var expected = grid
        expected.labels = try LabelVolume(dimensions: working, affine: grid.labels.affine, labels: names,
                                          storage: .uint8(values))
        let restored = try expected.restored()
        XCTAssertEqual((0..<labels.dimensions.count).map(labels.label(at:)),
                       (0..<restored.dimensions.count).map(restored.label(at:)))
    }

    func test_smallBlobOption_removesComponentsOfAtMostTheVolumeFromEveryLabel() async throws {
        // 125 mm³ voxels: one voxel of spleen is at most 200 mm³, two of a kidney are not.
        let organs = try Self.labels(source, [[1, 1, 1]: 1, [5, 5, 5]: 2, [5, 5, 6]: 2],
                                     names: catalog.record("total")!.labels)
        for (option, spleen) in [(nil, 1), (200.0, 0)] as [(Double?, Int)] {
            let result = try await MLXPresetPipeline().run(
                source: source, task: "total", profile: .fast, catalog: catalog, bundle: Self.bundle,
                smallBlobCubicMillimeters: option, cancellation: CancellationToken(), step: { _ in }, stage: { _ in },
                progress: { _, _ in }
            ) { _, _, _, _ in organs.onItsGrid }
            guard case let .segmented(labels, _) = result else { return XCTFail("Expected labels") }
            let dimensions = labels.dimensions
            XCTAssertEqual(labels.label(at: dimensions.index(x: 1, y: 1, z: 1)), spleen)
            XCTAssertEqual(labels.label(at: dimensions.index(x: 5, y: 5, z: 6)), 2)
        }
    }

    func test_vertebraeRefined_boundsTheVertebraeByTheBodyModelOnTheWholeVolume() async throws {
        // At 5 mm neither dilation reaches a neighbor; the body model keeps the vertebra on its body only.
        let calls = Calls()
        let steps = LockedSteps()
        let vertebrae = catalog.record("vertebrae_pp_refined")!.labels
        let result = try await MLXPresetPipeline().run(
            source: source, task: "vertebrae_pp_refined", profile: .standard, catalog: catalog, bundle: Self.bundle,
            cancellation: CancellationToken(), step: { steps.append($0) }, stage: { _ in }, progress: { _, _ in }
        ) { source, url, _, _ in
            await calls.record(url, source)
            if url.lastPathComponent == "803" {
                return try Self.labels(source, [[3, 3, 3]: 20, [3, 3, 9]: 21], names: vertebrae).onItsGrid
            }
            return try Self.labels(source, [[3, 3, 3]: 1, [3, 3, 9]: 2],
                                   names: [1: "vertebrae_body", 2: "intervertebral_discs"]).onItsGrid
        }
        let models = await calls.models
        XCTAssertEqual(models.map(\.dataset), [803, 305])
        XCTAssertEqual(models[1].dimensions, [40, 30, 20])
        XCTAssertEqual(steps.values, [
            MLXPresetStep(index: 0, count: 2, purpose: .segmenting, task: "vertebrae_pp_refined"),
            MLXPresetStep(index: 1, count: 2, purpose: .refining, task: "vertebrae_body"),
        ])
        guard case let .segmented(labels, _) = result else { return XCTFail("Expected labels") }
        let dimensions = labels.dimensions
        XCTAssertEqual(labels.label(at: dimensions.index(x: 3, y: 3, z: 3)), 20)
        XCTAssertEqual(labels.label(at: dimensions.index(x: 3, y: 3, z: 9)), 0, "a disc is not a vertebral body")
    }

    func test_twoStages_cropTeethByTheCraniofacialPreset() async throws {
        // Issue #2759: teeth crops by the whole craniofacial_structures preset, itself cropped by total fast.
        let calls = Calls()
        let steps = LockedSteps()
        let craniofacial = catalog.record("craniofacial_structures")!.labels
        let result = try await MLXPresetPipeline().run(
            source: source, task: "teeth", profile: .standard, catalog: catalog, bundle: Self.bundle,
            cancellation: CancellationToken(), step: { steps.append($0) }, stage: { _ in }, progress: { _, _ in }
        ) { source, url, _, _ in
            await calls.record(url, source)
            switch url.lastPathComponent {
            // The skull (91) of total fast at the centre.
            case "297": return try Self.labels(source, [[20, 15, 10]: 91], names: Self.catalog.record("total")!.labels).onItsGrid
            // Upper teeth (7) at the first voxel of the skull's box.
            case "115": return try Self.labels(source, [[0, 0, 0]: 7], names: craniofacial).onItsGrid
            default: return try Self.filled(source).onItsGrid
            }
        }
        let models = await calls.models
        XCTAssertEqual(models.map(\.dataset), [297, 115, 113])
        // The skull box starts at [16, 11, 6]; the teeth voxel there grows by int(10 / 5) = 2 voxels each way.
        XCTAssertEqual(models[1].dimensions, [9, 9, 9])
        XCTAssertEqual(models[2].dimensions, [5, 5, 5])
        XCTAssertEqual(models[2].origin, [170, 245, 320])
        XCTAssertEqual(steps.values.map(\.task), ["total", "craniofacial_structures", "teeth"])
        XCTAssertEqual(steps.values.map(\.purpose), [.locatingRegion, .segmenting, .segmenting])
        XCTAssertTrue(steps.values.allSatisfy { $0.count == 3 })
        guard case let .segmented(labels, crop) = result else { return XCTFail("Expected labels") }
        XCTAssertEqual(crop, try CompactCrop(lower: [14, 9, 4], upper: [19, 14, 9]))
        XCTAssertEqual(labels.dimensions.xyz, [40, 30, 20])
        XCTAssertEqual((0..<labels.dimensions.count).filter { labels.label(at: $0) == 1 }.count, 125)
    }
}

private extension LabelVolume {
    /// Labels whose working grid is the source's own grid.
    var onItsGrid: CompactWorkingLabels {
        CompactWorkingLabels(labels: self, originalDimensions: dimensions, originalAffine: affine,
                             canonicalDimensions: dimensions)
    }
}

/// Steps reported from the pipeline's actor.
private final class LockedSteps: @unchecked Sendable {
    private let lock = NSLock()
    private var steps: [MLXPresetStep] = []
    func append(_ step: MLXPresetStep) { lock.withLock { steps.append(step) } }
    var values: [MLXPresetStep] { lock.withLock { steps } }
}
