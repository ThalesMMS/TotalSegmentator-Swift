//
//  CompactDirectSamplesTests.swift
//  CompactPipelineTests
//
//  The viewer hands stored scalars to preprocessing; results must match the closure view that reads
//  the same modality values one voxel at a time.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import XCTest
@testable import TotalSegmentatorCore

/// The viewer hands stored scalars to preprocessing; results must match the
/// closure view that reads the same modality values one voxel at a time.
final class CompactDirectSamplesTests: XCTestCase {
    private let dimensions = try! VolumeDimensions([7, 5, 6])
    // Permuted and flipped axes, so the canonical tables are not the identity.
    private let affine = try! Affine([0, -2, 0, 20, 3, 0, 0, 10, 0, 0, -4, 30, 0, 0, 0, 1])
    private let slopes = (0..<6).map { $0.isMultiple(of: 2) ? 1.0 : 2.5 }
    private let intercepts = (0..<6).map { -1024.0 + Double($0) * 7.25 }

    private func views(_ format: ScalarSampleBuffer.Format) throws -> (direct: ScalarVolumeView, closure: ScalarVolumeView) {
        let stored = (0..<dimensions.count).map { Double(($0 * 37) % 1500) - 300 }
        let data: Data
        switch format {
        case .int16: data = stored.map { Int16($0) }.withUnsafeBytes { Data($0) }
        case .uint16: data = stored.map { UInt16($0 + 300) }.withUnsafeBytes { Data($0) }
        case .float32: data = stored.map { Float($0) + 0.25 }.withUnsafeBytes { Data($0) }
        case .float64: data = stored.map { $0 + 0.125 }.withUnsafeBytes { Data($0) }
        }
        let samples = ScalarSampleBuffer(data: data, format: format, slopes: slopes, intercepts: intercepts)
        let direct = try ScalarVolumeView(dimensions: dimensions, affine: affine, samples: samples)
        let closure = try ScalarVolumeView(dimensions: dimensions, affine: affine) { [dimensions] x, y, z in
            samples.value(offset: dimensions.index(x: x, y: y, z: z), plane: z)
        }
        return (direct, closure)
    }

    func test_directSamples_matchClosureThroughCanonicalResampleAndPrepare() throws {
        let planJSON = """
        {"spacing":[3,3,3],"transpose_forward":[0,1,2],"patch_size":[16,16,16],
        "normalizations":[{"scheme":"CTNormalization","use_mask":false,"mean":20,"std":90,"lower":-500,"upper":900}],
        "data_resampling":{"order":3,"order_z":0,"separate_z":"auto","anisotropy_threshold":3},
        "logits_resampling":{"order":1,"order_z":0,"separate_z":"auto","anisotropy_threshold":3},
        "mirror_axes":[],"step_fraction":0.5,"gaussian":true}
        """
        let plan = try JSONDecoder().decode(PreprocessingPlan.self, from: Data(planJSON.utf8))
        for format in [ScalarSampleBuffer.Format.int16, .uint16, .float32, .float64] {
            let (direct, closure) = try views(format)
            let canonicalDirect = try direct.canonical(), canonicalClosure = try closure.canonical()
            XCTAssertNotNil(canonicalDirect.direct)
            XCTAssertEqual(canonicalDirect.dimensions, canonicalClosure.dimensions)
            for z in 0..<canonicalDirect.dimensions.depth {
                for y in 0..<canonicalDirect.dimensions.height {
                    for x in 0..<canonicalDirect.dimensions.width {
                        XCTAssertEqual(canonicalDirect[x, y, z], canonicalClosure[x, y, z])
                    }
                }
            }
            for target in [[4, 9, 3], [5, 7, 6], [1, 2, 11]] {
                for int32Output in [false, true] {
                    let dimensions = try VolumeDimensions(target)
                    XCTAssertEqual(
                        try CompactPreprocessing.linearResample(canonicalDirect, dimensions: dimensions, int32Output: int32Output),
                        try CompactPreprocessing.linearResample(canonicalClosure, dimensions: dimensions, int32Output: int32Output),
                        "\(format) \(target) int32=\(int32Output)")
                }
            }
            let preparedDirect = try CompactPreprocessing.prepare(direct, plan: plan, outerSpacing: [3, 3, 3])
            let preparedClosure = try CompactPreprocessing.prepare(closure, plan: plan, outerSpacing: [3, 3, 3])
            XCTAssertEqual(preparedDirect.image.samples, preparedClosure.image.samples, "\(format)")
            XCTAssertEqual(preparedDirect.cropOriginXYZ, preparedClosure.cropOriginXYZ)
        }
    }

    /// A NIfTI volume (Z fastest) copied into a stored buffer prepares exactly as the closure that reads it in place,
    /// as Float32 when its values are integers and as Float64 when one of them is not a Float32.
    func test_niftiVolumeBuffer_matchesClosureView() throws {
        let planJSON = """
        {"spacing":[3,3,3],"transpose_forward":[2,0,1],"patch_size":[16,16,16],
        "normalizations":[{"scheme":"CTNormalization","use_mask":false,"mean":20,"std":90,"lower":-500,"upper":900}],
        "data_resampling":{"order":3,"order_z":0,"separate_z":"auto","anisotropy_threshold":3},
        "logits_resampling":{"order":1,"order_z":0,"separate_z":"auto","anisotropy_threshold":3},
        "mirror_axes":[],"step_fraction":0.5,"gaussian":true}
        """
        let plan = try JSONDecoder().decode(PreprocessingPlan.self, from: Data(planJSON.utf8))
        let integers = (0..<dimensions.count).map { Double(($0 * 37) % 1500) - 1024 }
        let fractions = integers.map { $0 + 0.1 }
        for (values, format) in [(integers, ScalarSampleBuffer.Format.float32), (fractions, .float64)] {
            let volume = Volume(data: try Tensor(shape: dimensions.xyz, values: values), affine: affine)
            let direct = try ScalarVolumeView(volume)
            let closure = try ScalarVolumeView(dimensions: dimensions, affine: affine) { [dimensions] x, y, z in
                values[(x * dimensions.height + y) * dimensions.depth + z]
            }
            XCTAssertEqual(direct.direct?.samples.format, format)
            XCTAssertEqual(direct.dimensions, closure.dimensions)
            for z in 0..<dimensions.depth {
                for y in 0..<dimensions.height {
                    for x in 0..<dimensions.width { XCTAssertEqual(direct[x, y, z], closure[x, y, z]) }
                }
            }
            for outerSpacing in [[3.0, 3, 3], [1.5, 2, 2.5]] {
                let preparedDirect = try CompactPreprocessing.prepare(direct, plan: plan, outerSpacing: outerSpacing)
                let preparedClosure = try CompactPreprocessing.prepare(closure, plan: plan, outerSpacing: outerSpacing)
                XCTAssertEqual(preparedDirect.image.samples, preparedClosure.image.samples, "\(format) \(outerSpacing)")
                XCTAssertEqual(preparedDirect.image.dimensions, preparedClosure.image.dimensions)
                XCTAssertEqual(preparedDirect.cropOriginXYZ, preparedClosure.cropOriginXYZ)
            }
        }
        XCTAssertThrowsError(try ScalarVolumeView(Volume(data: Tensor(shape: [4, 4], values: .init(repeating: 0, count: 16)))))
    }

    func test_directSamples_rejectNonfiniteValuesAndMismatchedBuffers() throws {
        var stored = [Float](repeating: 1, count: dimensions.count)
        stored[17] = .nan
        let samples = ScalarSampleBuffer(data: stored.withUnsafeBytes { Data($0) }, format: .float32,
                                         slopes: slopes, intercepts: intercepts)
        let view = try ScalarVolumeView(dimensions: dimensions, affine: .identity, samples: samples)
        XCTAssertThrowsError(try CompactPreprocessing.linearResample(view, dimensions: VolumeDimensions([7, 5, 6])))
        XCTAssertThrowsError(try ScalarVolumeView(dimensions: dimensions, affine: .identity, samples: ScalarSampleBuffer(
            data: Data(count: 4), format: .int16, slopes: slopes, intercepts: intercepts)))
        XCTAssertThrowsError(try ScalarVolumeView(dimensions: dimensions, affine: .identity, samples: ScalarSampleBuffer(
            data: samples.data, format: .float32, slopes: [1], intercepts: [0])))
    }
}
