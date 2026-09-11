import XCTest
@testable import TotalSegmentatorCore

final class CompactPreprocessingTests: XCTestCase {
    func testLinearOuterResamplingMatchesExistingSplineReference() throws {
        let dimensions = try VolumeDimensions([5, 4, 3])
        let values = (0..<dimensions.count).map { Float(sin(Double($0)) * 200 - 100) }
        let source = try FloatVolume(dimensions: dimensions, affine: .identity, samples: values)
        let target = try VolumeDimensions([3, 2, 2])
        let actual = try CompactPreprocessing.linearResample(source.view, dimensions: target)
        let tensor = try Tensor(shape: dimensions.dhw, values: values.map(Double.init))
        let expected = try Resampling.resize(tensor, shape: target.dhw, order: 1)
        for (a, e) in zip(actual, expected.values) { XCTAssertEqual(a, Float(e), accuracy: 0.00003) }
    }

    func testPrepareUsesCropCTNormalizationAndPreservesGeometry() throws {
        let planJSON = """
        {"spacing":[3,3,3],"transpose_forward":[0,1,2],"patch_size":[16,16,16],
        "normalizations":[{"scheme":"CTNormalization","use_mask":false,"mean":0,"std":10,"lower":-100,"upper":100}],
        "data_resampling":{"order":3,"order_z":0,"separate_z":"auto","anisotropy_threshold":3},
        "logits_resampling":{"order":1,"order_z":0,"separate_z":"auto","anisotropy_threshold":3},
        "mirror_axes":[],"step_fraction":0.5,"gaussian":true}
        """
        let plan = try JSONDecoder().decode(PreprocessingPlan.self, from: Data(planJSON.utf8))
        let affine = try Affine([3,0,0,10, 0,3,0,20, 0,0,3,30, 0,0,0,1])
        let image = try FloatVolume(dimensions: VolumeDimensions([3,1,1]), affine: affine, samples: [0,50,0])
        let prepared = try CompactPreprocessing.prepare(image.view, plan: plan, outerSpacing: [3,3,3],
                                                        outerOrder: 1, outerInt32: true)
        XCTAssertEqual(prepared.image.samples, [5])
        XCTAssertEqual(prepared.cropOriginXYZ, [1,0,0])
        XCTAssertEqual(prepared.image.affine.transform([0,0,0]), [13,20,30])
        XCTAssertEqual(prepared.originalDimensions.xyz, [3,1,1])
        XCTAssertThrowsError(try CompactPreprocessing.prepare(image.view, plan: plan, outerSpacing: [3,3,3],
                                                               outerOrder: 3, outerInt32: true))
    }
}
