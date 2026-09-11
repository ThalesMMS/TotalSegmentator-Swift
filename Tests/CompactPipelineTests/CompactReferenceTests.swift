import Foundation
import XCTest
@testable import TotalSegmentatorCore

final class CompactReferenceTests: XCTestCase {
    func testScipyCoefficientRoundingOccursBeforeInt32Cast() throws {
        // scipy 1.18.1 zoom(Float64[8,7,6]=11, [6/8,5/7,4/6], order=1,
        // mode="nearest").astype(Int32) rounds these two sums below 11.
        let dimensions = try VolumeDimensions([8, 7, 6])
        let source = try FloatVolume(dimensions: dimensions, affine: .identity,
                                     samples: [Float](repeating: 11, count: dimensions.count))
        let target = try VolumeDimensions([6, 5, 4])
        let actual = try CompactPreprocessing.linearResample(source.view, dimensions: target, int32Output: true)
        var expected = [Float](repeating: 11, count: target.count)
        expected[target.index(x: 2, y: 1, z: 2)] = 10
        expected[target.index(x: 2, y: 3, z: 2)] = 10
        XCTAssertEqual(actual, expected)
    }

    func testPublicPreprocessingReferences() throws {
        guard let path = ProcessInfo.processInfo.environment["TS_REFERENCE_ROOT"] else {
            throw XCTSkip("Set TS_REFERENCE_ROOT to prepared local .mlx-models references")
        }
        let root = URL(fileURLWithPath: path)
        let configuration = try CompactTaskConfiguration.read(from: root.appendingPathComponent("total-fast-fp32"))
        var results = [[String: Any]]()
        for (name, filename) in [("example_ct", "example_ct.nii.gz"), ("aorta", "aorta-example_ct.nii.gz"), ("pulmonary", "pulmonary-ct_cropped.nii.gz")] {
            let input = try NIfTI.read(root.appendingPathComponent("source/\(filename)"))
            let dimensions = try VolumeDimensions(input.data.shape)
            let source = try ScalarVolumeView(dimensions: dimensions, affine: input.affine) { x, y, z in
                input.data.values[(x * dimensions.height + y) * dimensions.depth + z]
            }
            let started = Date()
            let prepared = try configuration.prepare(source)
            let data = try Data(contentsOf: root.appendingPathComponent("preprocessing-reference/\(name)-preprocessed.f32"))
            let expected = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            XCTAssertEqual(prepared.image.samples.count, expected.count)
            var maximum: Float = 0, changed = 0
            for (actual, reference) in zip(prepared.image.samples, expected) {
                maximum = max(maximum, abs(actual - reference))
                if actual != reference { changed += 1 }
            }
            results.append(["case": name, "maximumError": maximum, "differentVoxels": changed,
                            "count": expected.count, "seconds": Date().timeIntervalSince(started)])
            XCTAssertEqual(maximum, 0, name)
            XCTAssertEqual(changed, 0, name)
        }
        let output = try JSONSerialization.data(withJSONObject: results, options: [.prettyPrinted, .sortedKeys])
        try output.write(to: root.appendingPathComponent("native-preprocessing-report.json"))
    }
}
