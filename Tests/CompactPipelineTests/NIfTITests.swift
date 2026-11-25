//
//  NIfTITests.swift
//  CompactPipelineTests
//
//  Tests NIfTI round trips, scalar types, axis ordering, voxel spacing, and oblique affine
//  metadata.
//
//  Thales Matheus Mendonça Santos — September 2026
//

@testable import TotalSegmentatorCore
import XCTest

final class NIfTITests: XCTestCase {
    /// The reader walks the F-ordered file straight into the C-ordered tensor; the writer maps each voxel on its
    /// own, so a round trip checks the order of every axis and every stored type.
    func test_roundTrip_keepsEveryVoxelInPlaceForEachTypeAndRank() throws {
        for shape in [[3, 4, 5], [2, 3, 2, 2], [7]] {
            let count = shape.reduce(1, *)
            for datatype in ["uint8", "int8", "int16", "uint16", "int32", "uint32", "float32", "float64"] {
                let signed = ["int8", "int16", "int32", "float32", "float64"].contains(datatype)
                let values = (0..<count).map { Double(signed ? $0 - count / 2 : $0) * (datatype.hasPrefix("float") ? 0.5 : 1) }
                let volume = Volume(data: try Tensor(shape: shape, values: values), affine: .identity, labels: [:])
                let decoded = try NIfTI.decode(NIfTI.encode(volume, datatype: datatype))
                XCTAssertEqual(decoded.data.shape, shape, "\(datatype) \(shape)")
                XCTAssertEqual(decoded.data.values, values, "\(datatype) \(shape)")
            }
        }
    }

    func test_firstAxis_isTheFastestInTheFile() throws {
        let tensor = try Tensor(shape: [2, 3, 1], values: [0, 1, 2, 3, 4, 5])
        let bytes = try NIfTI.encode(Volume(data: tensor, affine: .identity, labels: [:]), datatype: "uint8")
        // C order [x][y][z]: x = 1, y = 0 is value 3, the second voxel of the file.
        XCTAssertEqual(Array(bytes.suffix(6)), [0, 3, 1, 4, 2, 5])
        XCTAssertEqual(try NIfTI.decode(bytes).data.values, tensor.values)
    }
}

// MARK: - Streaming scalar writer (Isis issue #3027)

extension NIfTITests {
    func test_scalarVolumeWrite_keepsVoxelsSpacingAndObliqueAffineInSformAndQform() throws {
        // A rotation of 30° about z with a z flip (determinant < 0), anisotropic spacing and an origin.
        let angle = Double.pi / 6
        let affine = try Affine([cos(angle) * 0.7, -sin(angle) * 0.8, 0, -12.5,
                                 sin(angle) * 0.7, cos(angle) * 0.8, 0, 40.25,
                                 0, 0, -2.5, 7,
                                 0, 0, 0, 1])
        let dimensions = try VolumeDimensions([4, 3, 2])
        let stored = (0..<dimensions.count).map { Int16($0 * 1000 - 9000) }
        let samples = ScalarSampleBuffer(data: stored.withUnsafeBytes { Data($0) }, format: .int16,
                                         slopes: [1, 2], intercepts: [-1024, 0.5])
        let view = try ScalarVolumeView(dimensions: dimensions, affine: affine, samples: samples)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("scalar-\(UUID().uuidString).nii")
        defer { try? FileManager.default.removeItem(at: url) }
        try NIfTI.write(view, to: url)

        let reread = try NIfTI.read(url)
        XCTAssertEqual(reread.data.shape, [4, 3, 2])
        for (index, pair) in zip(reread.affine.values, affine.values).enumerated() {
            XCTAssertEqual(pair.0, pair.1, accuracy: 1e-5, "sform \(index)")
        }
        let spacing = reread.affine.spacing
        XCTAssertEqual(spacing[0], 0.7, accuracy: 1e-6); XCTAssertEqual(spacing[1], 0.8, accuracy: 1e-6)
        XCTAssertEqual(spacing[2], 2.5, accuracy: 1e-6)
        // Tensor index [x][y][z]; stored offset (z * 3 + y) * 4 + x; slice z has its own rescale.
        for (x, y, z) in [(0, 0, 0), (3, 2, 0), (1, 2, 1), (3, 0, 1)] {
            let modality = Double(stored[(z * 3 + y) * 4 + x]) * [1, 2][z] + [-1024, 0.5][z]
            XCTAssertEqual(reread.data.values[(x * 3 + y) * 2 + z], modality, "(\(x),\(y),\(z))")
        }

        // Without the sform, the qform alone must give the same orientation and origin.
        var bytes = try Data(contentsOf: url)
        bytes[254] = 0; bytes[255] = 0
        let qformOnly = try NIfTI.decode(bytes)
        for (index, pair) in zip(qformOnly.affine.values, affine.values).enumerated() {
            XCTAssertEqual(pair.0, pair.1, accuracy: 1e-5, "qform \(index)")
        }
    }
}
