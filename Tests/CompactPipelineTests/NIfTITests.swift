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

    /// Reading the stored samples gives the same values and affine as decoding them: int16, uint16, float32 and
    /// float64 through the scaled buffer, in either byte order, and the other types through the decoded copy.
    func test_readScalars_matchesDecodeForEachTypeAndByteOrder() throws {
        let shape = [5, 4, 3], count = 60
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let affine = try Affine([0, -2, 0, 20, 3, 0, 0, 10, 0, 0, -4, 30, 0, 0, 0, 1])
        func float32(_ value: Float, bigEndian: Bool) -> [UInt8] {
            withUnsafeBytes(of: bigEndian ? value.bitPattern.bigEndian : value.bitPattern.littleEndian) { Array($0) }
        }
        func check(_ bytes: Data, _ name: String, format: ScalarSampleBuffer.Format) throws {
            let url = folder.appendingPathComponent("\(name).nii")
            try bytes.write(to: url)
            let decoded = try NIfTI.decode(bytes), view = try NIfTI.readScalars(url)
            XCTAssertEqual(view.affine.values, decoded.affine.values, name)
            XCTAssertEqual(view.dimensions.xyz, shape, name)
            XCTAssertEqual(view.direct?.samples.format, format, name)
            for z in 0..<shape[2] {
                for y in 0..<shape[1] {
                    for x in 0..<shape[0] {
                        XCTAssertEqual(view[x, y, z], decoded.data.values[(x * shape[1] + y) * shape[2] + z], name)
                    }
                }
            }
        }
        // The types the buffer stores as they are; the others are decoded and copied as Float32.
        let stored: [String: ScalarSampleBuffer.Format] = ["int16": .int16, "uint16": .uint16, "float32": .float32,
                                                           "float64": .float64, "uint8": .float32, "int32": .float32]
        for (datatype, format) in stored {
            let values = (0..<count).map { Double(datatype == "uint16" || datatype == "uint8" ? $0 * 3 : $0 * 3 - 90)
                * (datatype.hasPrefix("float") ? 0.25 : 1) }
            var bytes = try NIfTI.encode(Volume(data: try Tensor(shape: shape, values: values), affine: affine),
                                         datatype: datatype)
            try check(bytes, datatype, format: format)
            // The header's scaling, which the buffer keeps per plane and the decoder applies per voxel.
            bytes.replaceSubrange(112..<116, with: float32(2.5, bigEndian: false))
            bytes.replaceSubrange(116..<120, with: float32(-1024.25, bigEndian: false))
            try check(bytes, "\(datatype) scaled", format: format)
        }
        // A big-endian int16 file, written by hand: no sform or qform, scaled, with the pixdim fallback affine.
        var header = Data(count: 352)
        func put(_ value: some FixedWidthInteger, at offset: Int) {
            withUnsafeBytes(of: value.bigEndian) { header.replaceSubrange(offset..<offset + $0.count, with: $0) }
        }
        put(Int32(348), at: 0)
        for (axis, value) in ([3] + shape + [1, 1, 1, 1]).enumerated() { put(Int16(value), at: 40 + 2 * axis) }
        put(Int16(4), at: 70); put(Int16(16), at: 72)
        for (axis, spacing) in [1.0, 1, 0.75, 2.5].enumerated() {
            header.replaceSubrange(76 + 4 * axis ..< 80 + 4 * axis, with: float32(Float(spacing), bigEndian: true))
        }
        header.replaceSubrange(108..<112, with: float32(352, bigEndian: true))
        header.replaceSubrange(112..<116, with: float32(0.5, bigEndian: true))
        header.replaceSubrange(116..<120, with: float32(-3, bigEndian: true))
        header.replaceSubrange(344..<348, with: [110, 43, 49, 0])
        for index in 0..<count { withUnsafeBytes(of: Int16(index * 7 - 200).bigEndian) { header.append(contentsOf: $0) } }
        try check(header, "int16 big-endian", format: .int16)
        XCTAssertThrowsError(try NIfTI.readScalars(folder.appendingPathComponent("missing.nii")))
    }

    /// Label names travel in the header extension and come back with the volume.
    func test_labelExtension_roundTrips() throws {
        let labels = [1: "spleen", 2: "kidney_right", 117: "costal_cartilages"]
        let volume = Volume(data: try Tensor(shape: [3, 2, 2], values: [0, 1, 2, 117, 0, 0, 1, 1, 2, 2, 117, 0]),
                            affine: .identity, labels: labels)
        let decoded = try NIfTI.decode(NIfTI.encode(volume, datatype: "uint8"))
        XCTAssertEqual(decoded.labels, labels)
        XCTAssertEqual(decoded.data.values, volume.data.values)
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
