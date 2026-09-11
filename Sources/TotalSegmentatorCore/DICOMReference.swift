import Foundation

public struct DICOMReferenceSlice {
    public let file: DICOMFile
    public let position: [Double]
    public let orientation: [Double]
    public let spacing: [Double]
    public let rows: Int
    public let columns: Int
    public let instance: String
    public let series: String
    public let study: String
    public let frame: String
    public let sopClass: String
    public func plane(_ index: Int) throws -> ViewerPlane {
        try ViewerPlane(["rows":rows,"columns":columns,"row_spacing":spacing[0],"column_spacing":spacing[1],
            "image_position":position,"row_cosine":Array(orientation[0..<3]),"column_cosine":Array(orientation[3..<6]),
            "sop_instance_uid":instance,"slice_index":index])
    }
    public func sopReference() throws -> [DICOMElement] {
        try [DICOMWriter.text(0x00081150,"UI",sopClass),DICOMWriter.text(0x00081155,"UI",instance)]
    }
}

public struct DICOMSegmentationReference {
    public let series: DICOMSeriesResult
    public let samples: [Tensor]
    public let labels: [DICOMLabel]
    public init(volume: Volume, directory: URL, labels requested: [DICOMLabel]) throws {
        guard volume.data.rank == 3, volume.data.values.allSatisfy({ $0.isFinite && $0 >= 0 && $0 <= 65535 && $0.rounded(.towardZero) == $0 }),
              !requested.isEmpty, Set(requested.map(\.index)).count == requested.count else {
            throw TSError.invalid("DICOM export requires an integer uint16 3D label volume and unique selected labels")
        }
        series = try DICOMSeries.read(directory:directory)
        for ref in series.references { for uid in [ref.instance,ref.series,ref.study,ref.frame,ref.sopClass] { try DICOMWriter.validateUID(uid) } }
        let first = series.references[0]
        // Do not combine identities silently, even if broken source files share study/series UIDs.
        for ref in series.references.dropFirst() { for tag: UInt32 in [0x00100010,0x00100020,0x00100030,0x00100040] {
            guard try ref.file.textAttribute(tag) == first.file.textAttribute(tag) else { throw TSError.invalid("DICOM source series mixes patient identities") }
        } }
        try Self.checkGrid(volume,reference:series.volume)
        let inverse = try volume.affine.inverse()
        samples = try series.references.enumerated().map { try ROIProjection.sample(volume.data,inverseAffine:inverse,plane:$0.element.plane($0.offset)) }
        let present = Set(samples.flatMap { Set($0.values.filter { $0 != 0 }.map(Int.init)) })
        labels = requested.filter { present.contains($0.index) }.sorted { $0.index < $1.index }
        guard !labels.isEmpty else { throw TSError.invalid("No selected foreground present; an empty DICOM object will not be generated") }
    }
    /// Equivalent voxel grids may differ by permutation/flip, but not by an unknown registration.
    public static func checkGrid(_ volume: Volume, reference: Volume) throws {
        let inverse = try volume.affine.inverse()
        let origin = inverse.transform(reference.affine.transform([0,0,0]))
        var used = Set<Int>()
        for j in 0..<3 {
            var step = [Double](repeating:0,count:3); step[j] = 1
            let next = inverse.transform(reference.affine.transform(step))
            let vector = zip(next,origin).map(-)
            guard let i = vector.indices.max(by:{ abs(vector[$0]) < abs(vector[$1]) }),
                  abs(abs(vector[i])-1) < 1e-4, vector.indices.allSatisfy({ $0 == i || abs(vector[$0]) < 1e-4 }),
                  used.insert(i).inserted, volume.data.shape[i] == reference.data.shape[j],
                  abs(origin[i]-(vector[i] > 0 ? 0 : Double(volume.data.shape[i]-1))) < 1e-3 else {
                throw TSError.invalid("Segmentation/reference geometry mismatch: export requires the same physical voxel grid; no registration or resampling is guessed")
            }
        }
    }
}

extension DICOMFile {
    /// Decode metadata using the source Specific Character Set, then write UTF-8 in derived objects.
    public func textAttribute(_ tag: UInt32) throws -> String {
        guard let range = ranges[tag] else { return "" }
        let charset = try string(0x00080005,default:"")
        let encoding: String.Encoding
        switch charset {
        case "","ISO_IR 6": encoding = .ascii
        case "ISO_IR 100": encoding = .isoLatin1
        case "ISO_IR 192": encoding = .utf8
        default: throw TSError.unsupported("DICOM export cannot transcode source character set \(charset)")
        }
        guard range.count <= 65534, let value = String(data:bytes.subdata(in:range),encoding:encoding) else {
            throw TSError.invalid("Invalid source DICOM text encoding/length")
        }
        return value.trimmingCharacters(in:CharacterSet(charactersIn:" \0"))
    }
}
