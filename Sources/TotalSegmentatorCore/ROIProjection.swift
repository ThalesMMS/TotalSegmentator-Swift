import Foundation

public struct ViewerPlane {
    public let rows: Int
    public let columns: Int
    public let rowSpacing: Double
    public let columnSpacing: Double
    public let origin: [Double]
    public let rowCosine: [Double]
    public let columnCosine: [Double]
    public let identifier: String
    public let sliceIndex: Int
    public init(_ dictionary: [String:Any], ordinal: Int = 0) throws {
        guard let rows = dictionary["rows"] as? Int, rows > 0,
              let columns = dictionary["columns"] as? Int, columns > 0 else { throw TSError.invalid("Viewer geometry rows and columns must be positive.") }
        _ = try checkedCount([rows,columns])
        func vector(_ key: String) throws -> [Double] {
            guard let value = dictionary[key] as? [Double], value.count == 3, value.allSatisfy(\.isFinite) else {
                throw TSError.invalid("Viewer geometry field '\(key)' must contain 3 finite values.")
            }
            return value
        }
        self.rows = rows; self.columns = columns
        rowSpacing = dictionary["row_spacing"] as? Double ?? 1
        columnSpacing = dictionary["column_spacing"] as? Double ?? 1
        guard rowSpacing > 0, columnSpacing > 0, rowSpacing.isFinite, columnSpacing.isFinite else { throw TSError.invalid("Invalid plane spacing") }
        origin = try vector("image_position"); rowCosine = try vector("row_cosine"); columnCosine = try vector("column_cosine")
        identifier = dictionary["sop_instance_uid"] as? String ?? dictionary["identifier"] as? String ?? String(ordinal)
        sliceIndex = dictionary["slice_index"] as? Int ?? ordinal
    }
}

public enum ROIProjection {
    public static func safePathComponent(_ text: String) -> String {
        let allowed = CharacterSet(charactersIn:"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-")
        let cleaned = String(String.UnicodeScalarView(text.unicodeScalars.map { allowed.contains($0) ? $0 : "_" }))
            .trimmingCharacters(in:CharacterSet(charactersIn:"._"))
        return cleaned.isEmpty ? "roi" : cleaned
    }
    public static func sample(_ data: Tensor, inverseAffine: Affine, plane: ViewerPlane) throws -> Tensor {
        guard data.rank == 3 else { throw TSError.invalid("The segmentation image must be a 3D volume.") }
        var sampled = try Tensor(shape:[plane.rows,plane.columns])
        for row in 0..<plane.rows { for column in 0..<plane.columns {
            let lps = (0..<3).map { plane.origin[$0] + plane.rowCosine[$0]*Double(column)*plane.columnSpacing + plane.columnCosine[$0]*Double(row)*plane.rowSpacing }
            let voxel = inverseAffine.transform([-lps[0],-lps[1],lps[2]]).map { $0.rounded(.toNearestOrEven) }
            if (0..<3).allSatisfy({ voxel[$0] >= 0 && voxel[$0] < Double(data.shape[$0]) }) {
                let index = voxel.map(Int.init)
                let value = data.values[try data.offset(index)].rounded(.toNearestOrEven)
                guard value.isFinite, value >= 0, value <= 65535 else { throw TSError.invalid("Segmentation label outside uint16 range") }
                sampled.values[row*plane.columns+column] = value
            }
        } }
        return sampled
    }
    public static func manifest(volume: Volume, mapping: [Int:String], planes: [[String:Any]], output: URL,
                                sourcePath: String = "", referenceDirectory: String = "") throws -> String? {
        guard !planes.isEmpty else { throw TSError.invalid("At least one viewer geometry plane is required.") }
        let geometry = try planes.enumerated().map { try ViewerPlane($0.element,ordinal:$0.offset) }
        let inverse = try volume.affine.inverse()
        try FileManager.default.createDirectory(at:output,withIntermediateDirectories:true)
        var slices = [Int:[[String:Any]]]()
        var counts = [Int:Int]()
        for (ordinal,plane) in geometry.enumerated() {
            let sampled = try sample(volume.data,inverseAffine:inverse,plane:plane)
            for label in mapping.keys.sorted() where label != 0 {
                let mask = sampled.values.map { $0 == Double(label) ? UInt8(255) : UInt8(0) }
                let count = mask.reduce(0) { $0 + ($1 == 0 ? 0 : 1) }
                if count == 0 { continue }
                let directory = output.appendingPathComponent(String(format:"%03d_",label)+safePathComponent(mapping[label]!))
                let raw = directory.appendingPathComponent(String(format:"slice_%04d_",ordinal)+safePathComponent(plane.identifier)+".raw")
                try BinaryIO.write(Data(mask),to:raw)
                slices[label,default:[]].append(["slice_index":plane.sliceIndex,"sop_instance_uid":plane.identifier,
                    "raw_path":raw.path,"rows":plane.rows,"columns":plane.columns,"voxel_count":count])
                counts[label,default:0] += count
            }
        }
        let labels: [[String:Any]] = mapping.keys.sorted().compactMap { label in
            guard let records = slices[label], !records.isEmpty else { return nil }
            return ["index":label,"name":mapping[label]!,"safe_name":safePathComponent(mapping[label]!),
                    "slices":records,"voxel_count":counts[label] ?? 0]
        }
        guard !labels.isEmpty else { return nil }
        let manifest: [String:Any] = ["version":1,"format":"horos_tplain_roi_manifest","viewer_geometry_projection":true,
             "rows":geometry[0].rows,"columns":geometry[0].columns,"reference_dicom_dir":referenceDirectory,
             "source_segmentation_path":sourcePath,"label_count":labels.count,
             "roi_slice_count":slices.values.reduce(0) { $0+$1.count },"labels":labels]
        let path = output.appendingPathComponent("manifest.json")
        try BinaryIO.write(JSONSerialization.data(withJSONObject:manifest,options:[.prettyPrinted,.sortedKeys]),to:path)
        return path.path
    }
}
