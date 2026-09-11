import Foundation

extension NativeRPC {
    func dicomLabels(_ raw: Any?) throws -> [DICOMLabel] {
        guard let values = raw as? [String:Any], !values.isEmpty else { throw TSError.invalid("Expected nonempty DICOM label mapping") }
        var result = [DICOMLabel]()
        for (key,value) in values {
            let rich = value as? [String:Any]
            var name = (value as? String) ?? key
            for field in ["backend_name","name","display_name"] {
                if let candidate = rich?[field] as? String, !candidate.isEmpty { name = candidate }
            }
            guard let index = Int(key) else { throw TSError.invalid("RT Struct label index for '\(name)' must be an integer") }
            func code(_ key: String) throws -> DICOMCode? {
                guard let raw = rich?[key] else { return nil }
                guard let fields = raw as? [String:String], let value = fields["value"], let scheme = fields["scheme"], let meaning = fields["meaning"] else {
                    throw TSError.invalid("DICOM coded concept needs value, scheme and meaning")
                }
                return try DICOMCode(value:value,scheme:scheme,meaning:meaning)
            }
            let label = try DICOMLabel(index:index,name:name,color:rich?["display_color"] as? [Int],category:code("category_code"),property:code("property_code"))
            result.append(label)
        }
        return result.sorted { $0.index < $1.index }
    }
    func dicomExportRequest(_ op: String, _ r: [String:Any]) throws -> Any {
        if op == "mask_contours" { return try MaskContours.extract(tensor(r["data"])) }
        if op == "dicom_label" {
            let labels = try dicomLabels(r["mapping"])
            return labels.map { ["index":$0.index,"name":$0.name,"color":$0.color,"cielab":DICOMMetadata.cielab($0.color)] }
        }
        let image: Volume
        if let input = r["input"] as? String { image = try NIfTI.read(URL(fileURLWithPath:input)) }
        else { image = try Volume(data:tensor(r["data"]),affine:affine(r["affine"])) }
        let labels = try r["mapping"] != nil ? dicomLabels(r["mapping"]) : image.labels.map { try DICOMLabel(index:$0.key,name:$0.value) }
        let output = URL(fileURLWithPath:try string(r,"output"))
        guard !FileManager.default.fileExists(atPath:output.path) else { throw TSError.io("Refusing to overwrite DICOM output") }
        let reference = try DICOMSegmentationReference(volume:image,directory:URL(fileURLWithPath:string(r,"reference_directory")),labels:labels)
        let (data,report) = try op == "write_rtstruct" ? RTStructureSet.encode(reference) : DICOMSegmentation.encode(reference)
        try DICOMWriter.writeNew(data,to:output)
        var result = report; result["path"] = output.path; result["sha256"] = SHA256.hex(data); return result
    }
}

public enum DICOMExportCLI {
    public static func run(_ arguments: [String]) throws {
        if arguments.contains("--help") {
            print("ts-swift export-dicom --input segmentation.nii.gz --reference DICOM_DIR --output result.dcm --format rtstruct|dicom_seg [--labels labels.json]")
            return
        }
        var request: [String:Any] = [:], format = "rtstruct", index = 0, seen = Set<String>()
        while index < arguments.count {
            let flag = arguments[index]; index += 1
            guard seen.insert(flag).inserted, index < arguments.count else { throw TSError.invalid("Missing or repeated export option \(flag)") }
            let value = arguments[index]; index += 1
            switch flag {
            case "--input": request["input"] = value
            case "--reference": request["reference_directory"] = value
            case "--output": request["output"] = value
            case "--format": format = value
            case "--labels": request["mapping"] = try JSONSerialization.jsonObject(with:Data(contentsOf:URL(fileURLWithPath:value)))
            default: throw TSError.invalid("Unknown export option \(flag)")
            }
        }
        guard ["rtstruct","dicom_seg"].contains(format) else { throw TSError.invalid("Format must be rtstruct or dicom_seg") }
        let result = try NativeRPC().dicomExportRequest(format == "rtstruct" ? "write_rtstruct" : "write_dicom_seg",request)
        print(String(decoding:try JSONSerialization.data(withJSONObject:result,options:.sortedKeys),as:UTF8.self))
    }
}
