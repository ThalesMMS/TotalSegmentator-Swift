import Foundation

/// Stage new outputs and publish by rename. Existing user files are never overwritten.
public enum SegmentationOutput {
    public static func validateDestination(_ output: URL, multilabel: Bool, statistics: Bool, format: String = "nifti") throws {
        guard ["nifti","rtstruct","dicom_seg"].contains(format) else { throw TSError.invalid("Invalid output format") }
        if format != "nifti", output.pathExtension.lowercased() != "dcm" { throw TSError.invalid("DICOM output must end in .dcm") }
        let fm = FileManager.default
        if format == "nifti" && multilabel && !(output.lastPathComponent.hasSuffix(".nii") || output.lastPathComponent.hasSuffix(".nii.gz")) {
            throw TSError.invalid("Multilabel output must end in .nii or .nii.gz")
        }
        var paths = [output.path]
        if multilabel || format != "nifti" {
            paths.append(output.path+".provenance.json")
            if statistics { paths.append(output.path+".statistics.json") }
        }
        for path in paths where fm.fileExists(atPath:path) { throw TSError.io("Refusing to overwrite existing output: \(path)") }
    }
    public static func write(segmentation: Volume, statistics: [String:[String:Double]]?, provenance: [String:Any],
                             destination: URL, multilabel: Bool, cancellation: CancellationToken?, format: String = "nifti", dicomData: Data? = nil) throws {
        try validateDestination(destination,multilabel:multilabel,statistics:statistics != nil,format:format)
        let fm = FileManager.default, parent = destination.deletingLastPathComponent()
        try fm.createDirectory(at:parent,withIntermediateDirectories:true)
        let stage = parent.appendingPathComponent(".ts-swift-"+UUID().uuidString,isDirectory:true)
        try fm.createDirectory(at:stage,withIntermediateDirectories:false)
        defer { try? fm.removeItem(at:stage) }
        var pending = [(URL,URL)]()
        if multilabel || format != "nifti" {
            let image = stage.appendingPathComponent(destination.lastPathComponent)
            if format == "nifti" { try NIfTI.write(segmentation,to:image,datatype:segmentation.labels.keys.max()! <= 255 ? "uint8" : "uint16") }
            else {
                guard let dicomData else { throw TSError.invalid("Missing DICOM export bytes") }
                try dicomData.write(to:image,options:.withoutOverwriting)
            }
            pending.append((image,destination))
            let report = stage.appendingPathComponent("provenance.json")
            try writeJSON(provenance,to:report)
            pending.append((report,URL(fileURLWithPath:destination.path+".provenance.json")))
            if let statistics {
                let stats = stage.appendingPathComponent("statistics.json")
                try writeJSON(statistics,to:stats)
                pending.append((stats,URL(fileURLWithPath:destination.path+".statistics.json")))
            }
        } else {
            for label in segmentation.labels.keys.sorted() {
                try cancellation?.check()
                let data = try segmentation.data.mapped { Int($0) == label ? 1 : 0 }
                let image = Volume(data:data,affine:segmentation.affine)
                try NIfTI.write(image,to:stage.appendingPathComponent(segmentation.labels[label]!+".nii.gz"),datatype:"uint8")
            }
            try writeJSON(provenance,to:stage.appendingPathComponent("provenance.json"))
            if let statistics { try writeJSON(statistics,to:stage.appendingPathComponent("statistics.json")) }
            try cancellation?.check()
            try fm.moveItem(at:stage,to:destination)
            return
        }
        var published = [URL]()
        do {
            for (source,target) in pending {
                try cancellation?.check()
                try fm.moveItem(at:source,to:target); published.append(target)
            }
        } catch {
            for path in published { try? fm.removeItem(at:path) }
            throw error
        }
    }
    static func writeJSON(_ object: Any, to path: URL) throws {
        let data = try JSONSerialization.data(withJSONObject:object,options:[.prettyPrinted,.sortedKeys])
        try data.write(to:path,options:.atomic)
    }
}
