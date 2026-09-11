import Foundation

/// Local-only, line-framed JSON transport. No Python is imported or launched by the runtime.
public final class NativeRPC {
    public static let version = 1
    public init() {}
    public func execute(_ request: [String:Any]) -> [String:Any] {
        var response: [String:Any] = ["protocol":Self.version,"backend":"swift-native","id":request["id"] ?? NSNull()]
        do {
            guard (request["protocol"] as? Int ?? Self.version) == Self.version else { throw TSError.invalid("Protocol version mismatch") }
            let operation = try string(request,"operation")
            response["result"] = try dispatch(operation,request)
            response["ok"] = true
        } catch {
            response["ok"] = false
            response["error"] = ["code":(error as? TSError)?.code ?? "native_error","message":String(describing:error)]
        }
        return response
    }
    private func dispatch(_ op: String, _ r: [String:Any]) throws -> Any {
        switch op {
        case "historical_task_recipe":
            return try HistoricalTasks.recipe(task:string(r,"task"),profile:string(r,"profile"),reference:string(r,"reference"))
        case "model_registry", "resolve_model": return try registryRequest(op,r)
        case "validate_bundle":
            let bundle = try TaskBundle(directory:URL(fileURLWithPath:string(r,"path")))
            try TaskDependencies.preflight(bundle,checkLicense:false)
            return ["manifest_sha256":bundle.manifestHash,"task":bundle.manifest.task,"profile":bundle.manifest.profile,
                    "artifact_hashes_verified":bundle.manifest.artifact_sha256 != nil,"inference_executed":false]
        case "mask_contours", "dicom_label", "write_rtstruct", "write_dicom_seg": return try dicomExportRequest(op,r)
        case "capabilities":
            return ["protocol":Self.version,"backend":"swift-native","python_runtime":false,
                "upstream_commit":"b9e0de67059799e93e63a9f09bbfd99a300312d9",
                "complete_totalsegmentator_replacement":false,
                "convolution_backend":NeuralKernels.convolutionBackendDescription,
                "dicom_input":"classic CT/MR: LE, BE, Deflate, RLE; directory or ZIP32",
                "dicom_output":["RTSTRUCT","BINARY SEG"],
                "checkpoint_architectures":["PlainConvUNet","ResidualEncoderUNet/BasicBlockD"],
                "nnunet_resampling_backends":["spline","torch-cpu"],
                "historical_recipe_reference":HistoricalTasks.reference,
                "operations":["historical_task_recipe","nnunet_build_graph","validate_bundle","model_registry","resolve_model","mask_contours","dicom_label","write_rtstruct","write_dicom_seg","read_dicom","dicom_to_nifti","label_xml","parse_label_xml","segment","nnunet_preprocess","nnunet_resample","nnunet_normalize","sha256","validate_device","catalog","select_labels","bbox","crop","uncrop","reorient","components","largest_blob","remove_small_blobs","filter_labels","morphology","outside_mask","skin","resample","change_spacing","read_nifti","write_nifti","sample_plane","roi_manifest","statistics","dice","predict_graph","spacing_plan","legacy_affine_spacing","remove_negative","sanitize_path","affine_inverse","touches_border"]] as [String:Any]
        case "label_xml": return try NIfTI.labelXML(mapping(r["mapping"])).base64EncodedString()
        case "parse_label_xml":
            guard let data = Data(base64Encoded:try string(r,"base64")) else { throw TSError.invalid("Expected base64 XML") }
            return try NIfTI.parseLabelXML(data).reduce(into:[String:String]()) { $0[String($1.key)] = $1.value }
        case "segment": return try segmentRequest(r)
        case "nnunet_preprocess", "nnunet_resample", "nnunet_normalize", "sha256": return try preprocessingRequest(op,r)
        case "legacy_affine_spacing":
            var matrix = try affine(r["affine"])
            let zoom = number(r,"zoom",0.5)
            guard zoom.isFinite, zoom != 0 else { throw TSError.invalid("Invalid zoom") }
            for axis in 0..<3 { matrix[axis,axis] /= zoom }
            return matrix.values
        case "remove_negative": return try encode(tensor(r["data"]).mapped { $0 < 1e-4 ? 0 : $0 })
        case "sanitize_path": return try ROIProjection.safePathComponent(string(r,"value"))
        case "spacing_plan":
            let shape = try integers(r,"shape")
            var spacing = try doubles(r,"spacing")
            let requested = try doubles(r,"new_spacing")
            guard (2...4).contains(shape.count), requested.count == 3 else { throw TSError.invalid("Invalid spacing request") }
            if shape.count == 2 { spacing.append(requested[2]) }
            guard spacing.count == 3, spacing.allSatisfy({ $0 > 0 && $0.isFinite }), requested.allSatisfy({ $0 > 0 && $0.isFinite }) else { throw TSError.invalid("Invalid voxel spacing") }
            var zoom = zip(spacing,requested).map { $0 / $1 }
            if let target = r["target_shape"] as? [Int] {
                guard target.count >= min(3,shape.count) else { throw TSError.invalid("Invalid target shape") }
                _ = try checkedCount(target)
                for axis in 0..<min(3,shape.count) { zoom[axis] = Double(target[axis])/Double(shape[axis]) }
            }
            return try ["zoom":zoom,"new_spacing":zip(spacing,zoom).map { $0 / $1 },"affine":affine(r["affine"]).rescaled(zoom:zoom).values,"unchanged":zoom.allSatisfy({ $0 == 1 })] as [String:Any]
        case "predict_graph":
            let model = try GraphModel(directory:URL(fileURLWithPath:string(r,"model_directory")))
            let input = try tensor(r["data"])
            if let patch = r["patch_size"] as? [Int] {
                let window = try SlidingWindow(patchSize:patch,stepFraction:number(r,"step_fraction",0.5),mirrorAxes:r["mirror_axes"] as? [Int] ?? [],gaussian:r["gaussian"] as? Bool ?? true)
                let logits = try window.predict(input,model:model)
                return encode(r["argmax"] as? Bool == true ? try SlidingWindow.argmax(logits) : logits)
            }
            return try encode(model.predict(input))
        case "validate_device": return try Device.validate(string(r,"value"))
        case "catalog": return try LabelCatalog().exports()
        case "select_labels":
            return try LabelCatalog.select(mapping(r["mapping"]),first:integer(r,"first"),last:integer(r,"last")).reduce(into:[String:String]()) { $0[String($1.key)] = $1.value }
        case "bbox": return try Cropping.boundingBox(tensor(r["data"]),outsideValue:number(r,"outside",-900),addon:r["addon"] as? [Int] ?? [0,0,0])
        case "crop": return try encode(volume(r).cropped(bounds(r)))
        case "uncrop": return try encode(Cropping.undo(volume(r),referenceShape:integers(r,"shape"),referenceAffine:affine(r["reference_affine"]),bounds:bounds(r)))
        case "reorient": return try encode(volume(r).reoriented(target:r["target"] as? [Int] ?? [1,1,1]))
        case "affine_inverse": return try affine(r["affine"]).inverse().values
        case "components":
            let (labels,sizes) = try Morphology.components(tensor(r["data"]),connectivity:integer(r,"connectivity",1))
            return ["data":encode(labels),"sizes":sizes]
        case "largest_blob":
            let input = try tensor(r["data"])
            var result = try encode(Morphology.largestBlob(input))
            result["empty_foreground"] = !input.values.contains(where: { $0 != 0 })
            return result
        case "remove_small_blobs":
            let input = try tensor(r["data"])
            var result = try encode(Morphology.removeSmallBlobs(input,lower:number(r,"lower",10),upper:number(r,"upper",30)))
            result["empty_foreground"] = !input.values.contains(where: { $0 != 0 })
            return result
        case "filter_labels": return try encode(Morphology.filterLabels(tensor(r["data"]),labelIDs:integers(r,"labels"),largest:r["largest"] as? Bool ?? true,lower:number(r,"lower",10),upper:number(r,"upper",30)))
        case "morphology": return try encode(Morphology.binary(tensor(r["data"]),operation:string(r,"kind"),iterations:integer(r,"iterations",1)))
        case "outside_mask": return try encode(Morphology.outsideMask(tensor(r["data"]),mask:tensor(r["mask"]),margin:integer(r,"margin",1)))
        case "skin": return try encode(Morphology.skin(ct:tensor(r["data"]),body:tensor(r["mask"])))
        case "resample":
            if let shape = r["shape"] as? [Int] { return try encode(Resampling.resize(tensor(r["data"]),shape:shape,order:integer(r,"order",0))) }
            return try encode(Resampling.zoom(tensor(r["data"]),factors:doubles(r,"zoom"),order:integer(r,"order",0)))
        case "change_spacing":
            return try encode(Resampling.changeSpacing(volume(r),spacing:doubles(r,"spacing"),targetShape:r["shape"] as? [Int],order:integer(r,"order",0),removeNegative:r["remove_negative"] as? Bool ?? false,forceAffine:r["force_affine"] == nil ? nil : affine(r["force_affine"])))
        case "read_dicom", "dicom_to_nifti":
            let source = try DICOMInputDirectory(path:URL(fileURLWithPath:string(r,"path")))
            defer { withExtendedLifetime(source) {} }
            let result = try DICOMSeries.read(directory:source.url)
            if op == "dicom_to_nifti" {
                let output = URL(fileURLWithPath:try string(r,"output"))
                guard !FileManager.default.fileExists(atPath:output.path) else { throw TSError.invalid("Refusing to overwrite DICOM conversion output") }
                try NIfTI.write(result.volume,to:output,datatype:"float32")
                return result.provenance
            }
            var value = encode(result.volume); value["source"] = result.provenance
            return value
        case "nnunet_build_graph":
            let specification = try decode(PlainUNetSpecification.self,r["architecture"])
            let tensors = try SafeTensors.read(URL(fileURLWithPath:string(r,"weights")))
            return try NNUNetArchitecture.build(specification,weights:tensors,patch:integers(r,"patch_size"))
        case "read_nifti": return try encode(NIfTI.read(URL(fileURLWithPath:string(r,"path"))))
        case "write_nifti":
            let path = try string(r,"path")
            try NIfTI.write(volume(r),to:URL(fileURLWithPath:path),datatype:r["dtype"] as? String ?? "float32")
            return path
        case "sample_plane":
            guard let plane = r["plane"] as? [String:Any] else { throw TSError.invalid("Missing plane") }
            return try encode(ROIProjection.sample(tensor(r["data"]),inverseAffine:affine(r["inverse_affine"]),plane:ViewerPlane(plane)))
        case "roi_manifest":
            guard let planes = r["planes"] as? [[String:Any]] else { throw TSError.invalid("Missing planes") }
            return try ROIProjection.manifest(volume:volume(r),mapping:mapping(r["mapping"]),planes:planes,
                output:URL(fileURLWithPath:string(r,"output")),sourcePath:r["source_path"] as? String ?? "",referenceDirectory:r["reference_directory"] as? String ?? "") as Any? ?? NSNull()
        case "statistics": return try Statistics.basic(segmentation:tensor(r["segmentation"]),image:volume(r),mapping:mapping(r["mapping"]),excludeBorder:r["exclude_border"] as? Bool ?? true,metric:r["metric"] as? String ?? "mean",normalize:r["normalize"] as? Bool ?? false)
        case "touches_border": return try Statistics.touchesBorder(tensor(r["data"]))
        case "dice": return try Statistics.dice(tensor(r["data"]),tensor(r["other"]))
        default: throw TSError.unsupported("Operation '\(op)' has not been ported; no Python fallback is permitted")
        }
    }
    public func tensor(_ value: Any?) throws -> Tensor {
        guard let object = value as? [String:Any], let shape = object["shape"] as? [Int] else { throw TSError.invalid("Missing tensor shape") }
        let count = try checkedCount(shape)
        if let values = object["values"] as? [Double] { return try Tensor(shape:shape,values:values) }
        guard object["dtype"] as? String == "<f8", let text = object["base64"] as? String,
              let data = Data(base64Encoded:text), data.count/8 == count, data.count%8 == 0 else { throw TSError.invalid("Expected C-order little-endian float64 tensor payload") }
        var values = [Double](); values.reserveCapacity(count)
        for offset in stride(from:0,to:data.count,by:8) { values.append(Double(bitPattern:try BinaryIO.integer(data,offset,8))) }
        return try Tensor(shape:shape,values:values)
    }
    public func encode(_ tensor: Tensor) -> [String:Any] {
        var data = Data(repeating:0,count:tensor.count*8)
        for (index,value) in tensor.values.enumerated() { BinaryIO.put(value.bitPattern,in:&data,at:index*8,bytes:8) }
        return ["shape":tensor.shape,"dtype":"<f8","base64":data.base64EncodedString()]
    }
    public func volume(_ r: [String:Any]) throws -> Volume {
        try Volume(data:tensor(r["data"]),affine:affine(r["affine"]),labels:r["mapping"] == nil ? [:] : mapping(r["mapping"]))
    }
    public func encode(_ volume: Volume) -> [String:Any] {
        ["data":encode(volume.data),"affine":volume.affine.values,"mapping":volume.labels.reduce(into:[String:String]()) { $0[String($1.key)] = $1.value }]
    }
    public func affine(_ value: Any?) throws -> Affine {
        if value == nil { return .identity }
        if let values = value as? [Double] { return try Affine(values) }
        if let values = value as? [[Double]], values.count == 4, values.allSatisfy({ $0.count == 4 }) { return try Affine(values.flatMap { $0 }) }
        throw TSError.invalid("Invalid affine representation")
    }
    private func bounds(_ r: [String:Any]) throws -> [[Int]] {
        guard let result = r["bounds"] as? [[Int]] else { throw TSError.invalid("Missing bounding box") }; return result
    }
    public func mapping(_ value: Any?) throws -> [Int:String] {
        guard let raw = value as? [String:String] else { throw TSError.invalid("Expected label map object") }
        var result = [Int:String]()
        for (key,name) in raw {
            guard let label = Int(key) else { throw TSError.invalid("Noninteger label id") }; result[label] = name
        }
        return result
    }
    public func string(_ r: [String:Any], _ key: String) throws -> String {
        guard let value = r[key] as? String else { throw TSError.invalid("Missing string '\(key)'") }; return value
    }
    public func integer(_ r: [String:Any], _ key: String, _ fallback: Int? = nil) throws -> Int {
        if let value = r[key] as? Int { return value }; if let fallback { return fallback }
        throw TSError.invalid("Missing integer '\(key)'")
    }
    public func integers(_ r: [String:Any], _ key: String) throws -> [Int] {
        guard let value = r[key] as? [Int] else { throw TSError.invalid("Missing integer array '\(key)'") }; return value
    }
    public func number(_ r: [String:Any], _ key: String, _ fallback: Double) -> Double { r[key] as? Double ?? fallback }
    public func doubles(_ r: [String:Any], _ key: String) throws -> [Double] {
        guard let value = r[key] as? [Double] else { throw TSError.invalid("Missing numeric array '\(key)'") }; return value
    }
}
