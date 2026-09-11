import Foundation

extension NativeRPC {
    func decode<T: Decodable>(_ type: T.Type, _ value: Any?) throws -> T {
        guard let value else { throw TSError.invalid("Missing \(type) payload") }
        return try JSONDecoder().decode(type,from:JSONSerialization.data(withJSONObject:value))
    }
    func preprocessingRequest(_ op: String, _ r: [String:Any]) throws -> Any {
        switch op {
        case "sha256":
            guard let text = r["base64"] as? String, let data = Data(base64Encoded:text) else { throw TSError.invalid("Expected base64 data") }
            return SHA256.hex(data)
        case "nnunet_normalize":
            let data = try tensor(r["data"])
            let settings = try decode([ChannelNormalization].self,r["normalizations"])
            let mask = try Preprocessing.nonzeroMask(data)
            return try ["data":encode(Preprocessing.normalize(data,settings:settings,mask:mask)),"mask":encode(mask)]
        case "nnunet_preprocess":
            let plan = try decode(PreprocessingPlan.self,r["plan"])
            let result = try Preprocessing.prepare([volume(r)],plan:plan)
            return try ["data":encode(result.data),"properties":JSONSerialization.jsonObject(with:JSONEncoder().encode(result.properties))]
        case "nnunet_resample":
            let settings = try decode(NNUNetResampling.self,r["settings"])
            let input = try tensor(r["data"])
            let current = try doubles(r,"current_spacing"), target = try doubles(r,"target_spacing")
            let shape = try (r["shape"] as? [Int]) ?? NNUNetResampling.shape(Array(input.shape.dropFirst()),current:current,target:target)
            return try encode(settings.resample(input,shape:shape,current:current,target:target,
                isSegmentation:r["is_segmentation"] as? Bool ?? false))
        default: throw TSError.unsupported("Preprocessing operation \(op)")
        }
    }
    private func readInput(_ path: String, options: inout SegmentationOptions, storage: inout [DICOMInputDirectory]) throws -> Volume {
        let url = URL(fileURLWithPath:path)
        var directory: ObjCBool = false
        _ = FileManager.default.fileExists(atPath:url.path,isDirectory:&directory)
        if directory.boolValue || url.pathExtension.lowercased() == "zip" {
            let source = try DICOMInputDirectory(path:url)
            storage.append(source)
            let result = try DICOMSeries.read(directory:source.url)
            if let archive = source.provenance { options.sourceMetadata.append(archive) }
            options.sourceMetadata.append(result.provenance)
            if options.referenceDirectory == nil { options.referenceDirectory = source.url }
            return result.volume
        }
        options.sourceMetadata.append(["format":"nifti"])
        return try NIfTI.read(url)
    }
    public func segmentRequest(_ r: [String:Any], progress: ((String,Int,Int) -> Void)? = nil) throws -> [String:Any] {
        let supported: Set<String> = ["protocol","operation","id","data","affine","input","inputs","model_directory","task",
            "fast","fastest","roi_subset","ml","output","statistics","exclude_border","statistics_metric","tta","device","return_data","output_format","reference_directory","model_root","normalized_intensities"]
        guard Set(r.keys).isSubset(of:supported) else { throw TSError.unsupported("Unknown segmentation option: \(Set(r.keys).subtracting(supported).sorted())") }
        var options = SegmentationOptions()
        options.task = r["task"] as? String ?? "total"
        options.fast = r["fast"] as? Bool ?? false; options.fastest = r["fastest"] as? Bool ?? false
        if let rois = r["roi_subset"] { guard let names = rois as? [String] else { throw TSError.invalid("ROI subset must be a string array") }; options.roiSubset = names }
        options.multilabel = r["ml"] as? Bool ?? false
        options.statistics = r["statistics"] as? Bool ?? false
        options.excludeBorder = r["exclude_border"] as? Bool ?? true
        options.statisticsMetric = r["statistics_metric"] as? String ?? "mean"
        options.tta = r["tta"] as? Bool ?? false; options.device = r["device"] as? String ?? "cpu"
        if let path = r["output"] as? String { options.output = URL(fileURLWithPath:path) }
        options.outputFormat = r["output_format"] as? String ?? "nifti"
        options.normalizedIntensities = r["normalized_intensities"] as? Bool ?? false
        if let path = r["reference_directory"] as? String { options.referenceDirectory = URL(fileURLWithPath:path) }
        guard !(options.fast && options.fastest) else { throw TSError.invalid("fast and fastest are mutually exclusive") }
        let bundle: TaskBundle
        var registryHash: String?
        guard (r["model_directory"] != nil) != (r["model_root"] != nil) else { throw TSError.invalid("Provide exactly one of model_directory or model_root") }
        if let root = r["model_root"] as? String {
            let registry = try ModelRegistry(directory:URL(fileURLWithPath:root))
            bundle = try registry.resolve(task:options.task,profile:options.fastest ? "fastest" : (options.fast ? "fast" : "standard"))
            registryHash = registry.hash
        } else { bundle = try TaskBundle(directory:URL(fileURLWithPath:string(r,"model_directory"))) }
        let sources = [r["data"] != nil,r["input"] != nil,r["inputs"] != nil].filter { $0 }.count
        guard sources == 1 else { throw TSError.invalid("Provide exactly one of data, input or inputs") }
        var storage = [DICOMInputDirectory]()
        defer { withExtendedLifetime(storage) {} }
        if let reference = options.referenceDirectory, reference.pathExtension.lowercased() == "zip" {
            let expanded = try DICOMInputDirectory(path:reference)
            storage.append(expanded); options.referenceDirectory = expanded.url
        }
        let images: [Volume]
        if let path = r["input"] as? String { images = [try readInput(path,options:&options,storage:&storage)] }
        else if let paths = r["inputs"] as? [String], !paths.isEmpty { images = try paths.map { try readInput($0,options:&options,storage:&storage) } }
        else { images = [try volume(r)] }
        if let registryHash { options.sourceMetadata.append(["registry_sha256":registryHash]) }
        let result = try SegmentationPipeline.run(images:images,bundle:bundle,options:options,progress:progress)
        var response: [String:Any] = ["provenance":result.provenance]
        if r["return_data"] as? Bool ?? true { response["segmentation"] = encode(result.segmentation) }
        if let stats = result.statistics { response["statistics"] = stats }
        return response
    }
}
