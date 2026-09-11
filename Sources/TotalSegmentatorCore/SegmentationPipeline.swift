import Foundation

public struct SegmentationOptions {
    public var task = "total"
    public var fast = false
    public var fastest = false
    public var roiSubset: [String]?
    public var multilabel = false
    public var output: URL?
    public var statistics = false
    public var excludeBorder = true
    public var statisticsMetric = "mean"
    public var tta = false
    public var device = "cpu"
    public var outputFormat = "nifti"
    public var referenceDirectory: URL?
    public var normalizedIntensities = false
    public var sourceMetadata: [[String:Any]] = []
    public init() {}
}
public struct SegmentationResult {
    public var segmentation: Volume
    public var statistics: [String:[String:Double]]?
    public var provenance: [String:Any]
}

/// Runs exported models natively. This is a bounded NIfTI inference pipeline, not a certified clinical product.
public enum SegmentationPipeline {
    public static func run(images: [Volume], bundle: TaskBundle, options: SegmentationOptions,
                           cancellation: CancellationToken? = nil,
                           progress: ((String,Int,Int) -> Void)? = nil) throws -> SegmentationResult {
        try cancellation?.check()
        guard let reference = images.first, reference.data.rank == 3 else { throw TSError.invalid("Segmentation requires at least one 3D image") }
        _ = try reference.affine.inverse()
        guard options.device == "cpu" else { throw TSError.unsupported("This native executor currently implements CPU only; requested \(options.device)") }
        guard !(options.fast && options.fastest) else { throw TSError.invalid("fast and fastest are mutually exclusive") }
        let profile = options.fastest ? "fastest" : (options.fast ? "fast" : "standard")
        let manifest = bundle.manifest
        guard manifest.task == options.task, manifest.profile == profile else {
            throw TSError.invalid("Bundle task/profile does not match requested \(options.task)/\(profile)")
        }
        let commercial = try LabelCatalog().exports()["commercial_models"] as? [String:Int] ?? [:]
        if manifest.requires_license || commercial[manifest.task] != nil {
            throw TSError.unsupported("Licensed-task authorization has not been ported; refusing execution")
        }
        try TaskDependencies.preflight(bundle)
        let allLabels = manifest.labelMap
        var selected = allLabels
        if let roiSubset = options.roiSubset {
            guard !roiSubset.isEmpty, Set(roiSubset).count == roiSubset.count,
                  Set(roiSubset).isSubset(of:Set(allLabels.values)) else { throw TSError.invalid("ROI subset contains unknown, repeated or no labels") }
            selected = allLabels.filter { roiSubset.contains($0.value) }
        }
        guard ["nifti","rtstruct","dicom_seg"].contains(options.outputFormat) else { throw TSError.invalid("Unsupported output format") }
        if options.outputFormat != "nifti" {
            guard options.output != nil, options.referenceDirectory != nil else { throw TSError.invalid("DICOM output requires a destination and reference DICOM directory") }
        }
        if let output = options.output { try SegmentationOutput.validateDestination(output,multilabel:options.multilabel,
            statistics:options.statistics,format:options.outputFormat) }
        for image in images {
            guard image.data.shape == reference.data.shape,
                  zip(image.affine.values,reference.affine.values).allSatisfy({ abs($0-$1) <= 1e-5 }),
                  image.data.values.allSatisfy({ $0.isFinite && Float($0).isFinite }) else {
                throw TSError.invalid("Input channels have nonfinite data or different geometry")
            }
        }
        let selectedModels = manifest.models.filter { $0.channel_labels.contains(where: { selected[$0] != nil }) }
        var cropBounds: [[Int]]?, emptyCrop = false
        var cascadeOriginal = [String:Volume](), outsideMasks = [Tensor](), dependencyReports = [[String:Any]]()
        for dependency in manifest.dependencies ?? [] {
            if dependency.use == "cascade" && !selectedModels.contains(where: { ($0.cascade_inputs ?? []).contains(where: { $0.dependency == dependency.name }) }) { continue }
            let child = try TaskDependencies.load(dependency,parent:bundle)
            var childOptions = SegmentationOptions()
            childOptions.task = child.manifest.task; childOptions.fast = child.manifest.profile == "fast"
            childOptions.fastest = child.manifest.profile == "fastest"; childOptions.tta = options.tta
            childOptions.roiSubset = dependency.labels.map { child.manifest.labelMap[$0]! }
            childOptions.sourceMetadata = options.sourceMetadata
            let result = try run(images:images,bundle:child,options:childOptions,cancellation:cancellation) { name,done,total in
                progress?(dependency.name+"/"+name,done,total)
            }
            var record = result.provenance
            record["dependency"] = dependency.name; record["use"] = dependency.use
            dependencyReports.append(record)
            let mask = try TaskDependencies.binaryMask(result.segmentation,labels:dependency.labels)
            switch dependency.use {
            case "crop":
                if mask.values.contains(1) {
                    let (_,bbox) = try Cropping.cropToMask(reference,mask:mask,marginMM:dependency.margin_mm ?? [0,0,0])
                    cropBounds = bbox
                } else { emptyCrop = true }
            case "mask":
                let iterations = dependency.dilation ?? 0
                outsideMasks.append(try iterations > 0 ? Morphology.binary(mask,operation:"dilation",iterations:iterations) : mask)
            case "cascade": cascadeOriginal[dependency.name] = result.segmentation
            default: throw TSError.invalid("Unknown dependency use")
            }
            if emptyCrop { break }
        }
        let croppedInputs = try cropBounds.map { bounds in try images.map { try $0.cropped(bounds) } } ?? images
        let croppedReference = croppedInputs[0]
        let canonical = try croppedInputs.map { try manifest.canonical ? $0.reoriented() : $0 }
        let canonicalReference = canonical[0]
        var working = canonical
        if let spacing = manifest.outer_spacing {
            working = try canonical.map { image in
                var resampled = try Resampling.changeSpacing(image,spacing:spacing,order:3)
                if manifest.outer_int32 == true {
                    guard resampled.data.values.allSatisfy({ $0 >= Double(Int32.min) && $0 <= Double(Int32.max) }) else {
                        throw TSError.invalid("Outer resampling exceeds int32 range")
                    }
                    resampled.data = try resampled.data.mapped { Double(Int32($0)) }
                }
                return resampled
            }
        }
        var cascadeWorking = [String:Volume]()
        for (name,original) in cascadeOriginal {
            var volume = try cropBounds.map { try original.cropped($0) } ?? original
            if manifest.canonical { volume = try volume.reoriented() }
            if let spacing = manifest.outer_spacing { volume = try Resampling.changeSpacing(volume,spacing:spacing,order:0) }
            cascadeWorking[name] = volume
        }
        var combined = try Tensor(shape:working[0].data.shape)
        var executed = [String](), geometry = [[String:Any]]()
        for model in emptyCrop ? [] : selectedModels {
            try cancellation?.check()
            progress?(model.name,0,1)
            let prepared = try Preprocessing.prepare(working,plan:model.preprocessing)
            let networkInput = try TaskDependencies.appendCascade(prepared,volumes:cascadeWorking,model:model)
            let predictor = try bundle.predictor(model)
            let window = try SlidingWindow(patchSize:model.preprocessing.patch_size,stepFraction:model.preprocessing.step_fraction,
                                           mirrorAxes:options.tta ? model.preprocessing.mirror_axes : [],gaussian:model.preprocessing.gaussian)
            let logits = try window.predict(networkInput,model:predictor,cancellation:cancellation) { done,total in progress?(model.name,done,total) }
            let prediction = try Preprocessing.restore(logits,properties:prepared.properties,plan:model.preprocessing,channelLabels:model.channel_labels)
            guard prediction.shape == combined.shape else { throw TSError.invalid("Restored model geometry mismatch") }
            // Later parts overwrite overlapping foreground, matching the sequential part-combination contract.
            for i in 0..<combined.count where prediction.values[i] > 0 { combined.values[i] = prediction.values[i] }
            executed.append(model.name)
            let properties = try JSONSerialization.jsonObject(with:JSONEncoder().encode(prepared.properties)) as! [String:Any]
            geometry.append(["model":model.name,"preprocessing":properties,"fold_count":model.folds.count,"input_channels":networkInput.shape[1]])
        }
        if let labels = manifest.largest_components, !labels.isEmpty {
            combined = try Morphology.filterLabels(combined,labelIDs:labels,largest:true)
        }
        if working[0].data.shape != canonicalReference.data.shape {
            combined = try Resampling.resize(combined,shape:canonicalReference.data.shape,order:0)
        }
        if manifest.canonical {
            let old = try croppedReference.affine.orientation()
            combined = try combined.transposed(old.map(\.axis)).flipped(axes:(0..<3).filter { old[$0].sign < 0 })
        }
        if let cropBounds {
            combined = try Cropping.undo(Volume(data:combined,affine:croppedReference.affine),referenceShape:reference.data.shape,
                referenceAffine:reference.affine,bounds:cropBounds).data
        }
        for mask in outsideMasks {
            for i in 0..<combined.count where mask.values[i] == 0 { combined.values[i] = 0 }
        }
        guard combined.shape == reference.data.shape else { throw TSError.invalid("Final geometry does not match original image") }
        combined = try combined.mapped { selected[Int($0)] == nil ? 0 : $0 }
        let segmentation = Volume(data:combined,affine:reference.affine,labels:selected)
        let statistics = options.statistics ? try Statistics.basic(segmentation:combined,image:reference,mapping:selected,
            excludeBorder:options.excludeBorder,metric:options.statisticsMetric,normalize:options.normalizedIntensities) : nil
        var provenance: [String:Any] = [
            "format":"ts-swift-provenance-v1","run_id":UUID().uuidString,"backend":"swift-native","python_runtime":false,
            "task":options.task,"profile":profile,"input_shape":reference.data.shape,"input_spacing":reference.affine.spacing,
            "input_affine":reference.affine.values,"bundle_sha256":bundle.manifestHash,"models_executed":executed,
            "sources":options.sourceMetadata,"model_properties":geometry,"tta":options.tta,"device":"cpu","output_files":[String](),
            "complete_totalsegmentator_replacement":false,"clinical_validation":false,
            "dependencies":dependencyReports,"empty_crop":emptyCrop,"task_crop_bbox":cropBounds as Any? ?? NSNull(),"output_format":options.outputFormat,
            "precision":"float32 preprocessing; float64 network kernels",
            "convolution_backend":NeuralKernels.convolutionBackendDescription,
            "artifact_hashes_verified":manifest.artifact_sha256 != nil]
        try cancellation?.check()
        if let output = options.output {
            let singleFile = options.multilabel || options.outputFormat != "nifti"
            let files = singleFile ? [output.lastPathComponent] : selected.keys.sorted().map { selected[$0]!+".nii.gz" }
            provenance["output_files"] = files
            var dicomData: Data?
            if options.outputFormat != "nifti" {
                let labels = try selected.map { try DICOMLabel(index:$0.key,name:$0.value) }
                let geometry = try DICOMSegmentationReference(volume:segmentation,directory:options.referenceDirectory!,labels:labels)
                let (bytes,report) = try options.outputFormat == "rtstruct" ? RTStructureSet.encode(geometry) : DICOMSegmentation.encode(geometry)
                dicomData = bytes; provenance["dicom_export"] = report; provenance["dicom_sha256"] = SHA256.hex(bytes)
            }
            try SegmentationOutput.write(segmentation:segmentation,statistics:statistics,provenance:provenance,
                destination:output,multilabel:options.multilabel,cancellation:cancellation,format:options.outputFormat,dicomData:dicomData)
        }
        return SegmentationResult(segmentation:segmentation,statistics:statistics,provenance:provenance)
    }
}
