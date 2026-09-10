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
        let allLabels = manifest.labelMap
        var selected = allLabels
        if let roiSubset = options.roiSubset {
            guard !roiSubset.isEmpty, Set(roiSubset).count == roiSubset.count,
                  Set(roiSubset).isSubset(of:Set(allLabels.values)) else { throw TSError.invalid("ROI subset contains unknown, repeated or no labels") }
            selected = allLabels.filter { roiSubset.contains($0.value) }
        }
        if let output = options.output { try SegmentationOutput.validateDestination(output,multilabel:options.multilabel,statistics:options.statistics) }
        var canonical = [Volume]()
        for image in images {
            guard image.data.shape == reference.data.shape,
                  zip(image.affine.values,reference.affine.values).allSatisfy({ abs($0-$1) <= 1e-5 }),
                  image.data.values.allSatisfy({ $0.isFinite && Float($0).isFinite }) else {
                throw TSError.invalid("Input channels have nonfinite data or different geometry")
            }
            canonical.append(try manifest.canonical ? image.reoriented() : image)
        }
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
        var combined = try Tensor(shape:working[0].data.shape)
        var executed = [String](), geometry = [[String:Any]]()
        for model in manifest.models {
            if !model.channel_labels.contains(where: { selected[$0] != nil }) { continue }
            try cancellation?.check()
            progress?(model.name,0,1)
            let prepared = try Preprocessing.prepare(working,plan:model.preprocessing)
            let predictor = try bundle.predictor(model)
            let window = try SlidingWindow(patchSize:model.preprocessing.patch_size,stepFraction:model.preprocessing.step_fraction,
                                           mirrorAxes:options.tta ? model.preprocessing.mirror_axes : [],gaussian:model.preprocessing.gaussian)
            let logits = try window.predict(prepared.data,model:predictor,cancellation:cancellation) { done,total in progress?(model.name,done,total) }
            let prediction = try Preprocessing.restore(logits,properties:prepared.properties,plan:model.preprocessing,channelLabels:model.channel_labels)
            guard prediction.shape == combined.shape else { throw TSError.invalid("Restored model geometry mismatch") }
            // Later parts overwrite overlapping foreground, matching the sequential part-combination contract.
            for i in 0..<combined.count where prediction.values[i] > 0 { combined.values[i] = prediction.values[i] }
            executed.append(model.name)
            let properties = try JSONSerialization.jsonObject(with:JSONEncoder().encode(prepared.properties)) as! [String:Any]
            geometry.append(["model":model.name,"preprocessing":properties,"fold_count":model.folds.count])
        }
        if let labels = manifest.largest_components, !labels.isEmpty {
            combined = try Morphology.filterLabels(combined,labelIDs:labels,largest:true)
        }
        if working[0].data.shape != canonicalReference.data.shape {
            combined = try Resampling.resize(combined,shape:canonicalReference.data.shape,order:0)
        }
        if manifest.canonical {
            let old = try reference.affine.orientation()
            combined = try combined.transposed(old.map(\.axis)).flipped(axes:(0..<3).filter { old[$0].sign < 0 })
        }
        guard combined.shape == reference.data.shape else { throw TSError.invalid("Final geometry does not match original image") }
        combined = try combined.mapped { selected[Int($0)] == nil ? 0 : $0 }
        let segmentation = Volume(data:combined,affine:reference.affine,labels:selected)
        let statistics = options.statistics ? try Statistics.basic(segmentation:combined,image:reference,mapping:selected,
            excludeBorder:options.excludeBorder,metric:options.statisticsMetric,normalize:false) : nil
        var provenance: [String:Any] = [
            "format":"ts-swift-provenance-v1","run_id":UUID().uuidString,"backend":"swift-native","python_runtime":false,
            "task":options.task,"profile":profile,"input_shape":reference.data.shape,"input_spacing":reference.affine.spacing,
            "input_affine":reference.affine.values,"bundle_sha256":bundle.manifestHash,"models_executed":executed,
            "sources":options.sourceMetadata,"model_properties":geometry,"tta":options.tta,"device":"cpu","output_files":[String](),
            "complete_totalsegmentator_replacement":false,"clinical_validation":false,
            "precision":"float32 preprocessing; float64 reference network kernels",
            "artifact_hashes_verified":manifest.artifact_sha256 != nil]
        try cancellation?.check()
        if let output = options.output {
            let files = options.multilabel ? [output.lastPathComponent] : selected.keys.sorted().map { selected[$0]!+".nii.gz" }
            provenance["output_files"] = files
            try SegmentationOutput.write(segmentation:segmentation,statistics:statistics,provenance:provenance,
                                         destination:output,multilabel:options.multilabel,cancellation:cancellation)
        }
        return SegmentationResult(segmentation:segmentation,statistics:statistics,provenance:provenance)
    }
}
