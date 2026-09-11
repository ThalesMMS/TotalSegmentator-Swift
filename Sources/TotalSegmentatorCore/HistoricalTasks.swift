import Foundation

/// Reviewed recipes for the repository's reference backend, NOT the installed 2.18 runtime.
/// Model files must still be supplied, converted and tested; a recipe is not a weight artifact.
public enum HistoricalTasks {
    public static let reference = "historical-b9e0de6"
    public static let commit = "b9e0de67059799e93e63a9f09bbfd99a300312d9"

    public static func recipe(task: String, profile: String, reference requested: String) throws -> [String:Any] {
        guard requested == reference else {
            throw TSError.unsupported("Unknown backend reference; only \(reference) has reviewed recipes")
        }
        guard ["total","total_mr"].contains(task), ["standard","fast","fastest"].contains(profile) else {
            throw TSError.unsupported("Historical recipes support total/total_mr with standard, fast or fastest profiles only")
        }
        let catalog = try LabelCatalog()
        let labels = try catalog.map(task)
        let spacing = profile == "standard" ? 1.5 : (profile == "fast" ? 3.0 : 6.0)
        let trainer = task == "total_mr" ? "nnUNetTrainer_2000epochs_NoMirroring" :
            (profile == "standard" ? "nnUNetTrainerNoMirroring" : "nnUNetTrainer_4000epochs_NoMirroring")
        let datasets: [Int]
        let ranges: [[Int]]
        if profile == "standard" {
            datasets = task == "total" ? [291,292,293,294,295] : [850,851]
            ranges = task == "total" ? [[1,24],[25,50],[51,68],[69,91],[92,117]] : [[1,29],[30,50]]
        } else {
            datasets = [task == "total" ? (profile == "fast" ? 297 : 298) : (profile == "fast" ? 852 : 853)]
            ranges = [[1,labels.count]]
        }
        func strings(_ map: [Int:String]) -> [String:String] {
            Dictionary(uniqueKeysWithValues:map.map { (String($0.key),$0.value) })
        }
        var parts = [[String:Any]]()
        for (dataset,range) in zip(datasets,ranges) {
            let local = try LabelCatalog.select(labels,first:range[0],last:range[1])
            parts.append(["dataset_id":dataset,"name":"dataset_\(dataset)","labels":strings(local)])
        }
        return ["format":"ts-swift-historical-recipe-v1","reference":reference,"upstream_commit":commit,
                "source":"ThalesMMS/TotalSegmentator-OsiriX-Horos-Plugin-dev/totalsegmentator/python_api.py",
                "task":task,"profile":profile,"trainer":trainer,"configuration":"3d_fullres","folds":["0"],
                "canonical":true,"outer_spacing":[spacing,spacing,spacing],"outer_int32":true,
                "step_fraction":task == "total" && profile == "standard" ? 0.8 : 0.5,
                "labels":strings(labels),"parts":parts,"inference_validated":false,
                "installed_backend_2_18_compatible":false]
    }
}
