import Foundation
import TotalSegmentatorCore
import TotalSegmentatorMLXPipeline

@main
struct Runner {
    static func main() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        guard args.count == 3 else {
            throw TSError.invalid("Usage: ts-mlx-volume-validate MODEL_BUNDLE INPUT.nii.gz OUTPUT_DIRECTORY")
        }
        let bundle = URL(fileURLWithPath: args[0]), inputURL = URL(fileURLWithPath: args[1])
        let output = URL(fileURLWithPath: args[2], isDirectory: true)
        let configuration = try CompactTaskConfiguration.read(from: bundle)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        // Validation-only NIfTI reader; the viewer supplies its existing scalar bytes.
        let input = try NIfTI.read(inputURL)
        let dimensions = try VolumeDimensions(input.data.shape)
        let source = try ScalarVolumeView(dimensions: dimensions, affine: input.affine) { x, y, z in
            input.data.values[(x * dimensions.height + y) * dimensions.depth + z]
        }
        let started = Date()
        let result = try await MLXVolumePipeline.shared.run(source: source, bundleURL: bundle,
            scratchDirectory: output.appendingPathComponent("scratch"), cancellation: CancellationToken(),
            stage: { print("stage=\($0.rawValue)") }, progress: { print("patch=\($0)/\($1)") })
        let filename: String
        let bytes: Data
        switch result.storage {
        case .uint8(let values): filename = "labels.u8"; bytes = Data(values)
        case .uint16(let values): filename = "labels.u16"; bytes = values.withUnsafeBytes { Data($0) }
        }
        try bytes.write(to: output.appendingPathComponent(filename), options: .atomic)
        let report: [String: Any] = ["format": "ts-mlx-volume-result-v1", "shapeXYZ": result.dimensions.xyz,
            "accumulation": "referenceFloat16",
            "networkPrecision": configuration.dtype == "float16" ? "fp16" : "fp32",
            "weightsSHA256": configuration.weightsSHA256,
            "layout": "x-fastest", "affineRAS": result.affine.values, "file": filename,
            "seconds": Date().timeIntervalSince(started), "labelBytes": result.payloadByteCount]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            .write(to: output.appendingPathComponent("result.json"), options: .atomic)
    }
}
