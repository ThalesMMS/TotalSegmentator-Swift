import Foundation

/// CPU pipeline contract carried by the offline MLX bundle. Weight validation
/// belongs to the backend; this contract prevents unsupported preprocessing.
public struct CompactTaskConfiguration: Decodable, Sendable {
    public struct OuterResampling: Decodable, Sendable {
        public let spacing: [Double]
        public let order: Int
        public let dtype: String
        public let restoreLabelsOrder: Int
    }
    public let format: String
    public let datasetID: Int
    public let task: String
    public let profile: String
    public let dtype: String
    public let weightsSHA256: String
    public let outputChannels: Int
    public let patchSize: [Int]
    public let canonicalOrientation: String
    public let preprocessing: PreprocessingPlan
    public let outerResampling: OuterResampling
    private let labels: [String: String]

    public var labelNames: [Int: String] {
        Dictionary(uniqueKeysWithValues: labels.compactMap { key, value in
            guard let id = Int(key), id > 0 else { return nil }
            return (id, value)
        })
    }

    public static func read(from directory: URL) throws -> Self {
        let result = try JSONDecoder().decode(Self.self, from: Data(contentsOf: directory.appendingPathComponent("mlx-manifest.json")))
        try result.preprocessing.validate()
        try NNUNetResampling.validateSpacing(result.outerResampling.spacing)
        guard result.format == "ts-mlx-bundle-v1", result.datasetID == 297,
              result.task == "total", result.profile == "fast", result.canonicalOrientation == "RAS",
              ["float32", "float16"].contains(result.dtype), result.outputChannels == 118,
              result.weightsSHA256.count == 64, result.weightsSHA256.allSatisfy(\.isHexDigit),
              result.labels.count == 118, Set(result.labels.keys) == Set((0..<118).map(String.init)),
              result.patchSize == [112, 112, 128], result.preprocessing.patch_size == result.patchSize,
              result.preprocessing.mirror_axes.isEmpty, result.preprocessing.gaussian,
              result.preprocessing.step_fraction == 0.5, result.outerResampling.order == 1,
              result.outerResampling.dtype == "int32", result.outerResampling.restoreLabelsOrder == 0 else {
            throw TSError.unsupported("Expected the reviewed total-fast Dataset297 bundle without mirroring")
        }
        return result
    }

    public func prepare(_ source: ScalarVolumeView, cancellation: CancellationToken? = nil) throws -> CompactPreparedVolume {
        try CompactPreprocessing.prepare(source, plan: preprocessing, outerSpacing: outerResampling.spacing,
                                         outerOrder: outerResampling.order, outerInt32: outerResampling.dtype == "int32",
                                         cancellation: cancellation)
    }

    public func segment(_ prepared: CompactPreparedVolume, scratchDirectory: URL,
                        predict: CompactPatchPrediction,
                        progress: @Sendable (Int, Int) -> Void = { _, _ in }) async throws -> LabelVolume {
        let labels = try await CompactSlidingWindow.predict(prepared.image, patchDHW: patchSize,
            stepFraction: preprocessing.step_fraction, channelLabels: Array(0..<outputChannels),
            scratchDirectory: scratchDirectory, predict: predict, progress: progress)
        try Task.checkCancellation()
        return try CompactLabelRestoration.restore(labels, prepared: prepared, labels: labelNames)
    }
}
