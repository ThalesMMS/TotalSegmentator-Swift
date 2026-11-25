//
//  MLXBundlePlans.swift
//  TotalSegmentatorMLXPipeline
//
//  The network and grid a bundle's own `plans.json` declares for its configuration, in either
//  nnU-Net plan format, so the store can check the manifest against it (IsiX issue #2754).
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import TotalSegmentatorMLX

/// The network and grid a bundle's own `plans.json` declares for its configuration, in either nnU-Net plan
/// format, so the store can check the manifest against it (Isis issue #2754).
struct MLXBundlePlans: Equatable {
    let patchSize: [Int]
    let spacing: [Double]
    let featuresPerStage: [Int]
    let convolutionsPerStage: [Int]
    let convolutionsPerDecoderStage: [Int]
    let kernels: [[Int]]
    let strides: [[Int]]

    init(plans data: Data, configuration name: String) throws {
        guard let plans = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let configurations = plans["configurations"] as? [String: Any] else {
            throw MLXSegmentationError.invalidBundle("The bundle's plans.json has no configurations.")
        }
        var configuration: [String: Any] = [:]
        var next: String? = name
        var visited = Set<String>()
        while let current = next {
            guard visited.insert(current).inserted, let level = configurations[current] as? [String: Any] else {
                throw MLXSegmentationError.invalidBundle("The bundle's plans.json does not resolve \(name).")
            }
            configuration.merge(level) { child, _ in child }
            next = level["inherits_from"] as? String
        }
        func value<T>(_ dictionary: [String: Any], _ key: String) throws -> T {
            guard let value = dictionary[key] as? T else {
                throw MLXSegmentationError.invalidBundle("The bundle's plans.json lacks \(key) for \(name).")
            }
            return value
        }
        patchSize = try value(configuration, "patch_size")
        spacing = try value(configuration, "spacing")
        if let architecture = configuration["architecture"] as? [String: Any] {
            let arguments: [String: Any] = try value(architecture, "arch_kwargs")
            featuresPerStage = try value(arguments, "features_per_stage")
            convolutionsPerStage = try value(arguments, "n_conv_per_stage")
            convolutionsPerDecoderStage = try value(arguments, "n_conv_per_stage_decoder")
            kernels = try value(arguments, "kernel_sizes")
            strides = try value(arguments, "strides")
        } else {
            let base: Int = try value(configuration, "UNet_base_num_features")
            let maximum: Int = try value(configuration, "unet_max_num_features")
            convolutionsPerStage = try value(configuration, "n_conv_per_stage_encoder")
            convolutionsPerDecoderStage = try value(configuration, "n_conv_per_stage_decoder")
            kernels = try value(configuration, "conv_kernel_sizes")
            strides = try value(configuration, "pool_op_kernel_sizes")
            featuresPerStage = convolutionsPerStage.indices.map { min(base << $0, maximum) }
        }
    }

    /// Whether `manifest` declares the same network and patch as these plans.
    func matches(_ manifest: MLXModelManifest) -> Bool {
        manifest.patchSize == patchSize && manifest.featuresPerStage == featuresPerStage
            && manifest.convolutionsPerStage == convolutionsPerStage
            && manifest.convolutionsPerDecoderStage == convolutionsPerDecoderStage
            && manifest.kernels == kernels && manifest.strides == strides
    }
}
