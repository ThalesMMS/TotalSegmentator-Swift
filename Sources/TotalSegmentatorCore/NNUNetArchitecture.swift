// Direct inference graph construction from declared nnU-Net/DNA architecture metadata.
// No module imports, arbitrary trainer code, Python execution or pickle deserialization.
import Foundation

public struct PlainUNetSpecification: Codable, Sendable {
    public var architecture: String
    public var input_channels: Int
    public var num_classes: Int
    public var features_per_stage: [Int]
    public var kernel_sizes: [[Int]]
    public var strides: [[Int]]
    public var n_conv_per_stage: [Int]
    public var n_blocks_per_stage: [Int]?
    public var stem_channels: Int?
    public var n_conv_per_stage_decoder: [Int]
    public var conv_bias: Bool
    public var norm: String
    public var norm_affine: Bool
    public var norm_track_running_stats: Bool
    public var norm_epsilon: Double
    public var nonlinearity: String
    public var negative_slope: Double
    public var nonlin_first: Bool
    public var dropout: Bool

    public func validate() throws {
        let count = features_per_stage.count
        guard ["PlainConvUNet","ResidualEncoderUNet"].contains(architecture) else { throw TSError.unsupported("Direct architecture import: \(architecture)") }
        guard count >= 2, count <= 12, input_channels > 0, input_channels <= 1024,
              num_classes >= 2, num_classes <= 65536,
              features_per_stage.allSatisfy({ $0 > 0 && $0 <= 65536 }),
              encoderDepths.count == count, n_conv_per_stage_decoder.count == count-1,
              (encoderDepths+n_conv_per_stage_decoder).allSatisfy({ $0 > 0 && $0 <= 128 }),
              kernel_sizes.count == count, strides.count == count,
              kernel_sizes.allSatisfy({ $0.count == 3 && $0.allSatisfy({ $0 > 0 && $0 <= 31 && $0 % 2 == 1 }) }),
              strides.allSatisfy({ $0.count == 3 && $0.allSatisfy({ $0 > 0 && $0 <= 32 }) }),
              strides[0] == [1,1,1] else { throw TSError.invalid("Invalid/unsupported 3D U-Net architecture") }
        if architecture == "ResidualEncoderUNet" {
            guard !nonlin_first, (stem_channels ?? features_per_stage[0]) > 0,
                  (stem_channels ?? features_per_stage[0]) <= 65536 else { throw TSError.invalid("Unsupported residual stem/nonlinearity order") }
        }
        guard ["none","instance","batch"].contains(norm), norm_epsilon > 0, norm_epsilon.isFinite,
              ["none","relu","leaky_relu"].contains(nonlinearity), negative_slope.isFinite,
              norm != "batch" || norm_track_running_stats else { throw TSError.invalid("Invalid inference normalization/nonlinearity") }
    }
    public var encoderDepths: [Int] { architecture == "ResidualEncoderUNet" ? (n_blocks_per_stage ?? []) : n_conv_per_stage }
    public func validatePatch(_ patch: [Int]) throws {
        try validate()
        guard patch.count == 3 else { throw TSError.invalid("Expected 3D patch") }
        _ = try checkedCount(patch)
        var spatial = patch
        for stage in strides.indices {
            for axis in 0..<3 {
                guard spatial[axis] > 0, spatial[axis] % strides[stage][axis] == 0 else {
                    throw TSError.invalid("Patch is not divisible by the encoder strides")
                }
                spatial[axis] /= strides[stage][axis]
            }
            if norm == "instance" && !norm_track_running_stats && spatial.reduce(1,*) <= 1 {
                throw TSError.invalid("Instance normalization needs more than one spatial voxel at every stage")
            }
        }
    }
}

public final class NNUNetArchitecture {
    private let specification: PlainUNetSpecification
    private let weights: [String:Tensor]
    private var used = Set<String>()
    private var nodes = [[String:Any]]()
    private var current = "input"
    private init(_ specification: PlainUNetSpecification, weights: [String:Tensor]) {
        self.specification = specification; self.weights = weights
    }
    public static func build(_ specification: PlainUNetSpecification, weights: [String:Tensor], patch: [Int]) throws -> [String:Any] {
        try specification.validatePatch(patch)
        let builder = NNUNetArchitecture(specification,weights:weights)
        return try builder.buildGraph()
    }
    /// Accept known PyTorch aliases only when every supplied alias contains identical weights.
    private func parameter(_ canonical: String, shape: [Int], alternatives: [String] = []) throws -> String {
        var candidates = [canonical]+alternatives
        for key in candidates where key.hasPrefix("encoder.") { candidates.append("decoder."+key) }
        let present = candidates.filter { weights[$0] != nil }
        guard let selected = present.first else { throw TSError.invalid("Missing checkpoint tensor \(canonical)") }
        let reference = weights[selected]!
        guard reference.shape == shape else { throw TSError.invalid("Checkpoint tensor shape mismatch: \(selected); expected \(shape), received \(reference.shape)") }
        for key in present {
            guard let tensor = weights[key], tensor.shape == reference.shape, tensor.values == reference.values else {
                throw TSError.invalid("Inconsistent aliased checkpoint tensor: \(key)")
            }
            used.insert(key)
        }
        return selected
    }
    @discardableResult private func emit(_ op: String, _ fields: [String:Any] = [:], inputs: [String]? = nil) -> String {
        let name = "n\(nodes.count)"
        var node = fields; node["op"] = op; node["name"] = name; node["inputs"] = inputs ?? [current]
        nodes.append(node); current = name; return name
    }
    private func convolution(_ prefix: String, input: Int, output: Int, kernel: [Int], stride: [Int],
                             transposed: Bool = false, bias: Bool, aliases: [String] = []) throws {
        let dimensions = (transposed ? [input,output] : [output,input])+kernel
        var fields: [String:Any] = ["weight":try parameter(prefix+".weight",shape:dimensions,alternatives:aliases.map { $0+".weight" }),
            "stride":stride,"padding":transposed ? [0,0,0] : kernel.map { ($0-1)/2 },"dilation":[1,1,1],"groups":1]
        if bias { fields["bias"] = try parameter(prefix+".bias",shape:[output],alternatives:aliases.map { $0+".bias" }) }
        emit(transposed ? "conv_transpose3d" : "conv3d",fields)
    }
    private func activation() {
        if specification.nonlinearity != "none" { emit(specification.nonlinearity,["negative_slope":specification.negative_slope]) }
    }
    private func normalization(_ prefix: String, channels: Int, sequentialIndex: Int) throws {
        let s = specification
        if s.norm == "none" { return }
        let aliases = [prefix+".all_modules.\(sequentialIndex)"]
        var fields: [String:Any] = ["epsilon":s.norm_epsilon]
        if s.norm_affine {
            fields["weight"] = try parameter(prefix+".norm.weight",shape:[channels],alternatives:aliases.map { $0+".weight" })
            fields["bias"] = try parameter(prefix+".norm.bias",shape:[channels],alternatives:aliases.map { $0+".bias" })
        }
        if s.norm_track_running_stats {
            fields["mean"] = try parameter(prefix+".norm.running_mean",shape:[channels],alternatives:aliases.map { $0+".running_mean" })
            fields["variance"] = try parameter(prefix+".norm.running_var",shape:[channels],alternatives:aliases.map { $0+".running_var" })
            let key = fields["variance"] as! String
            guard weights[key]!.values.allSatisfy({ $0 >= 0 }) else { throw TSError.invalid("Negative running variance") }
        }
        emit(s.norm_track_running_stats ? "batch_norm" : "instance_norm",fields)
    }
    private func block(_ prefix: String, input: Int, output: Int, kernel: [Int], stride: [Int],
                       bias: Bool, dropout: Bool, nonlinear: Bool) throws {
        try convolution(prefix+".conv",input:input,output:output,kernel:kernel,stride:stride,bias:bias,
            aliases:[prefix+".all_modules.0"])
        let first = specification.nonlin_first && nonlinear && specification.nonlinearity != "none" && specification.norm != "none"
        if first { activation() }
        try normalization(prefix,channels:output,sequentialIndex:1+(dropout ? 1 : 0)+(first ? 1 : 0))
        if nonlinear && !first { activation() }
    }
    private func stack(_ prefix: String, count: Int, input: Int, output: Int, kernel: [Int], stride: [Int]) throws {
        for index in 0..<count {
            try block(prefix+".convs.\(index)",input:index == 0 ? input : output,output:output,kernel:kernel,
                stride:index == 0 ? stride : [1,1,1],bias:specification.conv_bias,dropout:specification.dropout,nonlinear:true)
        }
    }
    private func residualEncoder() throws -> [String] {
        let s = specification
        var channels = s.stem_channels ?? s.features_per_stage[0]
        try stack("encoder.stem",count:1,input:s.input_channels,output:channels,kernel:s.kernel_sizes[0],stride:[1,1,1])
        var skips = [String]()
        for stage in s.features_per_stage.indices {
            let output = s.features_per_stage[stage]
            for index in 0..<s.encoderDepths[stage] {
                let prefix = "encoder.stages.\(stage).blocks.\(index)", original = current
                let stride = index == 0 ? s.strides[stage] : [1,1,1]
                let downsample = stride != [1,1,1]
                if downsample { emit("avg_pool3d",["kernel":stride,"stride":stride,"padding":[0,0,0],"count_include_pad":true]) }
                if channels != output {
                    try block(prefix+".skip.\(downsample ? 1 : 0)",input:channels,output:output,kernel:[1,1,1],stride:[1,1,1],
                        bias:false,dropout:false,nonlinear:false)
                }
                let skip = current; current = original
                try block(prefix+".conv1",input:channels,output:output,kernel:s.kernel_sizes[stage],stride:stride,
                    bias:s.conv_bias,dropout:s.dropout,nonlinear:true)
                try block(prefix+".conv2",input:output,output:output,kernel:s.kernel_sizes[stage],stride:[1,1,1],
                    bias:s.conv_bias,dropout:false,nonlinear:false)
                emit("add",inputs:[current,skip]); activation(); channels = output
            }
            skips.append(current)
        }
        return skips
    }
    private func buildGraph() throws -> [String:Any] {
        let s = specification, count = s.features_per_stage.count
        var skips = [String]()
        if s.architecture == "ResidualEncoderUNet" { skips = try residualEncoder() }
        else {
            for stage in 0..<count {
                try stack("encoder.stages.\(stage).0",count:s.n_conv_per_stage[stage],
                    input:stage == 0 ? s.input_channels : s.features_per_stage[stage-1],output:s.features_per_stage[stage],
                    kernel:s.kernel_sizes[stage],stride:s.strides[stage])
                skips.append(current)
            }
        }
        for decoder in 0..<(count-1) {
            let encoder = count-2-decoder, channels = s.features_per_stage[encoder]
            try convolution("decoder.transpconvs.\(decoder)",input:s.features_per_stage[encoder+1],output:channels,
                kernel:s.strides[encoder+1],stride:s.strides[encoder+1],transposed:true,bias:s.conv_bias)
            emit("cat",["axis":1],inputs:[current,skips[encoder]])
            try stack("decoder.stages.\(decoder)",count:s.n_conv_per_stage_decoder[decoder],input:2*channels,output:channels,
                      kernel:s.kernel_sizes[encoder],stride:[1,1,1])
            if decoder == count-2 {
                try convolution("decoder.seg_layers.\(decoder)",input:channels,output:s.num_classes,kernel:[1,1,1],stride:[1,1,1],bias:true)
            } else {
                // Training constructs every deep-supervision head, but inference uses only the final head.
                _ = try parameter("decoder.seg_layers.\(decoder).weight",shape:[s.num_classes,channels,1,1,1])
                _ = try parameter("decoder.seg_layers.\(decoder).bias",shape:[s.num_classes])
            }
        }
        let unused = Set(weights.keys).subtracting(used)
        guard unused.isEmpty else { throw TSError.invalid("Unexpected checkpoint tensors: \(unused.sorted().prefix(8))") }
        return ["format":"ts-swift-graph-v1","input":"input","output":current,"input_layout":"NCDHW","nodes":nodes,
                "architecture":s.architecture,"builder":"swift-native","checkpoint_tensors_validated":used.count,
                "inference_only":true,"clinical_validation":false]
    }
}
