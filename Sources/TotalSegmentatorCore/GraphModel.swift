import Foundation

public protocol PatchPredictor {
    func predict(_ input: Tensor, cancellation: CancellationToken?) throws -> Tensor
}

/// Inference-only graph exported from an eval-mode PyTorch network.
/// This is a frozen-network runtime, NOT nnU-Net's task/configuration/preprocessing manager.
public final class GraphModel: PatchPredictor {
    private let nodes: [[String:Any]]
    private let inputName: String
    private let outputName: String
    private let weights: [String:Tensor]
    public init(directory: URL) throws {
        let bytes = try Data(contentsOf:directory.appendingPathComponent("graph.json"))
        guard let graph = try JSONSerialization.jsonObject(with:bytes) as? [String:Any],
              graph["format"] as? String == "ts-swift-graph-v1",
              let nodes = graph["nodes"] as? [[String:Any]],
              let input = graph["input"] as? String, let output = graph["output"] as? String else { throw TSError.io("Invalid native graph manifest") }
        self.nodes = nodes; inputName = input; outputName = output
        weights = try SafeTensors.read(directory.appendingPathComponent("weights.safetensors"))
        var seen = Set([input])
        for node in nodes {
            guard let name = node["name"] as? String, !seen.contains(name), let inputs = node["inputs"] as? [String],
                  inputs.allSatisfy({ seen.contains($0) }), node["op"] is String else { throw TSError.invalid("Graph is not a topologically ordered DAG") }
            seen.insert(name)
        }
        guard seen.contains(output) else { throw TSError.invalid("Graph output does not exist") }
    }
    public func predict(_ input: Tensor, cancellation: CancellationToken? = nil) throws -> Tensor {
        guard input.rank == 5, input.values.allSatisfy(\.isFinite) else { throw TSError.invalid("Graph input must be finite NCDHW") }
        var values = [inputName:input]
        var remaining = [String:Int]()
        for node in nodes { for name in node["inputs"] as! [String] { remaining[name,default:0] += 1 } }
        remaining[outputName,default:0] += 1
        for node in nodes {
            try cancellation?.check()
            let name = node["name"] as! String, op = node["op"] as! String, sources = node["inputs"] as! [String]
            let inputs = try sources.map { source -> Tensor in
                guard let value = values[source] else { throw TSError.invalid("Missing graph value \(source)") }; return value
            }
            let output = try evaluate(op,node,inputs,cancellation)
            guard output.values.allSatisfy(\.isFinite) else { throw TSError.invalid("Nonfinite neural output at \(name)") }
            values[name] = output
            for source in sources {
                remaining[source,default:0] -= 1
                if remaining[source] == 0 { values.removeValue(forKey:source) }
            }
        }
        guard let output = values[outputName] else { throw TSError.invalid("Missing graph output") }
        return output
    }
    private func parameter(_ node: [String:Any], _ key: String, required: Bool = false) throws -> Tensor? {
        guard let name = node[key] as? String else {
            if required { throw TSError.invalid("Missing model parameter \(key)") }; return nil
        }
        guard let tensor = weights[name] else { throw TSError.invalid("Unknown model tensor \(name)") }; return tensor
    }
    private func evaluate(_ op: String, _ node: [String:Any], _ inputs: [Tensor], _ cancellation: CancellationToken?) throws -> Tensor {
        guard let x = inputs.first else { throw TSError.invalid("Graph node without input") }
        func triple(_ key: String, _ fallback: [Int]) -> [Int] { node[key] as? [Int] ?? fallback }
        switch op {
        case "conv3d","conv_transpose3d":
            return try NeuralKernels.convolution(x,weight:parameter(node,"weight",required:true)!,bias:parameter(node,"bias"),
                stride:triple("stride",[1,1,1]),padding:triple("padding",[0,0,0]),dilation:triple("dilation",[1,1,1]),
                groups:node["groups"] as? Int ?? 1,transposed:op == "conv_transpose3d",outputPadding:triple("output_padding",[0,0,0]),cancellation:cancellation)
        case "instance_norm","batch_norm":
            return try NeuralKernels.normalization(x,weight:parameter(node,"weight"),bias:parameter(node,"bias"),
                mean:parameter(node,"mean",required:op == "batch_norm"),variance:parameter(node,"variance",required:op == "batch_norm"),epsilon:node["epsilon"] as? Double ?? 1e-5)
        case "relu": return try x.mapped { max(0,$0) }
        case "leaky_relu": let slope = node["negative_slope"] as? Double ?? 0.01; return try x.mapped { $0 >= 0 ? $0 : slope*$0 }
        case "sigmoid": return try x.mapped { $0 >= 0 ? 1/(1+exp(-$0)) : exp($0)/(1+exp($0)) }
        case "tanh": return try x.mapped { tanh($0) }
        case "identity": return x
        case "softmax": return try NeuralKernels.softmax(x,axis:node["axis"] as? Int ?? 1)
        case "add","mul":
            if inputs.count == 1, let scalar = node["scalar"] as? Double { return try x.mapped { op == "add" ? $0+scalar : $0*scalar } }
            guard inputs.count == 2, x.shape == inputs[1].shape else { throw TSError.unsupported("Broadcast arithmetic in frozen graph") }
            return try Tensor(shape:x.shape,values:zip(x.values,inputs[1].values).map { op == "add" ? $0+$1 : $0*$1 })
        case "cat": return try Tensor.concatenate(inputs,axis:node["axis"] as? Int ?? 1)
        case "max_pool3d","avg_pool3d":
            return try NeuralKernels.pool(x,kernel:triple("kernel",[2,2,2]),stride:triple("stride",[2,2,2]),padding:triple("padding",[0,0,0]),maximum:op == "max_pool3d",countIncludePad:node["count_include_pad"] as? Bool ?? true)
        default: throw TSError.unsupported("Neural graph operator \(op)")
        }
    }
}
