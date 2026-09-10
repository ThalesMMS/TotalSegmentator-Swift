// Native inference preprocessing; nnU-Net semantic references listed in docs/SOURCES.md.
import Foundation

public struct ChannelNormalization: Codable, Sendable {
    public var scheme: String
    public var use_mask: Bool
    public var mean: Double?
    public var std: Double?
    public var lower: Double?
    public var upper: Double?

    public func validate() throws {
        guard ["CTNormalization","ZScoreNormalization","NoNormalization","RescaleTo01Normalization","RGBTo01Normalization"].contains(scheme) else {
            throw TSError.unsupported("Normalization scheme \(scheme)")
        }
        if scheme == "CTNormalization" {
            guard let mean, let std, let lower, let upper, [mean,std,lower,upper].allSatisfy(\.isFinite),
                  std >= 0, lower <= upper else { throw TSError.invalid("CT normalization needs training mean/std/clip percentiles") }
        }
    }
}

public struct PreprocessingPlan: Codable, Sendable {
    public var spacing: [Double]
    public var transpose_forward: [Int]
    public var patch_size: [Int]
    public var normalizations: [ChannelNormalization]
    public var data_resampling: NNUNetResampling
    public var logits_resampling: NNUNetResampling
    public var mirror_axes: [Int]
    public var step_fraction: Double
    public var gaussian: Bool

    public func validate() throws {
        try NNUNetResampling.validateSpacing(spacing)
        guard transpose_forward.sorted() == [0,1,2], patch_size.count == 3, !normalizations.isEmpty else {
            throw TSError.invalid("Invalid 3D nnU-Net plan")
        }
        _ = try checkedCount(patch_size)
        for settings in normalizations { try settings.validate() }
        try data_resampling.validate(); try logits_resampling.validate()
        _ = try SlidingWindow(patchSize:patch_size,stepFraction:step_fraction,mirrorAxes:mirror_axes,gaussian:gaussian)
    }
    public var transposeBackward: [Int] { (0..<3).map { transpose_forward.firstIndex(of:$0)! } }
}

public struct PreprocessingProperties: Codable, Sendable {
    public let original_shape: [Int]
    public let transposed_shape: [Int]
    public let cropped_shape: [Int]
    public let resampled_shape: [Int]
    public let original_spacing: [Double]
    public let bbox: [[Int]]
}
public struct PreparedInput: Sendable {
    public let data: Tensor
    public let properties: PreprocessingProperties
}

public enum Preprocessing {
    /// Union of nonzero channels, followed by six-connected hole filling.
    public static func nonzeroMask(_ channels: Tensor) throws -> Tensor {
        guard channels.rank == 4 else { throw TSError.invalid("Nonzero mask requires [C,D,H,W]") }
        let shape = Array(channels.shape.dropFirst())
        var mask = try Tensor(shape:shape)
        for channel in 0..<channels.shape[0] {
            for i in 0..<mask.count where channels.values[channel*mask.count+i] != 0 { mask.values[i] = 1 }
        }
        var exterior = [Bool](repeating:false,count:mask.count)
        var queue = [Int](); queue.reserveCapacity(mask.count)
        for i in 0..<mask.count where mask.values[i] == 0 {
            let coords = mask.index(i)
            if (0..<3).contains(where:{ coords[$0] == 0 || coords[$0] == shape[$0]-1 }) {
                exterior[i] = true; queue.append(i)
            }
        }
        var cursor = 0
        while cursor < queue.count {
            let i = queue[cursor]; cursor += 1
            let coords = mask.index(i)
            for axis in 0..<3 { for direction in [-1,1] {
                let x = coords[axis]+direction
                if x < 0 || x >= shape[axis] { continue }
                let j = i+direction*mask.strides[axis]
                if mask.values[j] == 0 && !exterior[j] { exterior[j] = true; queue.append(j) }
            } }
        }
        for i in 0..<mask.count where !exterior[i] { mask.values[i] = 1 }
        return mask
    }
    public static func normalize(_ input: Tensor, settings: [ChannelNormalization], mask provided: Tensor? = nil) throws -> Tensor {
        guard input.rank == 4, input.shape[0] == settings.count, input.values.allSatisfy({ $0.isFinite && Float($0).isFinite }) else {
            throw TSError.invalid("Normalization needs finite float32-compatible [C,D,H,W] and one scheme per channel")
        }
        let mask = try provided ?? nonzeroMask(input)
        guard mask.shape == Array(input.shape.dropFirst()) else { throw TSError.invalid("Normalization mask shape mismatch") }
        var output = try input.mapped { Double(Float($0)) }
        for (channel, setting) in settings.enumerated() {
            try setting.validate()
            let start = channel*mask.count
            let values = Array(output.values[start..<start+mask.count])
            switch setting.scheme {
            case "NoNormalization": break
            case "CTNormalization":
                let mean = Float(setting.mean!), denominator = max(Float(setting.std!),1e-8)
                for i in 0..<mask.count {
                    let clipped = Float(min(setting.upper!,max(setting.lower!,values[i])))
                    output.values[start+i] = Double((clipped-mean)/denominator)
                }
            case "ZScoreNormalization":
                let indices = (0..<mask.count).filter { !setting.use_mask || mask.values[$0] != 0 }
                guard !indices.isEmpty else { throw TSError.invalid("Cannot normalize an empty foreground mask") }
                let mean = Float(indices.reduce(0.0) { $0+values[$1] } / Double(indices.count))
                let variance = indices.reduce(0.0) { $0+pow(values[$1]-Double(mean),2) } / Double(indices.count)
                let denominator = max(Float(sqrt(variance)),1e-8)
                for i in indices { output.values[start+i] = Double((Float(values[i])-mean)/denominator) }
            case "RescaleTo01Normalization":
                let low = Float(values.min()!), high = Float(values.max()!)
                let denominator = max(high-low,1e-8)
                for i in 0..<mask.count { output.values[start+i] = Double((Float(values[i])-low)/denominator) }
            case "RGBTo01Normalization":
                guard values.allSatisfy({ $0 >= 0 && $0 <= 255 }) else { throw TSError.invalid("RGB normalization expects values in [0,255]") }
                for i in 0..<mask.count { output.values[start+i] = Double(Float(values[i])/255) }
            default: throw TSError.unsupported("Normalization \(setting.scheme)")
            }
        }
        guard output.values.allSatisfy(\.isFinite) else { throw TSError.invalid("Normalization produced nonfinite values") }
        return output
    }
    /// Input channels are NIfTI XYZ volumes sharing one geometry.
    public static func prepare(_ images: [Volume], plan: PreprocessingPlan) throws -> PreparedInput {
        try plan.validate()
        guard let reference = images.first, images.count == plan.normalizations.count,
              reference.data.rank == 3 else { throw TSError.invalid("Input channel count/rank does not match plan") }
        _ = try reference.affine.inverse()
        var channels = [Tensor]()
        for image in images {
            guard image.data.shape == reference.data.shape,
                  zip(image.affine.values,reference.affine.values).allSatisfy({ abs($0-$1) <= 1e-5 }),
                  image.data.values.allSatisfy({ $0.isFinite && Float($0).isFinite }) else {
                throw TSError.invalid("Input channels need matching geometry and finite float32 voxels")
            }
            let transposed = try image.data.transposed([2,1,0]).transposed(plan.transpose_forward).mapped { Double(Float($0)) }
            channels.append(try transposed.reshaped([1]+transposed.shape))
        }
        let data = try Tensor.concatenate(channels,axis:0)
        let mask = try nonzeroMask(data)
        guard mask.values.contains(1) else { throw TSError.invalid("Cannot crop an entirely zero input") }
        let bbox = try Cropping.boundingBox(mask,outsideValue:0,addon:[0,0,0])
        let crop = try data.cropped([[0,data.shape[0]]]+bbox)
        let croppedMask = try mask.cropped(bbox)
        let normalized = try normalize(crop,settings:plan.normalizations,mask:croppedMask)
        let reversedSpacing = Array(reference.affine.spacing.reversed())
        let current = plan.transpose_forward.map { reversedSpacing[$0] }
        let croppedShape = Array(crop.shape.dropFirst())
        let newShape = try NNUNetResampling.shape(croppedShape,current:current,target:plan.spacing)
        let resized = try plan.data_resampling.resample(normalized,shape:newShape,current:current,target:plan.spacing).mapped { Double(Float($0)) }
        let properties = PreprocessingProperties(original_shape:reference.data.shape,transposed_shape:Array(data.shape.dropFirst()),
            cropped_shape:croppedShape,resampled_shape:newShape,original_spacing:current,bbox:bbox)
        return try PreparedInput(data:resized.reshaped([1]+resized.shape),properties:properties)
    }
    /// Resample logits BEFORE argmax, then undo crop and transpose without interpolating labels.
    public static func restore(_ logits: Tensor, properties: PreprocessingProperties, plan: PreprocessingPlan,
                               channelLabels: [Int]) throws -> Tensor {
        guard logits.rank == 5, logits.shape[0] == 1, logits.shape[1] == channelLabels.count,
              Array(logits.shape.dropFirst(2)) == properties.resampled_shape else {
            throw TSError.invalid("Prediction shape/classes do not match model plan")
        }
        let channels = try logits.reshaped(Array(logits.shape.dropFirst()))
        let resized = try plan.logits_resampling.resample(channels,shape:properties.cropped_shape,current:plan.spacing,target:properties.original_spacing)
        let winner = try SlidingWindow.argmax(resized.reshaped([1]+resized.shape))
        let labels = try winner.mapped { Double(channelLabels[Int($0)]) }
        var restored = try Tensor(shape:properties.transposed_shape)
        try restored.insert(labels,at:properties.bbox.map { $0[0] })
        return try restored.transposed(plan.transposeBackward).transposed([2,1,0])
    }
}
