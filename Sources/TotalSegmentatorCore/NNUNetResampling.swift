// Native adaptation of the nnU-Net resampling contract (see NOTICE and docs/SOURCES.md).
import Foundation

public struct NNUNetResampling: Codable, Sendable {
    public var backend: String?
    public var mode: String?
    public var aniso_axis_mode: String?
    public var memefficient_seg_resampling: Bool?
    public var order: Int
    public var order_z: Int
    public var separate_z: String
    public var anisotropy_threshold: Double

    public init(order: Int = 3, orderZ: Int = 0, separateZ: String = "auto", threshold: Double = 3) {
        self.order = order; order_z = orderZ; separate_z = separateZ; anisotropy_threshold = threshold
    }
    public func validate() throws {
        guard backend == nil || backend == "spline" || backend == "torch" else { throw TSError.unsupported("Unknown resampling backend") }
        if backend == "torch" {
            guard ["linear","nearest","nearest-exact"].contains(mode ?? "linear"),
                  ["linear","nearest","nearest-exact"].contains(aniso_axis_mode ?? "nearest-exact") else {
                throw TSError.unsupported("Unsupported torch resampling mode")
            }
        }
        guard (0...5).contains(order), (0...5).contains(order_z),
              ["auto","always","never"].contains(separate_z), anisotropy_threshold > 0,
              anisotropy_threshold.isFinite else { throw TSError.invalid("Invalid nnU-Net resampling settings") }
    }
    public func separateAxis(current: [Double], target: [Double]) throws -> Int? {
        try validate(); try Self.validateSpacing(current); try Self.validateSpacing(target)
        if separate_z == "never" { return nil }
        let spacing: [Double]
        if separate_z == "always" || current.max()! / current.min()! > anisotropy_threshold { spacing = current }
        else if target.max()! / target.min()! > anisotropy_threshold { spacing = target }
        else { return nil }
        let axes = (0..<3).filter { spacing[$0] == spacing.max()! }
        return axes.count == 1 ? axes[0] : nil
    }
    public static func validateSpacing(_ spacing: [Double]) throws {
        guard spacing.count == 3, spacing.allSatisfy({ $0 > 0 && $0.isFinite }) else {
            throw TSError.invalid("Expected three finite positive voxel spacings")
        }
    }
    public static func shape(_ old: [Int], current: [Double], target: [Double]) throws -> [Int] {
        try validateSpacing(current); try validateSpacing(target)
        guard old.count == 3 else { throw TSError.invalid("Expected three spatial dimensions") }
        let shape = try (0..<3).map { axis -> Int in
            let value = (Double(old[axis]) * current[axis] / target[axis]).rounded(.toNearestOrEven)
            guard value >= 1, value < Double(Int.max) else { throw TSError.invalid("Resampling produces an empty or oversized axis") }
            return Int(value)
        }
        _ = try checkedCount(shape); return shape
    }
    /// CDHW input/output; half-pixel coordinates, edge extension and per-channel clipping.
    public func resample(_ data: Tensor, shape: [Int], current: [Double], target: [Double],
                         isSegmentation: Bool = false) throws -> Tensor {
        try validate()
        guard data.rank == 4, shape.count == 3, data.values.allSatisfy(\.isFinite) else {
            throw TSError.invalid("nnU-Net resampling expects finite [C,D,H,W]")
        }
        _ = try checkedCount(shape)
        let axis = try separateAxis(current:current,target:target)
        let oldShape = Array(data.shape.dropFirst())
        if oldShape == shape { return data }
        if backend == "torch" {
            return try TorchResampling.resample(data,shape:shape,axis:axis,mode:mode ?? "linear",
                axisMode:aniso_axis_mode ?? "nearest-exact",isSegmentation:isSegmentation,
                memoryEfficient:memefficient_seg_resampling ?? false)
        }
        var output = try Tensor(shape:[data.shape[0]] + shape)
        let oldCount = oldShape.reduce(1,*)
        for channel in 0..<data.shape[0] {
            let input = try Tensor(shape:oldShape,values:Array(data.values[channel*oldCount..<(channel+1)*oldCount]))
            let result: Tensor
            if let axis {
                // Clip each 2D slice separately, not to the extrema of the whole volume.
                var middleShape = shape; middleShape[axis] = oldShape[axis]
                var middle = try Tensor(shape:middleShape)
                for slice in 0..<oldShape[axis] {
                    var bounds = oldShape.map { [0,$0] }; bounds[axis] = [slice,slice+1]
                    let planeShape = (0..<3).filter { $0 != axis }.map { oldShape[$0] }
                    let plane = try input.cropped(bounds).reshaped(planeShape)
                    let target2D = (0..<3).filter { $0 != axis }.map { shape[$0] }
                    let resized = try Self.resize(plane,shape:target2D,order:order,isSegmentation:isSegmentation,threshold:0.5,inclusive:true,clip:true)
                    var slabShape = shape; slabShape[axis] = 1
                    var start = [0,0,0]; start[axis] = slice
                    try middle.insert(resized.reshaped(slabShape),at:start)
                }
                // The through-plane pass uses map_coordinates: no intensity clipping.
                result = try Self.resize(middle,shape:shape,order:order_z,isSegmentation:isSegmentation,
                                         threshold:0.5,inclusive:false,clip:false)
            } else {
                result = try Self.resize(input,shape:shape,order:order,isSegmentation:isSegmentation,threshold:0.5,inclusive:true,clip:true)
            }
            try output.insert(result.reshaped([1]+shape),at:[channel,0,0,0])
        }
        return output
    }
    private static func resize(_ input: Tensor, shape: [Int], order: Int, isSegmentation: Bool,
                               threshold: Double, inclusive: Bool, clip: Bool) throws -> Tensor {
        if input.shape == shape { return input }
        if isSegmentation && order > 0 {
            var output = try Tensor(shape:shape)
            for label in Set(input.values).sorted() {
                let binary = try input.mapped { $0 == label ? 1 : 0 }
                let resized = try Resampling.resize(binary,shape:shape,order:order,gridMode:true)
                for i in 0..<output.count where inclusive ? resized.values[i] >= threshold : resized.values[i] > threshold {
                    output.values[i] = label
                }
            }
            return output
        }
        let output = try Resampling.resize(input,shape:shape,order:order,gridMode:true)
        if clip {
            let low = input.values.min()!, high = input.values.max()!
            return try output.mapped { min(high,max(low,$0)) }
        }
        return output
    }
}
