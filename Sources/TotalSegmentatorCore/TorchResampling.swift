// Native CPU implementation of the nnU-Net torch resampling contract.
// Semantic source: MIC-DKFZ/nnUNet resample_torch.py, see docs/SOURCES.md.
import Foundation

public enum TorchResampling {
    /// CDHW, float32 arithmetic, F.interpolate(..., align_corners=False, antialias=False).
    /// Nearest and nearest-exact intentionally use different coordinate conventions.
    public static func interpolate(_ input: Tensor, shape: [Int], mode: String) throws -> Tensor {
        guard input.rank == 4, shape.count == 3,
              ["linear","trilinear","nearest","nearest-exact"].contains(mode),
              input.values.allSatisfy({ $0.isFinite && Float($0).isFinite }) else {
            throw TSError.invalid("Torch interpolation requires finite float32 CDHW and a supported 3D mode")
        }
        _ = try checkedCount(shape)
        let old = Array(input.shape.dropFirst())
        if old == shape { return input }
        var output = try Tensor(shape:[input.shape[0]]+shape)
        let nearest = mode == "nearest" || mode == "nearest-exact"
        let scales = (0..<3).map { Float(old[$0])/Float(shape[$0]) }
        let oldCount = old.reduce(1,*), newCount = shape.reduce(1,*)
        func coordinate(_ index: Int, _ axis: Int) -> (Int,Int,Float) {
            let source = max(0,Float(-0.5).addingProduct(Float(index)+0.5,scales[axis]))
            let low = min(Int(source),old[axis]-1)
            return (low,min(low+1,old[axis]-1),source-Float(low))
        }
        let xs = (0..<shape[0]).map { coordinate($0,0) }
        let ys = (0..<shape[1]).map { coordinate($0,1) }
        let zs = (0..<shape[2]).map { coordinate($0,2) }
        for channel in 0..<input.shape[0] {
            let start = channel*oldCount
            func value(_ x: Int, _ y: Int, _ z: Int) -> Float { Float(input.values[start+(x*old[1]+y)*old[2]+z]) }
            for x in 0..<shape[0] { for y in 0..<shape[1] { for z in 0..<shape[2] {
                let destination = channel*newCount+(x*shape[1]+y)*shape[2]+z
                if nearest {
                    let offset: Float = mode == "nearest-exact" ? 0.5 : 0
                    let index = [x,y,z].enumerated().map { axis,index in min(Int((Float(index)+offset)*scales[axis]),old[axis]-1) }
                    output.values[destination] = Double(value(index[0],index[1],index[2]))
                } else {
                    let (x0,x1,dx) = xs[x], (y0,y1,dy) = ys[y], (z0,z1,dz) = zs[z]
                    let a = (1-dz)*value(x0,y0,z0)+dz*value(x0,y0,z1)
                    let b = (1-dz)*value(x0,y1,z0)+dz*value(x0,y1,z1)
                    let c = (1-dz)*value(x1,y0,z0)+dz*value(x1,y0,z1)
                    let d = (1-dz)*value(x1,y1,z0)+dz*value(x1,y1,z1)
                    output.values[destination] = Double((1-dx)*((1-dy)*a+dy*b)+dx*((1-dy)*c+dy*d))
                }
            } } }
        }
        return output
    }
    /// Matching nnU-Net's two label-resampling policies, including FP16 score quantization.
    public static func simple(_ data: Tensor, shape: [Int], mode: String = "linear",
                              isSegmentation: Bool = false, memoryEfficient: Bool = false) throws -> Tensor {
        if Array(data.shape.dropFirst()) == shape { return data }
        if !isSegmentation { return try interpolate(data,shape:shape,mode:mode) }
        let labels = Set(data.values).sorted()
        guard labels.allSatisfy({ $0.isFinite && $0.rounded() == $0 && $0 >= -128 && $0 <= 32767 }) else {
            throw TSError.invalid("Torch label resampling requires integer labels in [-128,32767]")
        }
        var output = try Tensor(shape:[data.shape[0]]+shape)
        var best = [Float](repeating:-Float.infinity,count:output.count)
        var certain = [Bool](repeating:false,count:output.count)
        for label in labels {
            let binary = try data.mapped { $0 == label ? (memoryEfficient ? 1 : 1000) : 0 }
            let scores = try interpolate(binary,shape:shape,mode:mode)
            for i in 0..<output.count {
                if memoryEfficient {
                    if scores.values[i] > 0.5 { output.values[i] = label }
                } else {
                    let score = Float(Float16(scores.values[i]))
                    if score > 700 { output.values[i] = label; certain[i] = true }
                    else if !certain[i] && score > best[i] { output.values[i] = label }
                    best[i] = max(best[i],score)
                }
            }
        }
        return output
    }
    public static func resample(_ data: Tensor, shape: [Int], axis: Int?, mode: String,
                                axisMode: String, isSegmentation: Bool, memoryEfficient: Bool) throws -> Tensor {
        guard data.rank == 4, shape.count == 3 else { throw TSError.invalid("Expected CDHW and three target dimensions") }
        _ = try checkedCount(shape)
        if let axis {
            // Fold the separate dimension into channels to preserve global label selection
            // and exactly follow rearrange('c x y z -> (c axis) other0 other1').
            let others = (0..<3).filter { $0 != axis }
            let permuted = try data.transposed([0,axis+1]+others.map { $0+1 })
            let channels = data.shape[0], slices = data.shape[axis+1]
            let stacked = try permuted.reshaped([channels*slices,1,data.shape[others[0]+1],data.shape[others[1]+1]])
            let inPlane = try simple(stacked,shape:[1,shape[others[0]],shape[others[1]]],mode:mode,
                                     isSegmentation:isSegmentation,memoryEfficient:memoryEfficient)
            let intermediate = try inPlane.reshaped([channels,slices,shape[others[0]],shape[others[1]]])
            let permutation = [0,axis+1]+others.map { $0+1 }
            let inverse = (0..<4).map { permutation.firstIndex(of:$0)! }
            return try simple(intermediate.transposed(inverse),shape:shape,mode:axisMode,
                              isSegmentation:isSegmentation,memoryEfficient:memoryEfficient)
        }
        // Upstream's non-separate branch does not pass `mode` to resample_torch_simple.
        // Preserve its effective linear default rather than changing a trained model's behavior.
        return try simple(data,shape:shape,mode:"linear",isSegmentation:isSegmentation,memoryEfficient:memoryEfficient)
    }
}
