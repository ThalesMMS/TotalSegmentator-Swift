import Foundation

/// Reference CPU kernels: deliberately favor numerical auditability over GPU throughput.
/// Inputs are N,C,D,H,W; convolution weights follow PyTorch's documented layout.
public enum NeuralKernels {
    private static func triple(_ values: [Int], positive: Bool = true) throws {
        guard values.count == 3, values.allSatisfy({ positive ? $0 > 0 : $0 >= 0 }) else {
            throw TSError.invalid("Expected three \(positive ? "positive" : "nonnegative") parameters")
        }
    }
    public static func referenceConvolution(_ x: Tensor, weight: Tensor, bias: Tensor? = nil,
                                   stride: [Int] = [1,1,1], padding: [Int] = [0,0,0], dilation: [Int] = [1,1,1],
                                   groups: Int = 1, transposed: Bool = false, outputPadding: [Int] = [0,0,0],
                                   cancellation: CancellationToken? = nil) throws -> Tensor {
        try triple(stride); try triple(padding,positive:false); try triple(dilation); try triple(outputPadding,positive:false)
        guard x.rank == 5, weight.rank == 5, groups > 0, x.shape[1] % groups == 0 else { throw TSError.invalid("Invalid convolution rank/groups") }
        let inputChannels = x.shape[1]
        let outputChannels = transposed ? weight.shape[1]*groups : weight.shape[0]
        guard outputChannels % groups == 0,
              (transposed ? weight.shape[0] == inputChannels : weight.shape[1]*groups == inputChannels),
              bias == nil || bias!.shape == [outputChannels] else { throw TSError.invalid("Convolution weight/bias shape mismatch") }
        if transposed {
            guard (0..<3).allSatisfy({ outputPadding[$0] < max(stride[$0],dilation[$0]) }) else { throw TSError.invalid("Invalid transposed convolution output padding") }
        }
        let spatial = (0..<3).map { axis -> Int in
            let size = x.shape[axis+2], kernel = weight.shape[axis+2]
            return transposed
                ? (size-1)*stride[axis]-2*padding[axis]+dilation[axis]*(kernel-1)+outputPadding[axis]+1
                : Int(floor(Double(size+2*padding[axis]-dilation[axis]*(kernel-1)-1)/Double(stride[axis])))+1
        }
        var y = try Tensor(shape:[x.shape[0],outputChannels]+spatial)
        let inputPerGroup = inputChannels/groups, outputPerGroup = outputChannels/groups
        let depth = x.shape[2], height = x.shape[3], width = x.shape[4]
        let kd = weight.shape[2], kh = weight.shape[3], kw = weight.shape[4]
        let inSpatial = depth*height*width, outSpatial = spatial.reduce(1,*)
        for batch in 0..<x.shape[0] {
            try cancellation?.check()
            for oc in 0..<outputChannels {
                let group = oc/outputPerGroup
                for z in 0..<spatial[0] { for row in 0..<spatial[1] { for col in 0..<spatial[2] {
                    var value = bias?.values[oc] ?? 0
                    for localIC in 0..<inputPerGroup {
                        let ic = group*inputPerGroup+localIC
                        for dz in 0..<kd { for dy in 0..<kh { for dx in 0..<kw {
                            var iz = z*stride[0]-padding[0]+dz*dilation[0]
                            var iy = row*stride[1]-padding[1]+dy*dilation[1]
                            var ix = col*stride[2]-padding[2]+dx*dilation[2]
                            if transposed {
                                let nz = z+padding[0]-dz*dilation[0]
                                let ny = row+padding[1]-dy*dilation[1]
                                let nx = col+padding[2]-dx*dilation[2]
                                if nz % stride[0] != 0 || ny % stride[1] != 0 || nx % stride[2] != 0 { continue }
                                iz = nz/stride[0]; iy = ny/stride[1]; ix = nx/stride[2]
                            }
                            if iz < 0 || iz >= depth || iy < 0 || iy >= height || ix < 0 || ix >= width { continue }
                            let source = (batch*inputChannels+ic)*inSpatial + (iz*height+iy)*width+ix
                            let kernelChannel = transposed ? ic*outputPerGroup+(oc % outputPerGroup) : oc*inputPerGroup+localIC
                            let kernel = ((kernelChannel*kd+dz)*kh+dy)*kw+dx
                            value += x.values[source]*weight.values[kernel]
                        } } }
                    }
                    y.values[(batch*outputChannels+oc)*outSpatial + (z*spatial[1]+row)*spatial[2]+col] = value
                } } }
            }
        }
        return y
    }
    public static func normalization(_ x: Tensor, weight: Tensor?, bias: Tensor?, mean: Tensor? = nil,
                                     variance: Tensor? = nil, epsilon: Double = 1e-5) throws -> Tensor {
        guard x.rank >= 3, epsilon > 0, epsilon.isFinite else { throw TSError.invalid("Invalid normalization input") }
        let channels = x.shape[1], spatial = x.count/(x.shape[0]*channels)
        for parameter in [weight,bias,mean,variance].compactMap({ $0 }) {
            guard parameter.shape == [channels] else { throw TSError.invalid("Normalization parameter shape mismatch") }
        }
        guard (mean == nil) == (variance == nil) else { throw TSError.invalid("Mean/variance must be supplied together") }
        var result = x
        for batch in 0..<x.shape[0] { for channel in 0..<channels {
            let base = (batch*channels+channel)*spatial
            let average = mean?.values[channel] ?? x.values[base..<(base+spatial)].reduce(0,+)/Double(spatial)
            var varValue = variance?.values[channel] ?? 0
            if variance == nil { for i in 0..<spatial { let d = x.values[base+i]-average; varValue += d*d/Double(spatial) } }
            guard varValue >= 0 else { throw TSError.invalid("Negative normalization variance") }
            let scale = (weight?.values[channel] ?? 1)/sqrt(varValue+epsilon)
            let shift = bias?.values[channel] ?? 0
            for i in 0..<spatial { result.values[base+i] = (x.values[base+i]-average)*scale+shift }
        } }
        return result
    }
    public static func pool(_ x: Tensor, kernel: [Int], stride: [Int], padding: [Int] = [0,0,0],
                            maximum: Bool = true, countIncludePad: Bool = true) throws -> Tensor {
        try triple(kernel); try triple(stride); try triple(padding,positive:false)
        guard x.rank == 5 else { throw TSError.invalid("Pooling expects NCDHW") }
        let shape: [Int] = (0..<3).map { axis in
            let numerator: Int = x.shape[axis+2] + 2*padding[axis] - kernel[axis]
            return Int(floor(Double(numerator)/Double(stride[axis]))) + 1
        }
        var result = try Tensor(shape:[x.shape[0],x.shape[1]]+shape)
        for i in 0..<result.count {
            let p = result.index(i)
            var value = maximum ? -Double.infinity : 0
            var divisor = 0
            for z in 0..<kernel[0] { for y in 0..<kernel[1] { for col in 0..<kernel[2] {
                let q = [p[0],p[1],p[2]*stride[0]-padding[0]+z,p[3]*stride[1]-padding[1]+y,p[4]*stride[2]-padding[2]+col]
                let valid = (2..<5).allSatisfy({ q[$0] >= 0 && q[$0] < x.shape[$0] })
                if valid {
                    let sample = x.values[try x.offset(q)]
                    value = maximum ? max(value,sample) : value+sample
                    divisor += 1
                } else if countIncludePad { divisor += 1 }
            } } }
            result.values[i] = maximum ? value : value/Double(max(divisor,1))
        }
        return result
    }
    public static func softmax(_ x: Tensor, axis: Int) throws -> Tensor {
        guard (0..<x.rank).contains(axis) else { throw TSError.invalid("Invalid softmax axis") }
        var result = x
        let inner = x.strides[axis], length = x.shape[axis], outer = x.count/(inner*length)
        for block in 0..<outer { for lane in 0..<inner {
            let base = block*inner*length+lane
            var maximum = -Double.infinity
            for i in 0..<length { maximum = max(maximum,x.values[base+i*inner]) }
            var sum = 0.0
            for i in 0..<length { let v = exp(x.values[base+i*inner]-maximum); result.values[base+i*inner] = v; sum += v }
            for i in 0..<length { result.values[base+i*inner] /= sum }
        } }
        return result
    }
}
