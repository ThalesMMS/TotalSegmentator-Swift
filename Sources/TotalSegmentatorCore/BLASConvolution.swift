import Foundation
#if canImport(Accelerate)
import Accelerate
#elseif canImport(CBLAS)
import CBLAS
#endif

extension NeuralKernels {
    public static var convolutionBackendDescription: String {
        if ProcessInfo.processInfo.environment["TS_SWIFT_CONVOLUTION_BACKEND"] == "reference" { return "Swift scalar reference" }
        #if canImport(Accelerate)
        return "Apple Accelerate dgemm (CPU)"
        #elseif canImport(CBLAS)
        return "system CBLAS dgemm (CPU)"
        #else
        return "BLAS unavailable"
        #endif
    }

    /// Bounded im2col tiles and double-precision GEMM. The scalar implementation remains
    /// available for numerical audits with TS_SWIFT_CONVOLUTION_BACKEND=reference.
    public static func convolution(_ x: Tensor, weight: Tensor, bias: Tensor? = nil,
                                   stride: [Int] = [1,1,1], padding: [Int] = [0,0,0], dilation: [Int] = [1,1,1],
                                   groups: Int = 1, transposed: Bool = false, outputPadding: [Int] = [0,0,0],
                                   cancellation: CancellationToken? = nil) throws -> Tensor {
        let backend = ProcessInfo.processInfo.environment["TS_SWIFT_CONVOLUTION_BACKEND"] ?? "blas"
        guard ["blas","reference"].contains(backend) else { throw TSError.invalid("Unknown convolution backend") }
        if backend == "reference" {
            return try referenceConvolution(x,weight:weight,bias:bias,stride:stride,padding:padding,dilation:dilation,
                groups:groups,transposed:transposed,outputPadding:outputPadding,cancellation:cancellation)
        }
        for (values,positive) in [(stride,true),(padding,false),(dilation,true),(outputPadding,false)] {
            guard values.count == 3, values.allSatisfy({ (positive ? 1 : 0)...1048576 ~= $0 }) else {
                throw TSError.invalid("Convolution parameters must be bounded three-dimensional integers")
            }
        }
        guard x.rank == 5, weight.rank == 5, groups > 0, x.shape[1] % groups == 0 else {
            throw TSError.invalid("Invalid convolution rank/groups")
        }
        let ci = x.shape[1], co = transposed ? weight.shape[1]*groups : weight.shape[0]
        guard co % groups == 0, (transposed ? weight.shape[0] == ci : weight.shape[1]*groups == ci),
              bias == nil || bias!.shape == [co] else { throw TSError.invalid("Convolution weight/bias shape mismatch") }
        if transposed {
            guard (0..<3).allSatisfy({ outputPadding[$0] < max(stride[$0],dilation[$0]) }) else {
                throw TSError.invalid("Invalid transposed convolution output padding")
            }
        }
        let shape: [Int] = (0..<3).map { a -> Int in
            let size: Int = x.shape[a+2]
            let effectiveKernel: Int = dilation[a]*(weight.shape[a+2]-1)
            if transposed { return (size-1)*stride[a]-2*padding[a]+effectiveKernel+outputPadding[a]+1 }
            let numerator: Int = size+2*padding[a]-effectiveKernel-1
            return Int(floor(Double(numerator)/Double(stride[a])))+1
        }
        var output = try Tensor(shape:[x.shape[0],co]+shape)
        let cin = ci/groups, cout = co/groups, kernelSize = weight.shape.dropFirst(2).reduce(1,*)
        let k = cin*kernelSize, inputSpatial = x.shape.dropFirst(2).reduce(1,*), spatial = shape.reduce(1,*)
        guard [k,cin,cout,spatial].allSatisfy({ $0 <= Int(Int32.max) }) else {
            throw TSError.invalid("Convolution exceeds BLAS integer dimensions")
        }
        // A tile is at most four MiB unless a single kernel column itself is larger.
        guard k <= 4*1024*1024 else { throw TSError.invalid("Convolution kernel exceeds supported scratch size") }
        let tileSize = min(spatial,max(1,min(512,(4*1024*1024)/(k*8))))
        var tile = [Double](repeating:0,count:k*tileSize)
        var weights = weight.values
        if transposed {
            var reordered = [Double](repeating:0,count:weight.count)
            for group in 0..<groups { for oc in 0..<cout { for ic in 0..<cin {
                let source = ((group*cin+ic)*cout+oc)*kernelSize
                let target = ((group*cout+oc)*cin+ic)*kernelSize
                reordered.replaceSubrange(target..<target+kernelSize,with:weights[source..<source+kernelSize])
            } } }
            weights = reordered
        }
        let kd = weight.shape[2], kh = weight.shape[3], kw = weight.shape[4]
        for batch in 0..<x.shape[0] { for group in 0..<groups {
            for begin in Swift.stride(from:0,to:spatial,by:tileSize) {
                try cancellation?.check()
                let count = min(tileSize,spatial-begin)
                for ic in 0..<cin { for dz in 0..<kd { for dy in 0..<kh { for dx in 0..<kw {
                    let row = ((ic*kd+dz)*kh+dy)*kw+dx
                    let inputBase = (batch*ci+group*cin+ic)*inputSpatial
                    for lane in 0..<count {
                        let index = begin+lane, z = index/(shape[1]*shape[2]), y = (index/shape[2])%shape[1], col = index%shape[2]
                        var iz = z*stride[0]-padding[0]+dz*dilation[0]
                        var iy = y*stride[1]-padding[1]+dy*dilation[1]
                        var ix = col*stride[2]-padding[2]+dx*dilation[2]
                        if transposed {
                            let nz = z+padding[0]-dz*dilation[0], ny = y+padding[1]-dy*dilation[1], nx = col+padding[2]-dx*dilation[2]
                            if nz % stride[0] != 0 || ny % stride[1] != 0 || nx % stride[2] != 0 {
                                tile[row*count+lane] = 0; continue
                            }
                            iz = nz/stride[0]; iy = ny/stride[1]; ix = nx/stride[2]
                        }
                        tile[row*count+lane] = iz >= 0 && iy >= 0 && ix >= 0 && iz < x.shape[2] && iy < x.shape[3] && ix < x.shape[4]
                            ? x.values[inputBase+(iz*x.shape[3]+iy)*x.shape[4]+ix] : 0
                    }
                } } } }
                #if canImport(Accelerate) || canImport(CBLAS)
                let weightOffset: Int = group*cout*k
                let outputOffset: Int = (batch*co+group*cout)*spatial+begin
                weights.withUnsafeBufferPointer { (w: UnsafeBufferPointer<Double>) in
                    tile.withUnsafeBufferPointer { (col: UnsafeBufferPointer<Double>) in
                        output.values.withUnsafeMutableBufferPointer { dst in
                            let a = w.baseAddress!.advanced(by:weightOffset)
                            let c = dst.baseAddress!.advanced(by:outputOffset)
                            cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,Int32(cout),Int32(count),Int32(k),1.0,
                                a,Int32(k),col.baseAddress!,Int32(count),0.0,c,Int32(spatial))
                        }
                    }
                }
                #else
                throw TSError.unsupported("BLAS is unavailable on this platform")
                #endif
                if let bias { for oc in 0..<cout {
                    let start = (batch*co+group*cout+oc)*spatial+begin, b = bias.values[group*cout+oc]
                    for lane in 0..<count { output.values[start+lane] += b }
                } }
            }
        } }
        return output
    }
}
