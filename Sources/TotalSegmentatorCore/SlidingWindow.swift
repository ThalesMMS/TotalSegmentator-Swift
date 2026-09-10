import Foundation

public struct SlidingWindow {
    public let patchSize: [Int]
    public let stepFraction: Double
    public let mirrorAxes: [Int]
    public let gaussian: Bool
    public init(patchSize: [Int], stepFraction: Double = 0.5, mirrorAxes: [Int] = [], gaussian: Bool = true) throws {
        guard patchSize.count == 3, stepFraction > 0, stepFraction <= 1, stepFraction.isFinite,
              Set(mirrorAxes).count == mirrorAxes.count, mirrorAxes.allSatisfy({ (0..<3).contains($0) }) else { throw TSError.invalid("Invalid sliding-window configuration") }
        _ = try checkedCount(patchSize)
        self.patchSize = patchSize; self.stepFraction = stepFraction; self.mirrorAxes = mirrorAxes; self.gaussian = gaussian
    }
    public func steps(for shape: [Int]) throws -> [[Int]] {
        guard shape.count == 3, zip(shape,patchSize).allSatisfy({ $0 >= $1 }) else { throw TSError.invalid("Image must be padded to patch size") }
        return (0..<3).map { axis in
            let delta = shape[axis]-patchSize[axis]
            let count = Int(ceil(Double(delta)/(Double(patchSize[axis])*stepFraction)))+1
            return count == 1 ? [0] : (0..<count).map { Int((Double($0)*Double(delta)/Double(count-1)).rounded(.toNearestOrEven)) }
        }
    }
    public func predict(_ input: Tensor, model: PatchPredictor, cancellation: CancellationToken? = nil,
                        progress: ((Int,Int) -> Void)? = nil) throws -> Tensor {
        guard input.rank == 5, input.shape[0] == 1 else { throw TSError.invalid("Sliding-window input must be [1,C,D,H,W]") }
        let shape = (0..<3).map { max(patchSize[$0],input.shape[$0+2]) }
        let padBefore = (0..<3).map { (shape[$0]-input.shape[$0+2])/2 }
        var padded = try Tensor(shape:[1,input.shape[1]]+shape)
        try padded.insert(input,at:[0,0]+padBefore)
        let starts = try steps(for:shape)
        let total = starts.reduce(1) { $0*$1.count }
        var accumulator: Tensor?
        var norm = try Tensor(shape:shape)
        var importance = try Tensor(shape:patchSize,repeating:1)
        if gaussian {
            for i in 0..<importance.count {
                let index = importance.index(i)
                var exponent = 0.0
                for axis in 0..<3 {
                    let sigma = Double(patchSize[axis])/8
                    let distance = Double(index[axis]-patchSize[axis]/2)
                    exponent += distance*distance/(2*sigma*sigma)
                }
                importance.values[i] = max(exp(-exponent),1e-7)
            }
        }
        var completed = 0
        for z in starts[0] { for y in starts[1] { for x in starts[2] {
            try cancellation?.check()
            let origin = [z,y,x]
            let bounds = [[0,1],[0,input.shape[1]]] + (0..<3).map { [origin[$0],origin[$0]+patchSize[$0]] }
            let patch = try padded.cropped(bounds)
            let logits = try mirroredPrediction(patch,model:model,cancellation:cancellation)
            guard logits.rank == 5, logits.shape[0] == 1, Array(logits.shape[2...]) == patchSize else {
                throw TSError.invalid("Predictor must return [1,classes,D,H,W] matching patch size")
            }
            if accumulator == nil { accumulator = try Tensor(shape:[1,logits.shape[1]]+shape) }
            guard accumulator!.shape[1] == logits.shape[1] else { throw TSError.invalid("Predictor class count changed") }
            var accumulated = accumulator!
            // Remove the second COW reference before in-place updates to avoid a full-volume copy per tile.
            accumulator = nil
            for i in 0..<importance.count {
                let coords = importance.index(i)
                let destination = (coords[0]+z)*norm.strides[0]+(coords[1]+y)*norm.strides[1]+coords[2]+x
                let weight = importance.values[i]
                norm.values[destination] += weight
                for channel in 0..<logits.shape[1] {
                    accumulated.values[channel*norm.count+destination] += logits.values[channel*importance.count+i]*weight
                }
            }
            accumulator = accumulated
            completed += 1; progress?(completed,total)
        } } }
        guard var output = accumulator else { throw TSError.invalid("No sliding-window predictions") }
        for channel in 0..<output.shape[1] { for i in 0..<norm.count {
            guard norm.values[i] > 0 else { throw TSError.invalid("Uncovered sliding-window voxel") }
            output.values[channel*norm.count+i] /= norm.values[i]
        } }
        let bounds = [[0,1],[0,output.shape[1]]] + (0..<3).map { [padBefore[$0],padBefore[$0]+input.shape[$0+2]] }
        return try output.cropped(bounds)
    }
    private func mirroredPrediction(_ patch: Tensor, model: PatchPredictor, cancellation: CancellationToken?) throws -> Tensor {
        var output: Tensor?
        let count = 1 << mirrorAxes.count
        for mask in 0..<count {
            let axes = mirrorAxes.enumerated().compactMap { (mask & (1 << $0.offset)) == 0 ? nil : $0.element+2 }
            let prediction = try model.predict(patch.flipped(axes:axes),cancellation:cancellation).flipped(axes:axes)
            if output == nil { output = prediction }
            else {
                guard output!.shape == prediction.shape else { throw TSError.invalid("Mirror prediction shape changed") }
                for i in 0..<prediction.count { output!.values[i] += prediction.values[i] }
            }
        }
        return try output!.mapped { $0/Double(count) }
    }
    public static func argmax(_ logits: Tensor) throws -> Tensor {
        guard logits.rank == 5, logits.shape[0] == 1 else { throw TSError.invalid("Argmax expects [1,C,D,H,W]") }
        var result = try Tensor(shape:Array(logits.shape[2...]))
        for i in 0..<result.count {
            var best = 0
            for channel in 1..<logits.shape[1] where logits.values[channel*result.count+i] > logits.values[best*result.count+i] { best = channel }
            result.values[i] = Double(best)
        }
        return result
    }
}

public struct EnsemblePredictor: PatchPredictor {
    public let models: [PatchPredictor]
    public init(models: [PatchPredictor]) throws {
        guard !models.isEmpty else { throw TSError.invalid("Empty model ensemble") }; self.models = models
    }
    public func predict(_ input: Tensor, cancellation: CancellationToken?) throws -> Tensor {
        var result = try models[0].predict(input,cancellation:cancellation)
        for model in models.dropFirst() {
            let prediction = try model.predict(input,cancellation:cancellation)
            guard result.shape == prediction.shape else { throw TSError.invalid("Ensemble output shape mismatch") }
            for i in 0..<result.count { result.values[i] += prediction.values[i] }
        }
        return try result.mapped { $0/Double(models.count) }
    }
}
