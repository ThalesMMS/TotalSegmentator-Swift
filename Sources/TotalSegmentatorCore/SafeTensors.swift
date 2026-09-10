import Foundation

/// Reads safetensors without executing checkpoint code or loading Python pickle.
public enum SafeTensors {
    public static func read(_ url: URL) throws -> [String:Tensor] {
        let bytes = try Data(contentsOf:url,options:.mappedIfSafe)
        let rawLength = try BinaryIO.integer(bytes,0,8)
        guard bytes.count >= 8, rawLength <= 100*1024*1024, rawLength <= UInt64(bytes.count-8) else { throw TSError.io("Invalid safetensors header length") }
        let length = Int(rawLength)
        guard let header = try JSONSerialization.jsonObject(with:Data(bytes[8..<(8+length)])) as? [String:Any] else {
            throw TSError.io("Invalid safetensors JSON header")
        }
        let base = 8+length
        var result = [String:Tensor]()
        var ranges = [(Int,Int)]()
        for (name,value) in header where name != "__metadata__" {
            guard let object = value as? [String:Any], let shape = object["shape"] as? [Int],
                  let offsets = object["data_offsets"] as? [Int], offsets.count == 2,
                  let dtype = object["dtype"] as? String else { throw TSError.io("Invalid safetensor descriptor \(name)") }
            let count = try checkedCount(shape)
            let width: Int
            switch dtype { case "F32":width = 4; case "F64":width = 8; case "F16","BF16":width = 2
            default: throw TSError.unsupported("Safetensors dtype \(dtype)") }
            guard offsets[0] >= 0, offsets[1] >= offsets[0], offsets[1] <= bytes.count-base,
                  offsets[1]-offsets[0] == count*width else { throw TSError.io("Invalid safetensor data range \(name)") }
            ranges.append((offsets[0],offsets[1]))
            var values = [Double](); values.reserveCapacity(count)
            for index in 0..<count {
                let raw = try BinaryIO.integer(bytes,base+offsets[0]+index*width,width)
                switch dtype {
                case "F32": values.append(Double(Float(bitPattern:UInt32(raw))))
                case "F64": values.append(Double(bitPattern:raw))
                case "F16": values.append(Double(Float16(bitPattern:UInt16(raw))))
                case "BF16": values.append(Double(Float(bitPattern:UInt32(raw)<<16)))
                default: break
                }
            }
            guard values.allSatisfy(\.isFinite) else { throw TSError.invalid("Nonfinite model weights in \(name)") }
            result[name] = try Tensor(shape:shape,values:values)
        }
        ranges.sort { $0.0 < $1.0 }
        for index in 1..<max(1,ranges.count) where ranges[index].0 < ranges[index-1].1 { throw TSError.io("Overlapping safetensors ranges") }
        return result
    }
}
