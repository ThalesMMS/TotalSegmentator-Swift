import Foundation

/// PS3.5 Annex G: byte-plane PackBits, most-significant byte segment first.
public enum DICOMRLE {
    public static func decode(_ data: Data, pixels: Int, columns: Int, allocated: Int) throws -> Data {
        guard data.count >= 64, pixels > 0, columns > 0, pixels % columns == 0, [8,16].contains(allocated) else {
            throw TSError.invalid("Invalid RLE dimensions/header")
        }
        let segments = Int(try BinaryIO.integer(data,0,4)), width = allocated/8
        guard segments == width else { throw TSError.unsupported("RLE segment count does not match monochrome bit depth") }
        let offsets = try (0..<15).map { Int(try BinaryIO.integer(data,4+$0*4,4)) }
        guard offsets[0] == 64, offsets.dropFirst(segments).allSatisfy({ $0 == 0 }) else { throw TSError.invalid("Invalid RLE segment offsets") }
        var output = Data(repeating:0,count:pixels*width)
        for segment in 0..<segments {
            let start = offsets[segment], end = segment+1 < segments ? offsets[segment+1] : data.count
            guard start >= 64, start < end, end <= data.count, (end-start) % 2 == 0 else { throw TSError.invalid("Invalid RLE segment extent") }
            var cursor = start, written = 0
            while written < pixels {
                guard cursor < end else { throw TSError.invalid("Truncated RLE run") }
                let instruction = Int(Int8(bitPattern:data[cursor])); cursor += 1
                if instruction == -128 { continue }
                let count = instruction >= 0 ? instruction+1 : 1-instruction
                guard count <= pixels-written, count <= columns-written%columns else { throw TSError.invalid("RLE run exceeds pixel row boundary") }
                if instruction >= 0 {
                    guard count <= end-cursor else { throw TSError.invalid("Truncated RLE literal run") }
                    for i in 0..<count { output[(written+i)*width+(width-1-segment)] = data[cursor+i] }
                    cursor += count
                } else {
                    guard cursor < end else { throw TSError.invalid("Truncated RLE replicate run") }
                    for i in 0..<count { output[(written+i)*width+(width-1-segment)] = data[cursor] }
                    cursor += 1
                }
                written += count
            }
            let remainder = data[cursor..<end]
            guard remainder.isEmpty || (remainder.count == 1 && remainder.first == 0) || remainder.allSatisfy({ $0 == 128 }) else {
                throw TSError.invalid("Unexpected trailing data in RLE segment")
            }
        }
        return output
    }
}
