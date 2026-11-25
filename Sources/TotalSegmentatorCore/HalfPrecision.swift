//
//  HalfPrecision.swift
//  TotalSegmentatorCore
//
//  IEEE 754 binary16 storage, including Intel macOS where Swift.Float16 is unavailable.
//
//  Thales Matheus Mendonça Santos — September 2026
//

/// IEEE 754 binary16 storage, including Intel macOS where Swift.Float16 is unavailable.
enum HalfPrecision {
    static func bits(_ value: Double) -> UInt16 {
        #if os(macOS) && arch(x86_64)
        return softwareBits(value)
        #else
        return Float16(value).bitPattern
        #endif
    }

    static func value(_ bits: UInt16) -> Float {
        #if os(macOS) && arch(x86_64)
        return softwareValue(bits)
        #else
        return Float(Float16(bitPattern: bits))
        #endif
    }

    static func softwareBits(_ value: Double) -> UInt16 {
        let sign: UInt16 = value.sign == .minus ? 0x8000 : 0
        let magnitude = abs(value)
        if magnitude.isNaN { return sign | 0x7e00 }
        if magnitude >= 65520 { return sign | 0x7c00 }
        if magnitude < 0x1p-14 {
            return sign | UInt16((magnitude * 0x1p24).rounded(.toNearestOrEven))
        }
        let significand = Int((magnitude.significand * 1024).rounded(.toNearestOrEven))
        return sign | UInt16(((magnitude.exponent + 15) << 10) + significand - 1024)
    }

    static func softwareValue(_ bits: UInt16) -> Float {
        let sign: FloatingPointSign = bits & 0x8000 == 0 ? .plus : .minus
        let exponent = Int((bits >> 10) & 0x1f)
        let fraction = Float(bits & 0x3ff) / 1024
        if exponent == 31 {
            return fraction == 0 ? (sign == .minus ? -.infinity : .infinity) : .nan
        }
        return Float(sign: sign, exponent: exponent == 0 ? -14 : exponent - 15,
                     significand: exponent == 0 ? fraction : 1 + fraction)
    }
}
