using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>The layout of a binary floating-point format, as exact rounding needs it.</summary>
/// <remarks><c>NanBits</c> is the NaN a tile operation gives. TF32 bits are shifted left by 13 by the caller.</remarks>
[StructLayout(LayoutKind.Auto)]
internal readonly record struct BinaryFormat(
    int Precision, int MinSubnormalExponent, ulong InfinityBits, ulong SignBit, ulong NanBits)
{
    // UGG override: UGG7001
    // Why: these are the fixed IEEE 754, BFloat16 and TF32 significand widths and smallest subnormal exponents.
    private const int
        DoublePrecision = 53,
        DoubleMinExponent = -1074,
        SinglePrecision = 24,
        SingleMinExponent = -149,
        HalfPrecision = 11,
        HalfMinExponent = -24,
        BFloat16Precision = 8,
        BFloat16MinExponent = -133,
        Tf32MinExponent = -136;

    // UGG override: UGG7001
    // Why: these are the fixed infinity, sign and NaN bit patterns of the same formats.
    private const ulong
        DoubleInfinity = 0x7FF0000000000000UL,
        DoubleSign = 0x8000000000000000UL,
        DoubleNan = 0xFFF8000000000000UL,
        SingleInfinity = 0x7F800000UL,
        SingleSign = 0x80000000UL,
        SingleNan = 0xFFC00000UL,
        HalfInfinity = 0x7C00UL,
        HalfSign = 0x8000UL,
        HalfNan = 0xFE00UL,
        BFloat16Infinity = 0x7F80UL,
        BFloat16Nan = 0x7FC0UL,
        Tf32Infinity = 0x3FC00UL,
        Tf32Sign = 1UL << 18,
        Tf32Nan = 0x3FE00UL;

    public static readonly BinaryFormat Double = new(DoublePrecision, DoubleMinExponent, DoubleInfinity, DoubleSign, DoubleNan);
    public static readonly BinaryFormat Single = new(SinglePrecision, SingleMinExponent, SingleInfinity, SingleSign, SingleNan);
    public static readonly BinaryFormat Half = new(HalfPrecision, HalfMinExponent, HalfInfinity, HalfSign, HalfNan);
    public static readonly BinaryFormat BFloat16 = new(BFloat16Precision, BFloat16MinExponent, BFloat16Infinity, HalfSign, BFloat16Nan);
    public static readonly BinaryFormat Tf32 = new(HalfPrecision, Tf32MinExponent, Tf32Infinity, Tf32Sign, Tf32Nan);
}
