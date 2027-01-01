using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>The layout of a binary floating-point format, and the encoding and decoding of its numbers.</summary>
/// <remarks>
/// <para>
/// <c>SignBit</c> is 0 for an unsigned format, which rounds a negative number as its magnitude. <c>LargestBits</c> is the
/// largest finite number. <c>OverflowBits</c> is what a too large number becomes without saturation: infinity, NaN for
/// E4M3 and UE5M3, or the largest number for the formats without NaN. An IEEE format (<c>IsIeee</c>) overflows as the
/// rounding direction says; the formats of 8 bits and fewer give <c>OverflowBits</c> in every direction.
/// </para>
/// <para><c>NanBits</c> is the NaN a conversion gives. TF32 bits are shifted left by 13 by the caller.</para>
/// </remarks>
[StructLayout(LayoutKind.Auto)]
internal readonly record struct BinaryFormat(
    int Precision,
    int MinSubnormalExponent,
    int BitWidth,
    ulong SignBit,
    ulong LargestBits,
    ulong OverflowBits,
    ulong NanBits,
    bool HasInfinity,
    bool IsIeee)
{
    // UGG override: UGG7001
    // Why: these are the fixed IEEE 754, BFloat16 and TF32 widths, significand widths and smallest subnormal exponents.
    private const int
        DoubleWidth = 64,
        DoublePrecision = 53,
        DoubleMinExponent = -1074,
        SingleWidth = 32,
        SinglePrecision = 24,
        SingleMinExponent = -149,
        HalfWidth = 16,
        HalfPrecision = 11,
        HalfMinExponent = -24,
        BFloat16Precision = 8,
        BFloat16MinExponent = -133,
        Tf32Width = 19,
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
        HalfNan = 0x7E00UL,
        BFloat16Infinity = 0x7F80UL,
        BFloat16Nan = 0x7FC0UL,
        Tf32Infinity = 0x3FC00UL,
        Tf32Sign = 1UL << 18,
        Tf32Nan = 0x3FE00UL;

    public static readonly BinaryFormat Double = Ieee(DoubleWidth, DoublePrecision, DoubleMinExponent, DoubleSign, DoubleInfinity, DoubleNan);
    public static readonly BinaryFormat Single = Ieee(SingleWidth, SinglePrecision, SingleMinExponent, SingleSign, SingleInfinity, SingleNan);
    public static readonly BinaryFormat Half = Ieee(HalfWidth, HalfPrecision, HalfMinExponent, HalfSign, HalfInfinity, HalfNan);
    public static readonly BinaryFormat BFloat16 = Ieee(HalfWidth, BFloat16Precision, BFloat16MinExponent, HalfSign, BFloat16Infinity, BFloat16Nan);
    public static readonly BinaryFormat Tf32 = Ieee(Tf32Width, HalfPrecision, Tf32MinExponent, Tf32Sign, Tf32Infinity, Tf32Nan);

    public static readonly BinaryFormat E4M3 = new(
        Precision: 4, MinSubnormalExponent: -9, BitWidth: 8, SignBit: 0x80, LargestBits: 0x7E, OverflowBits: 0x7F, NanBits: 0x7F, HasInfinity: false, IsIeee: false);

    public static readonly BinaryFormat E5M2 = new(
        Precision: 3, MinSubnormalExponent: -16, BitWidth: 8, SignBit: 0x80, LargestBits: 0x7B, OverflowBits: 0x7C, NanBits: 0x7F, HasInfinity: true, IsIeee: false);

    public static readonly BinaryFormat UE5M3 = new(
        Precision: 4, MinSubnormalExponent: -17, BitWidth: 8, SignBit: 0x00, LargestBits: 0xFE, OverflowBits: 0xFF, NanBits: 0xFF, HasInfinity: false, IsIeee: false);

    public static readonly BinaryFormat E2M3 = new(
        Precision: 4, MinSubnormalExponent: -3, BitWidth: 6, SignBit: 0x20, LargestBits: 0x1F, OverflowBits: 0x1F, NanBits: 0x1F, HasInfinity: false, IsIeee: false);

    public static readonly BinaryFormat E3M2 = new(
        Precision: 3, MinSubnormalExponent: -4, BitWidth: 6, SignBit: 0x20, LargestBits: 0x1F, OverflowBits: 0x1F, NanBits: 0x1F, HasInfinity: false, IsIeee: false);

    public static readonly BinaryFormat E2M1 = new(
        Precision: 2, MinSubnormalExponent: -1, BitWidth: 4, SignBit: 0x08, LargestBits: 0x07, OverflowBits: 0x07, NanBits: 0x07, HasInfinity: false, IsIeee: false);

    /// <summary>The bits of the number rounded once; a NaN gives <c>NanBits</c>, without a sign.</summary>
    /// <remarks><c>saturate</c> gives the largest number of its sign instead of an overflow, also for an infinity.</remarks>
    public ulong Encode(double value, ExactRounding.Mode mode, bool saturate = false)
    {
        if (double.IsNaN(value))
        {
            return NanBits;
        }

        if (double.IsInfinity(value))
        {
            return Overflowed(double.IsNegative(value), saturate);
        }

        var (negative, significand, exponent) = ExactRounding.Split(value);
        return Encode(negative, significand, exponent, mode, saturate);
    }

    public ulong Encode(long value, ExactRounding.Mode mode, bool saturate = false)
    {
        var negative = value < 0;
        var magnitude = negative ? 0UL - unchecked((ulong)value) : (ulong)value;
        return Encode(negative, magnitude, 0, mode, saturate);
    }

    public ulong Encode(ulong value, ExactRounding.Mode mode, bool saturate = false) =>
        Encode(negative: false, value, 0, mode, saturate);

    /// <summary>The bits of significand * 2^exponent, negated when <c>negative</c> is set, rounded once.</summary>
    public ulong Encode(bool negative, UInt128 significand, int exponent, ExactRounding.Mode mode, bool saturate = false)
    {
        var signed = negative && SignBit != 0;
        var magnitude = ExactRounding.Round(this, signed, significand, exponent, sticky: false, mode, saturate: saturate);
        return magnitude | (signed ? SignBit : 0UL);
    }

    /// <summary>The bits an infinity of the given sign becomes.</summary>
    public ulong Overflowed(bool negative, bool saturate = false) =>
        (saturate ? LargestBits : OverflowBits) | (negative ? SignBit : 0UL);

    /// <summary>The number that the low <c>BitWidth</c> bits stand for; for the formats of 8 bits and fewer.</summary>
    public double Decode(ulong bits)
    {
        var code = bits & (ulong.MaxValue >> ((sizeof(ulong) * 8) - BitWidth));
        var negative = (code & SignBit) != 0;
        var magnitude = code & ~SignBit;
        if (magnitude > LargestBits)
        {
            if (HasInfinity && magnitude == OverflowBits)
            {
                return negative ? double.NegativeInfinity : double.PositiveInfinity;
            }

            return double.NaN;
        }

        var fractionBits = Precision - 1;
        var field = (int)(magnitude >> fractionBits);
        var fraction = magnitude & ((1UL << fractionBits) - 1);
        var value = field == 0
            ? Math.ScaleB(fraction, MinSubnormalExponent)
            : Math.ScaleB((1UL << fractionBits) + fraction, MinSubnormalExponent + field - 1);
        return negative ? -value : value;
    }

    private static BinaryFormat Ieee(int width, int precision, int minimum, ulong sign, ulong infinity, ulong nan) =>
        new(precision, minimum, width, sign, infinity - 1, infinity, nan, HasInfinity: true, IsIeee: true);
}
