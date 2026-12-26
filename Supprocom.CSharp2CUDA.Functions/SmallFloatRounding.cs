using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Exact rounding and saturated truncation helpers for 16-bit floating-point types.</summary>
internal static class SmallFloatRounding
{
    // UGG override: UGG7001
    // Why: these are the fixed bfloat16 bit-format constants (1 sign, 8 exponent, 7 fraction bits); with other values, rounding no longer matches CUDA's __nv_bfloat16.
    internal const ushort
        BFloat16CanonicalNan = 0x7FC0,
        BFloat16SignMask = 0x8000,
        BFloat16OneBits = 0x3F80;

    // UGG override: UGG7001
    // Why: these are the fixed bfloat16 bit-format constants (1 sign, 8 exponent, 7 fraction bits); with other values, rounding no longer matches CUDA's __nv_bfloat16.
    private const ushort BFloat16Inf = 0x7F80;

    // UGG override: UGG7001
    // Why: these are the fixed bfloat16 bit-format constants (1 sign, 8 exponent, 7 fraction bits); with other values, rounding no longer matches CUDA's __nv_bfloat16.
    private const int
        BFloat16Precision = 8,
        BFloat16FractionBits = 7,
        BFloat16MinQuantum = -133,
        BFloat16MaxField = 254;

    internal static BFloat16 DoubleToBFloat16(double value)
    {
        if (double.IsNaN(value))
        {
            return new BFloat16(BFloat16CanonicalNan);
        }

        if (double.IsInfinity(value))
        {
            return new BFloat16(double.IsNegative(value) ? (ushort)(BFloat16SignMask | BFloat16Inf) : BFloat16Inf);
        }

        var (negative, significand, exponent) = ExactRounding.Split(value);
        return new BFloat16(RoundExactToBFloat16(negative, significand, exponent));
    }

    internal static BFloat16 Int64ToBFloat16(long value)
    {
        var negative = value < 0;
        var magnitude = negative ? 0UL - (ulong)value : (ulong)value;
        return new BFloat16(RoundExactToBFloat16(negative, magnitude, 0));
    }

    internal static BFloat16 UInt64ToBFloat16(ulong value) =>
        new(RoundExactToBFloat16(false, value, 0));

    internal static sbyte ToSByteRz(double value) =>
        (sbyte)ToSignedRz(value, sbyte.MinValue, sbyte.MaxValue);

    internal static byte ToByteRz(double value) =>
        (byte)ToUnsignedRz(value, byte.MaxValue);

    internal static short ToInt16Rz(double value) =>
        (short)ToSignedRz(value, short.MinValue, short.MaxValue);

    internal static ushort ToUInt16Rz(double value) =>
        (ushort)ToUnsignedRz(value, ushort.MaxValue);

    internal static int ToInt32Rz(double value) =>
        (int)ToSignedRz(value, int.MinValue, int.MaxValue);

    internal static uint ToUInt32Rz(double value) =>
        (uint)ToUnsignedRz(value, uint.MaxValue);

    internal static long ToInt64Rz(double value) =>
        CudaCalls.__double2ll_rz(value);

    internal static ulong ToUInt64Rz(double value) =>
        CudaCalls.__double2ull_rz(value);

    internal static CLong ToCLongRz(double value) =>
        Unsafe.SizeOf<CLong>() == sizeof(int) ? new CLong(ToInt32Rz(value)) : new CLong((nint)ToInt64Rz(value));

    internal static CULong ToCULongRz(double value) =>
        Unsafe.SizeOf<CULong>() == sizeof(uint) ? new CULong(ToUInt32Rz(value)) : new CULong((nuint)ToUInt64Rz(value));

    private static ushort RoundExactToBFloat16(bool negative, ulong significand, int exponent)
    {
        var sign = negative ? BFloat16SignMask : (ushort)0;
        if (significand == 0)
        {
            return sign;
        }

        var length = (sizeof(ulong) * 8) - BitOperations.LeadingZeroCount(significand);
        var quantum = Math.Max(exponent + length - BFloat16Precision, BFloat16MinQuantum);
        var field = quantum - BFloat16MinQuantum;
        if (field >= BFloat16MaxField)
        {
            return (ushort)(sign | BFloat16Inf);
        }

        var shift = quantum - exponent;
        if (shift > sizeof(ulong) * 8)
        {
            return sign;
        }

        var kept = ShiftAndRoundNearestEven(significand, shift);
        var bits = (field << BFloat16FractionBits) + (int)kept;
        return (ushort)(sign | (bits >= BFloat16Inf ? BFloat16Inf : bits));
    }

    private static ulong ShiftAndRoundNearestEven(ulong significand, int shift)
    {
        if (shift <= 0)
        {
            return significand << -shift;
        }

        if (shift == sizeof(ulong) * 8)
        {
            var topBit = (significand >> ((sizeof(ulong) * 8) - 1)) != 0;
            var lowerBits = (significand & ((1UL << ((sizeof(ulong) * 8) - 1)) - 1)) != 0;
            return topBit && lowerBits ? 1UL : 0UL;
        }

        var halfMask = 1UL << (shift - 1);
        var kept = significand >> shift;
        var half = (significand & halfMask) != 0;
        var rest = (significand & (halfMask - 1)) != 0;
        return half && (rest || (kept & 1UL) != 0) ? kept + 1 : kept;
    }

    private static long ToSignedRz(double value, long min, long max)
    {
        if (double.IsNaN(value))
        {
            return 0;
        }

        var truncated = Math.Truncate(value);
        if (truncated <= min)
        {
            return min;
        }

        return truncated >= max ? max : (long)truncated;
    }

    private static ulong ToUnsignedRz(double value, ulong max)
    {
        if (double.IsNaN(value))
        {
            return 0;
        }

        var truncated = Math.Truncate(value);
        if (truncated <= 0)
        {
            return 0;
        }

        return truncated >= max ? max : (ulong)truncated;
    }
}
