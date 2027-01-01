using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Exact single-rounding conversion helpers between IEEE 754 binary16/bfloat16, floats, doubles, and integers.</summary>
internal static class SmallFloatConversion
{
    internal static readonly Format16 Binary16 = new(
        SignMask: 0x8000,
        InfBits: 0x7C00,
        CanonicalNan: 0x7E00,
        Precision: 11,
        FractionBits: 10,
        MinQuantum: -24,
        MaxField: 30);

    internal static readonly Format16 BFloat16Format = new(
        SignMask: SmallFloatRounding.BFloat16SignMask,
        InfBits: 0x7F80,
        CanonicalNan: SmallFloatRounding.BFloat16CanonicalNan,
        Precision: 8,
        FractionBits: 7,
        MinQuantum: -133,
        MaxField: 254);

    internal static Half FloatToHalf(float value, ExactRounding.Mode mode) =>
        BitConverter.UInt16BitsToHalf(RoundDouble(value, mode, Binary16));

    internal static Half DoubleToHalf(double value, ExactRounding.Mode mode) =>
        BitConverter.UInt16BitsToHalf(RoundDouble(value, mode, Binary16));

    internal static Half Int64ToHalf(long value, ExactRounding.Mode mode) =>
        BitConverter.UInt16BitsToHalf(RoundInt64(value, mode, Binary16));

    internal static Half UInt64ToHalf(ulong value, ExactRounding.Mode mode) =>
        BitConverter.UInt16BitsToHalf(RoundUInt64(value, mode, Binary16));

    internal static BFloat16 FloatToBFloat16(float value, ExactRounding.Mode mode) =>
        new(RoundDouble(value, mode, BFloat16Format));

    internal static BFloat16 Int64ToBFloat16(long value, ExactRounding.Mode mode) =>
        new(RoundInt64(value, mode, BFloat16Format));

    internal static BFloat16 UInt64ToBFloat16(ulong value, ExactRounding.Mode mode) =>
        new(RoundUInt64(value, mode, BFloat16Format));

    internal static sbyte ToSByte(double value, ExactRounding.Mode mode) =>
        (sbyte)ToSigned(value, sbyte.MinValue, sbyte.MaxValue, mode);

    internal static byte ToByte(double value, ExactRounding.Mode mode) =>
        (byte)ToUnsigned(value, byte.MaxValue, mode);

    internal static short ToInt16(double value, ExactRounding.Mode mode) =>
        (short)ToSigned(value, short.MinValue, short.MaxValue, mode);

    internal static ushort ToUInt16(double value, ExactRounding.Mode mode) =>
        (ushort)ToUnsigned(value, ushort.MaxValue, mode);

    internal static int ToInt32(double value, ExactRounding.Mode mode) =>
        (int)ToSigned(value, int.MinValue, int.MaxValue, mode);

    internal static uint ToUInt32(double value, ExactRounding.Mode mode) =>
        (uint)ToUnsigned(value, uint.MaxValue, mode);

    private static ushort RoundDouble(double value, ExactRounding.Mode mode, Format16 format)
    {
        if (double.IsNaN(value))
        {
            return format.CanonicalNan;
        }

        if (double.IsInfinity(value))
        {
            return double.IsNegative(value) ? (ushort)(format.SignMask | format.InfBits) : format.InfBits;
        }

        var (negative, significand, exponent) = ExactRounding.Split(value);
        return RoundExact(negative, significand, exponent, mode, format);
    }

    private static ushort RoundInt64(long value, ExactRounding.Mode mode, Format16 format)
    {
        var negative = value < 0;
        var magnitude = negative ? 0UL - unchecked((ulong)value) : (ulong)value;
        return RoundExact(negative, magnitude, 0, mode, format);
    }

    private static ushort RoundUInt64(ulong value, ExactRounding.Mode mode, Format16 format) =>
        RoundExact(false, value, 0, mode, format);

    private static ushort RoundExact(
        bool negative, ulong significand, int exponent, ExactRounding.Mode mode, Format16 format)
    {
        var sign = negative ? format.SignMask : (ushort)0;
        if (significand == 0)
        {
            return sign;
        }

        var length = (sizeof(ulong) * 8) - BitOperations.LeadingZeroCount(significand);
        var quantum = Math.Max(exponent + length - format.Precision, format.MinQuantum);
        var field = quantum - format.MinQuantum;
        if (field >= format.MaxField)
        {
            return Overflow(sign, negative, mode, format);
        }

        var (kept, half, rest) = Shift(significand, quantum - exponent);
        var away = mode switch
        {
            ExactRounding.Mode.NearestEven => half && (rest || (kept & 1UL) != 0),
            ExactRounding.Mode.Up => !negative && (half || rest),
            ExactRounding.Mode.Down => negative && (half || rest),
            _ => false,
        };
        if (away)
        {
            kept++;
        }

        var bits = (field << format.FractionBits) + (int)kept;
        return bits >= format.InfBits
            ? Overflow(sign, negative, mode, format)
            : (ushort)(sign | (ushort)bits);
    }

    internal static (ulong Kept, bool Half, bool Sticky) Shift(ulong significand, int shift)
    {
        if (shift <= 0)
        {
            return (significand << -shift, false, false);
        }

        if (shift > sizeof(ulong) * 8)
        {
            return (0, false, true);
        }

        var halfMask = 1UL << (shift - 1);
        var kept = shift == sizeof(ulong) * 8 ? 0UL : significand >> shift;
        return (kept, (significand & halfMask) != 0, (significand & (halfMask - 1)) != 0);
    }

    private static ushort Overflow(ushort sign, bool negative, ExactRounding.Mode mode, Format16 format)
    {
        var toInfinity = mode == ExactRounding.Mode.NearestEven
            || (mode == ExactRounding.Mode.Up && !negative)
            || (mode == ExactRounding.Mode.Down && negative);
        return (ushort)(sign | (toInfinity ? format.InfBits : (ushort)(format.InfBits - 1)));
    }

    private static long ToSigned(double value, long min, long max, ExactRounding.Mode mode)
    {
        if (double.IsNaN(value))
        {
            return 0;
        }

        var rounded = RoundToInteger(value, mode);
        if (rounded <= min)
        {
            return min;
        }

        return rounded >= max ? max : (long)rounded;
    }

    private static ulong ToUnsigned(double value, ulong max, ExactRounding.Mode mode)
    {
        if (double.IsNaN(value))
        {
            return 0;
        }

        var rounded = RoundToInteger(value, mode);
        if (rounded <= 0)
        {
            return 0;
        }

        return rounded >= max ? max : (ulong)rounded;
    }

    private static double RoundToInteger(double value, ExactRounding.Mode mode) =>
        mode switch
        {
            ExactRounding.Mode.NearestEven => Math.Round(value, MidpointRounding.ToEven),
            ExactRounding.Mode.Up => Math.Ceiling(value),
            ExactRounding.Mode.Down => Math.Floor(value),
            _ => Math.Truncate(value),
        };

    [StructLayout(LayoutKind.Auto)]
    internal readonly record struct Format16(
        ushort SignMask,
        ushort InfBits,
        ushort CanonicalNan,
        int Precision,
        int FractionBits,
        int MinQuantum,
        int MaxField);
}
