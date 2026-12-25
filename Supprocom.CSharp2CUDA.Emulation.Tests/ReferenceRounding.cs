using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>
/// Rounding worked out from the definition: every number is a whole multiple of 2^-Scale, and the result is found
/// among all the bit patterns of the format by comparing those whole numbers.
/// </summary>
internal static class ReferenceRounding
{
    public const int Scale = 1400;

    /// <summary>The exact value of a finite double, in units of 2^-Scale.</summary>
    public static BigInteger Exact(double x)
    {
        var bits = BitConverter.DoubleToInt64Bits(x);
        var field = (int)((bits >> 52) & 0x7FF);
        BigInteger significand = bits & 0xFFFFFFFFFFFFF;
        if (field != 0)
        {
            significand += 1L << 52;
        }

        var magnitude = significand << (Math.Max(field, 1) - 1075 + Scale);
        return bits < 0 ? -magnitude : magnitude;
    }

    public static float ToSingle(BigInteger magnitude, bool negative, ExactRounding.Mode mode)
    {
        // The pattern of infinity stands for 2^128, the next number if the exponent had no end.
        var bits = (uint)Pick(
            magnitude,
            negative,
            mode,
            0x7F800000,
            pattern => pattern == 0x7F800000 ? BigInteger.One << (128 + Scale) : Exact(BitConverter.UInt32BitsToSingle((uint)pattern)));
        return BitConverter.UInt32BitsToSingle(bits | (negative ? 0x80000000U : 0U));
    }

    public static double ToDouble(BigInteger magnitude, bool negative, ExactRounding.Mode mode)
    {
        var bits = Pick(
            magnitude,
            negative,
            mode,
            0x7FF0000000000000,
            pattern => pattern == 0x7FF0000000000000 ? BigInteger.One << (1024 + Scale) : Exact(BitConverter.UInt64BitsToDouble(pattern)));
        return BitConverter.UInt64BitsToDouble(bits | (negative ? 0x8000000000000000UL : 0UL));
    }

    private static ulong Pick(
        BigInteger magnitude, bool negative, ExactRounding.Mode mode, ulong infinity, Func<ulong, BigInteger> value)
    {
        // The largest pattern that isn't above the number.
        var low = 0UL;
        var high = infinity;
        while (low < high)
        {
            var middle = low + ((high - low + 1) / 2);
            (low, high) = value(middle) <= magnitude ? (middle, high) : (low, middle - 1);
        }

        if (low == infinity)
        {
            var toInfinity = mode == ExactRounding.Mode.NearestEven
                || mode == (negative ? ExactRounding.Mode.Down : ExactRounding.Mode.Up);
            return toInfinity ? infinity : infinity - 1;
        }

        if (value(low) == magnitude)
        {
            return low;
        }

        var below = magnitude - value(low);
        var above = value(low + 1) - magnitude;
        var away = mode switch
        {
            ExactRounding.Mode.NearestEven => above < below || (above == below && (low & 1) != 0),
            ExactRounding.Mode.Up => !negative,
            ExactRounding.Mode.Down => negative,
            _ => false,
        };
        return away ? low + 1 : low;
    }
}
