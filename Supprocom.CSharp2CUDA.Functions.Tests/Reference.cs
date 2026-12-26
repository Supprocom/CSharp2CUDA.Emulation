using System.Numerics;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>Exact rational arithmetic with BigInteger, the oracle of the floating-point tests.</summary>
internal static class Reference
{
    /// <summary>(numerator / denominator) * 2^exponent, with the given sign, rounded into a format.</summary>
    public static double Round(
        bool negative, BigInteger numerator, BigInteger denominator, int exponent, Format format, Rounding mode)
    {
        var sign = negative ? -1.0 : 1.0;
        if (numerator.IsZero)
        {
            return Math.CopySign(0, sign);
        }

        // 2^top <= value < 2^(top + 1)
        var top = (int)(numerator.GetBitLength() - denominator.GetBitLength());
        if ((numerator << Math.Max(-top, 0)) < (denominator << Math.Max(top, 0)))
        {
            top--;
        }

        var unit = Math.Max(top + exponent, format.MinExponent) - (format.Precision - 1);
        var shift = exponent - unit;
        var scaled = numerator << Math.Max(shift, 0);
        var divisor = denominator << Math.Max(-shift, 0);
        var kept = (long)BigInteger.DivRem(scaled, divisor, out var rest);
        var half = (rest << 1).CompareTo(divisor);
        var away = mode switch
        {
            Rounding.NearestEven => half > 0 || (half == 0 && (kept & 1) != 0),
            Rounding.TowardZero => false,
            Rounding.Up => !negative && !rest.IsZero,
            _ => negative && !rest.IsZero,
        };
        if (away)
        {
            kept++;
        }

        if (kept == 1L << format.Precision)
        {
            kept >>= 1;
            unit++;
        }

        if (kept >= 1L << (format.Precision - 1) && unit + format.Precision - 1 > format.MaxExponent)
        {
            var toInfinity = mode == Rounding.NearestEven
                || (mode == Rounding.Up && !negative)
                || (mode == Rounding.Down && negative);
            var largest = Math.ScaleB((1L << format.Precision) - 1, format.MaxExponent - format.Precision + 1);
            return sign * (toInfinity ? double.PositiveInfinity : largest);
        }

        // kept has at most 53 bits and kept * 2^unit is representable, so both steps are exact.
        return sign * Math.ScaleB(kept, unit);
    }

    /// <summary>Equal bits, or both a NaN.</summary>
    public static void Same(double expected, double actual)
    {
        // The message is built for a failure only: formatting every case takes longer than the cases.
        if (!IsSame(expected, actual))
        {
            Assert.Fail(
                $"expected {expected:R} ({BitConverter.DoubleToInt64Bits(expected):X16}), "
                + $"got {actual:R} ({BitConverter.DoubleToInt64Bits(actual):X16})");
        }
    }

    public static bool IsSame(double expected, double actual) =>
        double.IsNaN(expected)
            ? double.IsNaN(actual)
            : BitConverter.DoubleToInt64Bits(expected) == BitConverter.DoubleToInt64Bits(actual);

    /// <summary>Zeros, denormals, ones, halves, thresholds, the largest numbers, infinities and a NaN.</summary>
    public static double[] DoubleEdges { get; } = WithNegatives(
    [
        0, double.Epsilon, 2 * double.Epsilon, 3 * double.Epsilon,
        Math.BitDecrement(2.2250738585072014E-308), 2.2250738585072014E-308,
        Math.BitIncrement(2.2250738585072014E-308), 1e-300, 0.25, 0.49999999999999994, 0.5,
        Math.BitIncrement(0.5), 0.75, Math.BitDecrement(1), 1, Math.BitIncrement(1), 1.5, 2, 2.5, 3, 3.5, 7,
        1e10 + 0.5, 4503599627370495.5, 4503599627370496, 9007199254740991, 9223372036854774784, 1e300,
        Math.BitDecrement(double.MaxValue), double.MaxValue, double.PositiveInfinity, double.NaN,
    ]);

    public static float[] SingleEdges { get; } =
    [
        .. WithNegatives(
        [
            0, float.Epsilon, 2 * float.Epsilon, 3 * float.Epsilon, MathF.BitDecrement(1.1754944E-38f),
            1.1754944E-38f, MathF.BitIncrement(1.1754944E-38f), 1e-30f, 0.25f, MathF.BitDecrement(0.5f), 0.5f,
            MathF.BitIncrement(0.5f), 0.75f, MathF.BitDecrement(1), 1, MathF.BitIncrement(1), 1.5f, 2, 2.5f, 3,
            3.5f, 7, 100000.5f, 8388607.5f, 8388608, 16777215, 9.223371e18f, 1e30f,
            MathF.BitDecrement(float.MaxValue), float.MaxValue, float.PositiveInfinity, float.NaN,
        ]).Select(x => (float)x),
    ];

    public static IEnumerable<double> RandomDoubles(ulong seed, int count) =>
        Inputs.Random(seed, count).Select(BitConverter.UInt64BitsToDouble);

    public static IEnumerable<float> RandomSingles(ulong seed, int count) =>
        Inputs.Random(seed, count).Select(bits => BitConverter.UInt32BitsToSingle((uint)(bits >> 32)));

    private static double[] WithNegatives(double[] values) => [.. values, .. values.Select(x => -x)];
}
