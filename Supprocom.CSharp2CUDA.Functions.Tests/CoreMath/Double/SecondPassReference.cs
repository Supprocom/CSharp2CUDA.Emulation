using System.Numerics;
using Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

// Fixed-point arithmetic in BigInteger that checks the kernels of the second pass and shares nothing with them.
internal static class SecondPassReference
{
    internal const int Precision = 400;
    private const int Guard = 32;

    internal static readonly BigInteger One = BigInteger.One << Precision;

    // ln 2 = 2 artanh(1/3), ln 10 = 3 ln 2 + 2 artanh(1/9).
    private static readonly BigInteger GuardedLn2 = TwiceArtanhOfInverse(3);
    internal static readonly BigInteger Ln2 = GuardedLn2 >> Guard;
    internal static readonly BigInteger Ln10 = ((3 * GuardedLn2) + TwiceArtanhOfInverse(9)) >> Guard;

    // SplitMix64.
    internal static ulong Next(ref ulong state)
    {
        state += 0x9e3779b97f4a7c15UL;
        var z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
        return z ^ (z >> 31);
    }

    // x in fixed point; exact for every argument used here.
    internal static BigInteger Fixed(double x)
    {
        var bits = BitConverter.DoubleToInt64Bits(x);
        var exponent = (int)((bits >> 52) & 0x7ff);
        var mantissa = (bits & 0xfffffffffffff) | (exponent == 0 ? 0 : 1L << 52);
        var value = new BigInteger(mantissa) << (Precision + Math.Max(exponent, 1) - 1075);
        return bits < 0 ? -value : value;
    }

    // e^y = value * 2^exponent, with y and value in fixed point and value near 1.
    internal static (BigInteger Value, int Exponent) Exponential(BigInteger y)
    {
        var k = (int)Math.Round((double)y / (double)Ln2);
        var r = y - ((k * GuardedLn2) >> Guard);
        return (One + SeriesMinusOne(r), k);
    }

    // The sum of r^n / n! from n = 1 on; the divisions round toward zero, so the terms reach zero.
    internal static BigInteger SeriesMinusOne(BigInteger r)
    {
        BigInteger term = One, sum = BigInteger.Zero;
        for (var n = 1; !term.IsZero; n++)
        {
            term = term * r / One / n;
            sum += term;
        }

        return sum;
    }

    // 2 artanh(1/d) with Guard more bits than the fixed point has.
    private static BigInteger TwiceArtanhOfInverse(int d)
    {
        var power = (BigInteger.One << (Precision + Guard)) / d;
        var sum = BigInteger.Zero;
        for (var n = 1; !power.IsZero; n += 2)
        {
            sum += power / n;
            power /= d * d;
        }

        return 2 * sum;
    }

    // |result - expected * 2^scale| < 2^-bits * |expected * 2^scale|, computed exactly.
    internal static bool Close(Dint64 result, BigInteger expected, int scale, int bits)
    {
        var got = (BigInteger)result.Mantissa * (result.Sign == 0 ? 1 : -1);
        var power = (int)result.Exponent - 127;
        var common = Math.Min(power, scale);
        var reference = expected << (scale - common);
        var difference = BigInteger.Abs((got << (power - common)) - reference);
        return difference << bits < BigInteger.Abs(reference);
    }

    // The hyperbolic functions and their inverses of y, with y and the result in fixed point.
    internal static BigInteger Sinh(BigInteger y) => (Power(y) - Power(-y)) / 2;

    internal static BigInteger Cosh(BigInteger y) => (Power(y) + Power(-y)) / 2;

    internal static BigInteger Tanh(BigInteger y) => ((Power(y) - Power(-y)) << Precision) / (Power(y) + Power(-y));

    internal static BigInteger Asinh(BigInteger y) => Logarithm(y + SquareRoot((y * y) + (One * One)));

    // For y > 1.
    internal static BigInteger Acosh(BigInteger y) => Logarithm(y + SquareRoot((y * y) - (One * One)));

    // For |y| < 1.
    internal static BigInteger Atanh(BigInteger y) => Logarithm(((One + y) << Precision) / (One - y)) / 2;

    // log z = e ln 2 + 2 artanh((m - 1) / (m + 1)) with z = 2^e m and m in [1, 2), for z > 0 in fixed point.
    internal static BigInteger Logarithm(BigInteger z)
    {
        var e = (int)z.GetBitLength() - 1 - Precision;
        var m = e >= 0 ? z >> e : z << -e;
        while (m >= 2 * One)
        {
            m >>= 1;
            e++;
        }

        while (m < One)
        {
            m <<= 1;
            e--;
        }

        var power = ((m - One) << Precision) / (m + One);
        var square = (power * power) >> Precision;
        var sum = BigInteger.Zero;
        for (var n = 1; !power.IsZero; n += 2)
        {
            sum += power / n;
            power = (power * square) >> Precision;
        }

        return (2 * sum) + ((e * GuardedLn2) >> Guard);
    }

    // The integer part of the square root of n > 0, by Newton's steps from above.
    internal static BigInteger SquareRoot(BigInteger n)
    {
        var root = BigInteger.One << (int)((n.GetBitLength() / 2) + 1);
        while (true)
        {
            var next = (root + (n / root)) >> 1;
            if (next >= root)
                return root;
            root = next;
        }
    }

    private static BigInteger Power(BigInteger y)
    {
        var (value, exponent) = Exponential(y);
        return exponent >= 0 ? value << exponent : value >> -exponent;
    }
}
