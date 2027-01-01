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

    // For the arc functions: pi = 4 atan(1).
    internal static readonly BigInteger Pi = 4 * Arctangent(One);

    // |x| in units of 2^-1074, which is exact for every finite double.
    internal static BigInteger Units(double x)
    {
        var bits = BitConverter.DoubleToInt64Bits(x);
        var exponent = (int)((bits >> 52) & 0x7ff);
        var mantissa = (bits & 0xfffffffffffff) | (exponent == 0 ? 0 : 1L << 52);
        return new BigInteger(mantissa) << (Math.Max(exponent, 1) - 1);
    }

    // The angle of (x, y), for positive integers x and y: value * 2^scale.
    internal static (BigInteger Value, int Scale) Angle(BigInteger y, BigInteger x)
    {
        var gap = (int)(y.GetBitLength() - x.GetBitLength());

        // Here atan(y/x) is y/x up to a relative error of 2^-198.
        if (gap < -100)
            return ((y << (Precision - gap)) / x, gap - Precision);
        return y <= x
            ? (Arctangent((y << Precision) / x), -Precision)
            : ((Pi >> 1) - Arctangent((x << Precision) / y), -Precision);
    }

    // The largest integer whose square is at most value > 0.
    internal static BigInteger Root(BigInteger value)
    {
        var root = BigInteger.One << (int)((value.GetBitLength() + 1) / 2);
        while (true)
        {
            var next = (root + (value / root)) >> 1;
            if (next >= root)
                return root;
            root = next;
        }
    }

    // atan(z) for 0 <= z <= 1 in fixed point: halve the angle until z <= 2^-8, then the series.
    private static BigInteger Arctangent(BigInteger z)
    {
        var halvings = 0;
        for (; z > One >> 8; halvings++)
            z = z * One / (One + Root((One * One) + (z * z)));
        var square = z * z / One;
        var sum = BigInteger.Zero;
        var power = z;
        for (var n = 1; !power.IsZero; n += 2)
        {
            sum += ((n & 2) == 0 ? power : -power) / n;
            power = power * square / One;
        }

        return sum << halvings;
    }
}
