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

    // ln(mantissa * 2^scale) in fixed point, for mantissa > 0: e ln 2 + 2 artanh((m - 1) / (m + 1)), m in [0.75, 1.5).
    internal static BigInteger Logarithm(BigInteger mantissa, int scale)
    {
        var e = (int)mantissa.GetBitLength() - 1;
        var m = e <= Precision ? mantissa << (Precision - e) : mantissa >> (e - Precision);
        if (m > One + (One >> 1))
        {
            m >>= 1;
            e++;
        }

        return (((e + scale) * GuardedLn2) >> Guard) + TwiceArtanh(((m - One) * One) / (m + One));
    }

    // ln x for a finite x > 0, subnormal ones too.
    internal static BigInteger Logarithm(double x)
    {
        var (mantissa, scale) = Parts(x);
        return Logarithm(mantissa, scale);
    }

    // ln(1 + x) for a finite x > -1; 1 + x is exact here, also where a double would round it.
    internal static BigInteger LogarithmOfOnePlus(double x)
    {
        if (Math.Abs(x) < 0.25)
        {
            var y = Fixed(x);
            return TwiceArtanh((y * One) / ((2 * One) + y));
        }

        var (mantissa, scale) = Parts(Math.Abs(x));
        var signed = x < 0 ? -mantissa : mantissa;
        return scale >= 0
            ? Logarithm(BigInteger.One + (signed << scale), 0)
            : Logarithm((BigInteger.One << -scale) + signed, scale);
    }

    // x = mantissa * 2^scale, for a finite x > 0.
    private static (BigInteger Mantissa, int Scale) Parts(double x)
    {
        var bits = BitConverter.DoubleToInt64Bits(x);
        var exponent = (int)(bits >> 52);
        var mantissa = (bits & 0xfffffffffffff) | (exponent == 0 ? 0 : 1L << 52);
        return (mantissa, Math.Max(exponent, 1) - 1075);
    }

    // 2 artanh(z) for |z| < 1 in fixed point; the divisions round toward zero, so the terms reach zero.
    private static BigInteger TwiceArtanh(BigInteger z)
    {
        var square = (z * z) / One;
        BigInteger power = z, sum = BigInteger.Zero;
        for (var n = 1; !power.IsZero; n += 2)
        {
            sum += power / n;
            power = power * square / One;
        }

        return 2 * sum;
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

    // Bits that keep the remainder of the largest double modulo pi/2 exact to far below the precision.
    private const int PiPrecision = 1500;

    // pi = 16 atan(1/5) - 4 atan(1/239), with PiPrecision bits.
    private static readonly BigInteger LongPi =
        ((16 * ArctanOfInverse(5)) - (4 * ArctanOfInverse(239))) >> Guard;

    internal static readonly BigInteger Pi = LongPi >> (PiPrecision - Precision);

    // sin r and cos r by their series, r and the results in fixed point.
    internal static (BigInteger Sine, BigInteger Cosine) SineAndCosine(BigInteger r)
    {
        BigInteger term = One, sine = BigInteger.Zero, cosine = One;
        for (var n = 1; !term.IsZero; n++)
        {
            term = term * r / One / n;
            var signed = (n & 2) == 0 ? term : -term;
            if ((n & 1) == 0)
                cosine += signed;
            else
                sine += signed;
        }

        return (sine, cosine);
    }

    // sin x and cos x in fixed point, for any finite x.
    internal static (BigInteger Sine, BigInteger Cosine) SineAndCosineOfRadians(double x)
    {
        var y = Fixed(Math.Abs(x)) << (PiPrecision - Precision);
        var halfPi = LongPi >> 1;
        var quadrant = (y + (halfPi >> 1)) / halfPi;
        var (sine, cosine) = Turned((int)(quadrant % 4), (y - (quadrant * halfPi)) >> (PiPrecision - Precision));
        return (x < 0 ? -sine : sine, cosine);
    }

    // sin(pi x) and cos(pi x) in fixed point.
    internal static (BigInteger Sine, BigInteger Cosine) SineAndCosineOfHalfTurns(double x)
    {
        var y = Fixed(x);
        var halves = ((2 * y) + (One >> 1)) >> Precision;
        var rest = y - (halves * (One >> 1));
        return Turned((int)(halves & 3), rest * Pi / One);
    }

    // sin and cos of r + quadrant * pi/2.
    private static (BigInteger Sine, BigInteger Cosine) Turned(int quadrant, BigInteger r)
    {
        var (sine, cosine) = SineAndCosine(r);
        for (var i = 0; i < quadrant; i++)
            (sine, cosine) = (cosine, -sine);
        return (sine, cosine);
    }

    // atan(1/d) with PiPrecision + Guard bits.
    private static BigInteger ArctanOfInverse(int d)
    {
        var power = (BigInteger.One << (PiPrecision + Guard)) / d;
        var sum = BigInteger.Zero;
        for (var n = 1; !power.IsZero; n += 2)
        {
            sum += (n & 2) == 0 ? power / n : -(power / n);
            power /= d * d;
        }

        return sum;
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

    // ln z, for z > 0 in fixed point.
    internal static BigInteger Logarithm(BigInteger z) => Logarithm(z, -Precision);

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

    // |x| in units of 2^-1074, which is exact for every finite double.
    internal static BigInteger Units(double x)
    {
        var (mantissa, scale) = Parts(Math.Abs(x));
        return mantissa << (scale + 1074);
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

    // atan(z) for 0 <= z <= 1 in fixed point: halve the angle until z <= 2^-8, then the series.
    private static BigInteger Arctangent(BigInteger z)
    {
        var halvings = 0;
        for (; z > One >> 8; halvings++)
            z = z * One / (One + SquareRoot((One * One) + (z * z)));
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
