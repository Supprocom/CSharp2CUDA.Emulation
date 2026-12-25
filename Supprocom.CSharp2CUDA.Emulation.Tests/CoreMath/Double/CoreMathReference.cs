namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

// erf, erfc, tgamma and lgamma from textbook formulas, for .NET has none of them: independent of
// CORE-MATH and accurate to a few ulp.
internal static class CoreMathReference
{
    private const decimal Ln2 = 0.6931471805599453094172321215m;
    private const decimal HalfLnTwoPi = 0.9189385332046727417803297364m;
    private const decimal TwoOverRootPi = 1.1283791670955125738961589031m;

    internal static double Erf(double x) =>
        Math.Abs(x) <= 3 ? (double)Series(x) * x : Math.CopySign(1 - Fraction(Math.Abs(x)), x);

    internal static double Erfc(double x)
    {
        if (Math.Abs(x) <= 3)
        {
            return (double)(1 - Series(x) * Exact(x));
        }

        return x > 0 ? Fraction(x) : 2 - Fraction(-x);
    }

    // erf(x)/x = 2/sqrt(pi) * sum of (-x^2)^n / (n! (2n+1)), in decimal.
    private static decimal Series(double x)
    {
        var square = Exact(x) * Exact(x);
        decimal power = 1, sum = 1;
        for (var n = 1; power != 0; n++)
        {
            power *= -square / n;
            sum += power / (2 * n + 1);
        }

        return sum * TwoOverRootPi;
    }

    // Laplace's continued fraction of erfc for x > 3.
    private static double Fraction(double x)
    {
        var tail = x;
        for (var n = 120; n >= 1; n--)
        {
            tail = x + (n / 2.0 / tail);
        }

        var high = x * x;
        var low = Math.FusedMultiplyAdd(x, x, -high);
        return Math.Exp(-high) * Math.Exp(-low) / Math.Sqrt(Math.PI) / tail;
    }

    internal static double Tgamma(double x)
    {
        var (logarithm, sign) = LogGamma(x);
        var twos = decimal.Floor(logarithm / Ln2);
        return sign * Math.ScaleB((double)Exponential(logarithm - twos * Ln2), (int)twos);
    }

    internal static double Lgamma(double x) => (double)LogGamma(x).Logarithm;

    // ln|Gamma(x)| and the sign of Gamma(x): Stirling's series at z = x + n >= 60, and
    // Gamma(x) = Gamma(z) / (x (x+1) ... (z-1)).
    private static (decimal Logarithm, int Sign) LogGamma(double x)
    {
        var z = Exact(x);
        decimal product = 1;
        var twos = 0;
        var sign = 1;
        for (; z < 60; z++)
        {
            product *= Math.Abs(z);
            sign = z < 0 ? -sign : sign;
            for (; product > 1_000_000_000_000m; twos += 32)
            {
                product /= 4294967296m;
            }

            for (; product < 0.000001m; twos -= 32)
            {
                product *= 4294967296m;
            }
        }

        var inverse = 1 / z;
        var square = inverse * inverse;
        // B_2k / (2k (2k - 1))
        decimal[] terms =
        [
            1m / 12, -1m / 360, 1m / 1260, -1m / 1680, 1m / 1188, -691m / 360360, 1m / 156, -3617m / 122400,
        ];
        decimal series = 0, power = inverse;
        foreach (var term in terms)
        {
            series += term * power;
            power *= square;
        }

        var stirling = (z - 0.5m) * Logarithm(z) - z + HalfLnTwoPi + series;
        return (stirling - Logarithm(product) - twos * Ln2, sign);
    }

    // ln y = k ln 2 + 2 artanh((m - 1)/(m + 1)) with y = m 2^k and 1 <= m < 2.
    private static decimal Logarithm(decimal y)
    {
        var k = 0;
        for (; y >= 2; k++)
        {
            y /= 2;
        }

        for (; y < 1; k--)
        {
            y *= 2;
        }

        var t = (y - 1) / (y + 1);
        var square = t * t;
        decimal power = t, sum = t;
        for (var n = 3; power != 0; n += 2)
        {
            power *= square;
            sum += power / n;
        }

        return k * Ln2 + 2 * sum;
    }

    private static decimal Exponential(decimal y)
    {
        decimal term = 1, sum = 1;
        for (var n = 1; term != 0; n++)
        {
            term *= y / n;
            sum += term;
        }

        return sum;
    }

    // A double as a decimal, to decimal's 28 places.
    private static decimal Exact(double x)
    {
        var bits = BitConverter.DoubleToInt64Bits(x);
        var exponent = (int)((bits >> 52) & 0x7ff);
        var mantissa = (bits & 0xfffffffffffff) | (exponent == 0 ? 0 : 1L << 52);
        var value = (decimal)mantissa;
        for (var e = Math.Max(exponent, 1) - 1075; e != 0; e -= Math.Sign(e))
        {
            value = e > 0 ? value * 2 : value / 2;
        }

        return bits < 0 ? -value : value;
    }
}
