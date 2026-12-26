namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

/// <summary>Double references where .NET has no function of its own, built from definitions and series.</summary>
internal static class References
{
    /// <summary>The margin for the series below, whose own error stays some hundred times smaller.</summary>
    public const double SeriesError = 1.0 / (1L << 40);

    private const double EulerGamma = 0.5772156649015328606;

    // |x - 1| and |x - 2| below this take the series around the zeros of log gamma
    private const double NearZero = 0.25;

    private static readonly double[] Zeta = ZetaMinusOne(40);

    // e^x - 1 = 2 sinh(x/2) e^(x/2), which loses nothing near 0
    public static double ExpMinusOne(double x) =>
        Math.Abs(x) < 1 ? 2 * Math.Sinh(x / 2) * Math.Exp(x / 2) : Math.Exp(x) - 1;

    // ln(1 + x) = 2 atanh(x / (x + 2)); away from 0 the sum 1 + x costs nothing that counts
    public static double LogOnePlus(double x) =>
        Math.Abs(x) < 0.5 ? 2 * Math.Atanh(x / (x + 2)) : Math.Log(1 + x);

    public static double SinPi(double x) => TurnedSine(x, 0);

    public static double CosPi(double x) => TurnedSine(x, 1);

    public static double Erf(double x)
    {
        var a = Math.Abs(x);
        return a < 2 ? ErfSeries(x) : Math.CopySign(1 - ErfcFraction(a), x);
    }

    public static double Erfc(double x)
    {
        if (x < 2)
        {
            return x > -2 ? 1 - ErfSeries(x) : 2 - ErfcFraction(-x);
        }

        return ErfcFraction(x);
    }

    public static double Gamma(double x)
    {
        if (double.IsNaN(x) || double.IsNegativeInfinity(x) || (x < 0 && x == Math.Floor(x)))
        {
            return double.NaN;
        }

        if (x == 0 || Math.Abs(x) < 1.0 / (1 << 30))
        {
            // gamma(x) = 1/x - Euler's constant + O(x)
            return (1 / x) - EulerGamma;
        }

        if (x < 0)
        {
            // reflection: gamma(x) gamma(1 - x) = pi / sin(pi x)
            return Math.PI / (SinPi(x) * Gamma(1 - x));
        }

        if (x > 200)
        {
            return double.PositiveInfinity;
        }

        var product = 1.0;
        for (; x < 10; x++)
        {
            product *= x;
        }

        return Math.Exp(Stirling(x)) / product;
    }

    public static double LogGamma(double x)
    {
        if (double.IsNaN(x))
        {
            return x;
        }

        if (double.IsInfinity(x) || (x <= 0 && x == Math.Floor(x)))
        {
            return double.PositiveInfinity;
        }

        if (Math.Abs(x) < 1.0 / (1 << 30))
        {
            return (-EulerGamma * x) - Math.Log(Math.Abs(x));
        }

        if (x < 0)
        {
            return Math.Log(Math.PI / Math.Abs(SinPi(x))) - LogGamma(1 - x);
        }

        if (Math.Abs(x - 1) < NearZero)
        {
            return LogGammaNearTwo(x - 1) - LogOnePlus(x - 1);
        }

        if (Math.Abs(x - 2) < NearZero)
        {
            return LogGammaNearTwo(x - 2);
        }

        var product = 1.0;
        for (; x < 10; x++)
        {
            product *= x;
        }

        return Stirling(x) - Math.Log(product);
    }

    // sin(pi (x + quarters / 2)), reduced exactly to an angle of at most pi/4
    private static double TurnedSine(double x, int quarters)
    {
        if (!double.IsFinite(x))
        {
            return double.NaN;
        }

        // every float of magnitude 2^24 or more is an even integer
        var reduced = x % 2.0;
        var half = Math.Round(reduced * 2);
        var angle = (reduced - (half / 2)) * Math.PI;
        var quadrant = ((int)half + quarters) & 3;
        var value = quadrant switch
        {
            0 => Math.Sin(angle),
            1 => Math.Cos(angle),
            2 => -Math.Sin(angle),
            _ => -Math.Cos(angle),
        };

        // C's sinpi(n) has the sign of n, and cospi(n + 1/2) is +0
        return value == 0 ? Math.CopySign(0.0, quarters == 0 ? x : 1.0) : value;
    }

    // erf(x) = 2/sqrt(pi) sum (-1)^n x^(2n+1) / (n! (2n+1)), for |x| below 2
    private static double ErfSeries(double x)
    {
        var term = x;
        var sum = x;
        for (var n = 1; Math.Abs(term) > Math.Abs(sum) * 1e-18; n++)
        {
            term *= -x * x / n;
            sum += term / ((2 * n) + 1);
        }

        return sum * 2 / Math.Sqrt(Math.PI);
    }

    // erfc(x) = e^(-x^2)/sqrt(pi) / (x + (1/2)/(x + 1/(x + (3/2)/(x + ...)))), for x of 2 and more
    private static double ErfcFraction(double x)
    {
        // below erfc(30) the value is under every float
        if (x > 30)
        {
            return 0;
        }

        // the depth it takes falls with x^2
        var depth = 8 + (int)(400 / (x * x));
        var tail = x;
        for (var k = depth; k > 0; k--)
        {
            tail = x + (k / 2.0 / tail);
        }

        return Math.Exp(-x * x) / Math.Sqrt(Math.PI) / tail;
    }

    // ln gamma(x) for x of 10 and more, with the Bernoulli numbers' terms
    private static double Stirling(double x)
    {
        var i = 1 / x;
        var s = i * i;
        var tail = i * ((1.0 / 12) + (s * ((-1.0 / 360) + (s * ((1.0 / 1260) + (s * ((-1.0 / 1680)
            + (s * ((1.0 / 1188) + (s * ((-691.0 / 360360) + (s / 156))))))))))));
        return ((x - 0.5) * Math.Log(x)) - x + (0.5 * Math.Log(2 * Math.PI)) + tail;
    }

    // ln gamma(2 + z) = z (1 - g) + sum over k of 2 and more of (-1)^k (zeta(k) - 1) z^k / k
    private static double LogGammaNearTwo(double z)
    {
        var sum = 0.0;
        for (var k = Zeta.Length - 1; k >= 2; k--)
        {
            sum = (sum * -z) + (Zeta[k] / k);
        }

        return z * (1 - EulerGamma + (z * sum));
    }

    // zeta(k) - 1: the terms up to 20, and Euler and Maclaurin's formula for the rest
    private static double[] ZetaMinusOne(int count)
    {
        const double n = 20;
        var values = new double[count];
        for (var k = 2; k < count; k++)
        {
            var rest = (Math.Pow(n, 1 - k) / (k - 1)) - (Math.Pow(n, -k) / 2) + (k * Math.Pow(n, -k - 1) / 12)
                - (k * (k + 1.0) * (k + 2) * Math.Pow(n, -k - 3) / 720);
            var sum = rest;
            for (var m = (int)n; m >= 2; m--)
            {
                sum += Math.Pow(m, -k);
            }

            values[k] = sum;
        }

        return values;
    }
}
