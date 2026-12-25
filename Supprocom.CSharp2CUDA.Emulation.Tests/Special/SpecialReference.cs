using System.Collections.Concurrent;
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.Special;

/// <summary>The special functions from their definitions, in BigFloat.</summary>
internal static class SpecialReference
{
    private static readonly ConcurrentDictionary<int, BigFloat> Pis = new();
    private static readonly ConcurrentDictionary<int, BigFloat> Ln2s = new();
    private static readonly ConcurrentDictionary<int, BigFloat> Gammas = new();

    public static BigFloat Int(long value, int precision) => BigFloat.Of(new BigInteger(value), precision);

    // Machin's formula.
    public static BigFloat Pi(int precision) => Pis.GetOrAdd(precision, static p =>
        (ArcSeries(Int(1, p + 8) / 5, alternate: true) * 16) - (ArcSeries(Int(1, p + 8) / 239, alternate: true) * 4));

    // ln 2 = 2 artanh(1/3).
    public static BigFloat Ln2(int precision) => Ln2s.GetOrAdd(precision, static p =>
        ArcSeries(Int(1, p + 8) / 3, alternate: false) * 2);

    // Brent and McMillan: gamma = A(n) / B(n) - ln n.
    public static BigFloat EulerGamma(int precision) => Gammas.GetOrAdd(precision, static p =>
    {
        const int logN = 7;
        const long n = 1 << logN;
        var working = p + 16;
        var a = -(Ln2(working) * logN);
        var b = Int(1, working);
        var u = a;
        var v = b;
        for (long k = 1; k < n || b.Magnitude > -working + v.Magnitude; k++)
        {
            b = b * (n * n) / (k * k);
            a = ((a * (n * n) / k) + b) / k;
            u += a;
            v += b;
        }

        return u / v;
    });

    public static BigFloat Exp(BigFloat x)
    {
        const int squarings = 12;
        var precision = x.Precision + 32;
        var k = (long)Math.Round(x.ToDouble() / Math.Log(2));
        var r = (x.With(precision) - (Ln2(precision) * k)).Scale(-squarings);
        var sum = Int(1, precision);
        var term = sum;
        for (var n = 1; !term.IsZero && term.Magnitude > -precision; n++)
        {
            term = term * r / n;
            sum += term;
        }

        for (var i = 0; i < squarings; i++)
        {
            sum *= sum;
        }

        return sum.Scale((int)k).With(x.Precision);
    }

    public static BigFloat Log(BigFloat x)
    {
        var precision = x.Precision + 16;
        var exponent = x.Magnitude;
        var m = x.With(precision).Scale(-exponent);
        var one = Int(1, precision);
        var sum = ArcSeries((m - one) / (m + one), alternate: false) * 2;
        return (sum + (Ln2(precision) * exponent)).With(x.Precision);
    }

    // erf x = 2/sqrt(pi) e^(-x^2) (x + 2 x^3 / 3 + 4 x^5 / 15 + ...), DLMF 7.6.2.
    public static BigFloat Erf(BigFloat x)
    {
        var precision = x.Precision;
        var twiceSquare = x * x * 2;
        var term = x;
        var sum = x;
        for (var n = 1; !term.IsZero && term.Magnitude > sum.Magnitude - precision; n++)
        {
            term = term * twiceSquare / ((2 * n) + 1);
            sum += term;
        }

        return Exp(-(x * x)) * sum * 2 / Pi(precision).Sqrt();
    }

    // erfcx x for x >= 0: from erf below 6, from the continued fraction (DLMF 7.9.3) above.
    public static BigFloat Erfcx(BigFloat x)
    {
        var precision = x.Precision;
        if (x.ToDouble() < 6)
        {
            // erfc is as small as e^(-36), 52 bits below 1.
            var wide = x.With(precision + 60);
            return (Exp(wide * wide) * (Int(1, wide.Precision) - Erf(wide))).With(precision);
        }

        var terms = x.ToDouble() < 12 ? 300 : 80;
        var value = x;
        for (var k = terms; k > 0; k--)
        {
            value = x + (Int(k, precision).Scale(-1) / value);
        }

        return Int(1, precision) / (value * Pi(precision).Sqrt());
    }

    public static BigFloat Erfc(BigFloat x) => x.Sign < 0
        ? Int(2, x.Precision) - Erfc(-x)
        : Exp(-(x * x)) * Erfcx(x);

    /// <summary>y with erf y = x, by Newton's method from a guess.</summary>
    public static BigFloat InverseErf(BigFloat x, double guess)
    {
        var precision = x.Precision;
        var y = BigFloat.Of(guess, precision);
        var half = Pi(precision).Sqrt().Scale(-1);
        for (var i = 0; i < 8; i++)
        {
            var step = (x - (y.Sign < 0 ? -Erf(-y) : Erf(y))) * half * Exp(y * y);
            y += step;
            if (step.IsZero || step.Magnitude < y.Magnitude - 90)
            {
                return y;
            }
        }

        throw new InvalidOperationException("Newton's method didn't converge.");
    }

    /// <summary>y with erfc y = t for 0 &lt; t &lt; 1, by Newton's method from a guess.</summary>
    public static BigFloat InverseErfc(BigFloat t, double guess)
    {
        var precision = t.Precision;
        var y = BigFloat.Of(guess, precision);
        var half = Pi(precision).Sqrt().Scale(-1);
        for (var i = 0; i < 8; i++)
        {
            var step = (Erfc(y) - t) * half * Exp(y * y);
            y += step;
            if (step.IsZero || step.Magnitude < y.Magnitude - 90)
            {
                return y;
            }
        }

        throw new InvalidOperationException("Newton's method didn't converge.");
    }

    // I_n for x >= 0 (DLMF 10.25.2).
    public static BigFloat ModifiedBessel(int order, double x)
    {
        const int precision = 140;
        var half = BigFloat.Of(x, precision).Scale(-1);
        var square = half * half;
        var term = Int(1, precision);
        for (var k = 1; k <= order; k++)
        {
            term = term * half / k;
        }

        var sum = term;
        for (long k = 1; !term.IsZero && (k < x || term.Magnitude > sum.Magnitude - precision); k++)
        {
            term = term * square / (k * (k + order));
            sum += term;
        }

        return sum;
    }

    // J_n for x > 0: the series (DLMF 10.2.2) below max(100, order^2), the asymptotic series (10.17.3) above.
    public static BigFloat BesselFirst(int order, double x)
    {
        if (x >= 100 && x >= (double)order * order)
        {
            return Hankel(order, x, second: false);
        }

        var precision = SeriesPrecision(order, x);
        var half = BigFloat.Of(x, precision).Scale(-1);
        var square = -(half * half);
        var term = Int(1, precision);
        for (var k = 1; k <= order; k++)
        {
            term = term * half / k;
        }

        var sum = term;
        for (long k = 1; !term.IsZero && (k < x || term.Magnitude > -precision + Math.Min(sum.Magnitude, 0)); k++)
        {
            term = term * square / (k * (k + order));
            sum += term;
        }

        return sum;
    }

    // Y_n for x > 0 (DLMF 10.8.1) below max(100, order^2), the asymptotic series (10.17.4) above.
    public static BigFloat BesselSecond(int order, double x)
    {
        if (x >= 100 && x >= (double)order * order)
        {
            return Hankel(order, x, second: true);
        }

        var precision = SeriesPrecision(order, x);
        var half = BigFloat.Of(x, precision).Scale(-1);
        var square = half * half;
        var one = Int(1, precision);

        // (n - k - 1)! / k! (x^2/4)^k for k < n.
        var finite = Int(0, precision);
        var power = one;
        for (var k = 0; k < order; k++)
        {
            var term = power;
            for (var i = 2; i <= order - k - 1; i++)
            {
                term *= i;
            }

            finite += term;
            power = power * square / (k + 1);
        }

        var leading = one;
        for (var k = 1; k <= order; k++)
        {
            leading = leading * half / k;
        }

        var lower = Int(0, precision);
        var upper = Int(0, precision);
        for (var k = 1; k <= order; k++)
        {
            upper += one / k;
        }

        var factor = leading;
        var gamma = EulerGamma(precision);
        var j = Int(0, precision);
        var digamma = Int(0, precision);
        for (long k = 0; !factor.IsZero && (k <= x || factor.Magnitude > -precision + Math.Min(j.Magnitude, 0)); k++)
        {
            j += factor;
            digamma += factor * (lower + upper - (gamma * 2));
            lower += one / (k + 1);
            upper += one / (k + order + 1);
            factor = -(factor * square) / ((k + 1) * (k + 1 + order));
        }

        var pi = Pi(precision);
        var inverse = one;
        for (var k = 0; k < order; k++)
        {
            inverse /= half;
        }

        return ((Log(half) * j * 2) - (finite * inverse) - digamma) / pi;
    }

    private static int SeriesPrecision(int order, double x) =>
        140 + (int)(1.5 * x) + (order == 0 ? 0 : (int)(order * Math.Log2(order + x + 2) / 4));

    private static BigFloat Hankel(int order, double x, bool second)
    {
        // x can be as large as 2^1024: 1200 bits for the reduction, then 160.
        const int wide = 1250;
        const int precision = 160;
        var pi = Pi(wide);
        var phase = BigFloat.Of(x, wide) - (pi * ((2 * order) + 1)).Scale(-2);
        var turns = phase / pi.Scale(1);
        var whole = turns.E >= 0 ? turns.M << turns.E : turns.M >> -turns.E;
        var angle = (phase - (pi.Scale(1) * BigFloat.Of(whole, wide))).With(precision);
        var square = angle * angle;
        var sine = angle;
        var sineTerm = angle;
        var cosine = Int(1, precision);
        var cosineTerm = cosine;
        for (var n = 1; !cosineTerm.IsZero && cosineTerm.Magnitude > -precision; n += 2)
        {
            cosineTerm = -(cosineTerm * square) / ((long)n * (n + 1));
            cosine += cosineTerm;
            sineTerm = -(sineTerm * square) / ((long)(n + 1) * (n + 2));
            sine += sineTerm;
        }

        var argument = BigFloat.Of(x, precision);
        var mu = 4L * order * order;
        var term = Int(1, precision);
        var p = term;
        var q = Int(0, precision);
        for (var m = 1; m < 150 && !term.IsZero && term.Magnitude > -precision; m++)
        {
            var odd = (2L * m) - 1;
            term = term * (mu - (odd * odd)) / (8L * m) / argument;
            var signed = (m & 2) == 0 ? term : -term;
            if (int.IsEvenInteger(m))
            {
                p += signed;
            }
            else
            {
                q += signed;
            }
        }

        var combined = second ? (sine * p) + (cosine * q) : (cosine * p) - (sine * q);
        return combined * (Int(2, precision) / (Pi(precision) * argument)).Sqrt();
    }

    // z + z^3/3 + z^5/5 + ..., with alternating signs for the arctangent.
    private static BigFloat ArcSeries(BigFloat z, bool alternate)
    {
        var square = z * z;
        if (alternate)
        {
            square = -square;
        }

        var power = z;
        var sum = z;
        for (var n = 3; !power.IsZero && power.Magnitude > -z.Precision - 8; n += 2)
        {
            power *= square;
            sum += power / n;
        }

        return sum;
    }
}
