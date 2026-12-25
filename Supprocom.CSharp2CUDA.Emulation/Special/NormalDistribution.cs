namespace Supprocom.CSharp2CUDA.Emulation.Special;

// The error functions' public results, with CUDA's special values.
internal static class NormalDistribution
{
    // UGG override: UGG7001
    // Why: beyond +-60 the distribution function is 1 or far below the smallest double, so these only
    // keep infinity and huge values out of the arithmetic.
    private const double
        NormalTail = 60;

    // UGG override: UGG7001
    // Why: these are the ends of the inverses' domains and the points between which 1 - t is exact.
    private const double
        One = 1, // the largest argument of erfinv and normcdfinv
        Two = 2, // the largest argument of erfcinv
        LowerSplit = 0.5, // below it erfcinv solves for erfc itself
        UpperSplit = 1.5; // above it erfcinv uses its symmetry

    public static double Cdf(double x)
    {
        if (double.IsNaN(x))
        {
            return x;
        }

        if (Math.Abs(x) > NormalTail)
        {
            return x < 0 ? 0 : One;
        }

        var erfc = ErrorFunction.Erfc(Constants.InverseSqrtTwo * -x);
        return new Scaled(erfc.Value, erfc.Exponent - 1).ToDouble();
    }

    public static double InverseCdf(double p)
    {
        if (!(p >= 0 && p <= One))
        {
            return double.NaN;
        }

        if (p == 0 || p == One)
        {
            return p == 0 ? double.NegativeInfinity : double.PositiveInfinity;
        }

        // 2 p, 2 p - 1 and 2 - 2 p are exact in the ranges where each is used.
        var twice = 2 * p;
        if (twice < LowerSplit)
        {
            return (InverseErrorFunction.InverseErfc(twice) * -Constants.SqrtTwo).High;
        }

        if (twice > UpperSplit)
        {
            return (InverseErrorFunction.InverseErfc(Two - twice) * Constants.SqrtTwo).High;
        }

        return InverseErrorFunction.InverseErf(twice - One).Times(Constants.SqrtTwo).ToDouble();
    }

    public static double InverseErf(double x)
    {
        var magnitude = Math.Abs(x);
        if (!(magnitude <= One))
        {
            return double.NaN;
        }

        if (magnitude == One)
        {
            return Math.CopySign(double.PositiveInfinity, x);
        }

        // 1 - |x| is exact from 0.5 on.
        return magnitude < LowerSplit
            ? Math.CopySign(InverseErrorFunction.InverseErf(x).ToDouble(), x)
            : Math.CopySign(InverseErrorFunction.InverseErfc(One - magnitude).High, x);
    }

    public static double InverseErfc(double t)
    {
        if (!(t >= 0 && t <= Two))
        {
            return double.NaN;
        }

        if (t == 0 || t == Two)
        {
            return t == 0 ? double.PositiveInfinity : double.NegativeInfinity;
        }

        if (t < LowerSplit)
        {
            return InverseErrorFunction.InverseErfc(t).High;
        }

        // 2 - t and 1 - t are exact in the ranges where each is used.
        return t > UpperSplit
            ? -InverseErrorFunction.InverseErfc(Two - t).High
            : InverseErrorFunction.InverseErf(One - t).ToDouble();
    }

    public static double Erfcx(double x)
    {
        if (double.IsNaN(x))
        {
            return x;
        }

        if (double.IsPositiveInfinity(x))
        {
            return 0;
        }

        if (x >= 0)
        {
            return ErrorFunction.Erfcx(DoubleWord.Of(x)).ToDouble();
        }

        // erfcx(x) = 2 e^(x^2) - erfcx(-x); both halved, at the exponent of e^(x^2).
        if (double.IsNegativeInfinity(x))
        {
            return double.PositiveInfinity;
        }

        var exponential = Exponential.Exp(DoubleWord.Product(x, x));
        var mirrored = ErrorFunction.Erfcx(DoubleWord.Of(-x));
        var half = mirrored.Value.Times(Scaled.PowerOfTwo(mirrored.Exponent - exponential.Exponent - 1));
        return new Scaled(exponential.Value - half, exponential.Exponent + 1).ToDouble();
    }
}
