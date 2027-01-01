/* Correctly-rounded inverse hyperbolic sine function for binary64.

Copyright (c) 2023-2025 Alexei Sibidanov <sibid@uvic.ca>.

This file is part of the CORE-MATH project
(https://core-math.gitlabpages.inria.fr/).

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// ported to C# from src/binary64/asinh/asinh.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

using static Supprocom.CSharp2CUDA.Functions.CoreMath.Double.CoreMathTableLog;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathAsinh
{
    // UGG override: UGG7001
    // Why: these are the interval ends and case bounds of CORE-MATH's asinh; with other values, the result is no longer correctly rounded.
    private const ulong
        SmallBits = 0x3fbb000000000000ul, // 0.105: below it a series is used
        TinyBits = 0x3e57137449123ef7ul, // 2.15e-8: below it asinh x rounds like x (1 - 2^-60)
        SeriesSevenBits = 0x3f93000000000000ul, // 0.0186: from here the series has seven terms
        SeriesFourBits = 0x3f30000000000000ul, // 2.4e-4: from here the series has four terms
        SeriesTwoBits = 0x3e5a000000000000ul, // 2.4e-8: from here the series has two terms
        LargeBits = 0x4190000000000000ul, // 2^26: below it sqrt(x^2 + 1) is computed
        HugeBits = 0x4330000000000000ul, // 2^52: from here x + sqrt(x^2 + 1) is 2x
        NotFiniteBits = 0x7ff0000000000000ul, // infinity: it and every NaN is at or above it
        OneBits = 0x3ff0000000000000ul; // 1: it decides which term of x^2 + 1 is the larger

    // UGG override: UGG7001
    // Why: these are the reduction constants and error bounds of CORE-MATH's asinh; with other values, the result is no longer correctly rounded.
    private const double
        SeriesError = 1.6349768761081407e-16, // the error bound of the series, times x^3
        LogError = 1.63e-19, // the error bound of the fast logarithm
        Ln2High = 0.6931471805598903, // ln 2, high bits
        Ln2Low = 5.497923018708371e-14; // the next bits of ln 2

    /// <summary>The inverse hyperbolic sine of x, correctly rounded.</summary>
    internal static double Asinh(double x)
    {
        double ax = Math.Abs(x);
        ulong u = B64.Bits(ax);
        if (u < SmallBits)
            return Small(x, u);
        double ah, al;
        int off = 0x3ff;
        if (u < LargeBits)
        {
            double th, tl;
            double x2h = x * x, x2l = Math.FusedMultiplyAdd(x, x, -x2h);
            if (u < OneBits)
                th = DoubleDouble.FastTwoSum(1, x2h, out tl);
            else
                th = DoubleDouble.FastTwoSum(x2h, 1, out tl);
            tl += x2l;
            ah = Math.Sqrt(th);
            double rs = 0.5 / th;
            al = (tl - Math.FusedMultiplyAdd(ah, ah, -th)) * (rs * ah);
            ah = DoubleDouble.FastTwoSum(ah, ax, out tl);
            al += tl;
        }
        else if (u < HugeBits)
        {
            ah = 2 * ax;
            al = 0.5 / ax;
        }
        else
        {
            if (u >= NotFiniteBits)
                return x + x; // +-inf or nan
            off = 0x3fe;
            ah = ax;
            al = 0;
        }
        double lb = Fast(x, ah, al, off, out bool exact);
        return exact ? lb : Undecided(x);
    }

    // |x| < 0.105
    private static double Small(double x, ulong u)
    {
        if (u < TinyBits)
            return u == 0 ? x : Math.FusedMultiplyAdd(-8.673617379884035e-19, x, x);
        double x2h = x * x, x3h = x2h * x;
        double sl = Series(u, x2h, x3h);
        double eps = SeriesError * x3h;
        double lb = x + (sl - eps), ub = x + (sl + eps);
        return lb == ub ? lb : Undecided(x);
    }

    // asinh x - x by the Taylor series, with as many terms as |x| needs
    private static double Series(ulong u, double x2h, double x3h)
    {
        if (u >= SeriesSevenBits)
        {
            double c1 = 0.07499999999999951 + x2h * -0.0446428571423326;
            double c3 = 0.0303819442002541 + x2h * -0.02237210153194042;
            double c5 = 0.017345577248855333 + x2h * -0.013510645942218957;
            double x4 = x2h * x2h;
            return x3h * (-0.16666666666666666 + x2h * (c1 + x4 * (c3 + x4 * c5)));
        }
        if (u >= SeriesFourBits)
            return x3h * (-0.16666666666666666 + x2h * (0.0749999999997719 + x2h * (-0.0446428538299723 + x2h * 0.030366545941310663)));
        if (u >= SeriesTwoBits)
            return x3h * (-0.16666666666666666 + x2h * 0.07499999733907847);
        return x3h * -0.16666666666666666;
    }

    // The logarithm of ah+al from the small tables; exact says that its error bound doesn't cross a rounding boundary.
    private static double Fast(double x, double ah, double al, int off, out bool exact)
    {
        ulong bits = B64.Bits(ah);
        int e = (int)(bits >> 52) - off;
        ulong fraction = bits & (~0UL >> 12);
        double ed = e;
        Index(fraction, out int i1, out int i2);
        double mantissa = B64.Value(fraction | (0x3fful << 52));
        double r = R1[i1] * R2[i2], dx = Math.FusedMultiplyAdd(r, mantissa, -1), dx2 = dx * dx;
        double f = dx2 * ((FastCoefficients[0] + dx * FastCoefficients[1]) + dx2 * ((FastCoefficients[2] + dx * FastCoefficients[3]) + dx2 * FastCoefficients[4]));
        double lh = Ln2High * ed + (L1[(2 * i1) + 1] + L2[(2 * i2) + 1]);
        double ll = Ln2Low * ed + L1[2 * i1] + L2[2 * i2] + al / ah + f;
        ll += dx;
        lh *= Math.CopySign(1, x);
        ll *= Math.CopySign(1, x);
        double lb = lh + (ll - LogError), ub = lh + (ll + LogError);
        exact = lb == ub;
        return lb;
    }

    private static double Undecided(double x) =>
        SecondPass.TryRound(SecondPass.Asinh(Dint64.FromDouble(Math.Abs(x))), out var result)
            ? Math.CopySign(result, x)
            : ThirdPass.Of(Float128Transcendental.Asinh, x);
}
