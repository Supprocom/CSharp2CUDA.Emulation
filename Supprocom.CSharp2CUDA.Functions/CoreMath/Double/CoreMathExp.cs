/* Correctly rounded exponential function for binary64 values.

Copyright (c) 2022-2026 Alexei Sibidanov <sibid@uvic.ca>.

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
// ported to C# from src/binary64/exp/exp.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathExp
{
    // UGG override: UGG7001
    // Why: these are the interval ends and case bounds of CORE-MATH's exp; with other values, the result is no longer correctly rounded.
    private const ulong
        TinyInputBits = 0x3c90000000000000ul, // 2^-54: at or below it e^x rounds to 1
        OverflowBits = 0x40862e42fefa39f0ul, // 709.78: e^x is larger than the largest double
        UnderflowBits = 0x40874910d52d3052ul, // 745.13: below -745.13, e^x rounds to 0
        SubnormalResultBits = 0xc086232bdd7abcd2ul, // -708.40: below it e^x is subnormal
        AmbiguousTailUlps = 4; // a low part this close to a rounding boundary needs the table of exceptions

    // UGG override: UGG7001
    // Why: these are the interval ends and case bounds of CORE-MATH's exp; with other values, the result is no longer correctly rounded.
    private const double
        InverseStep = 5909.278887481194, // 2^12/ln 2
        Ln2High = 0.00016922538588914904, // ln 2/2^12, 29 high bits
        Ln2Low = 1.0256140314162804e-14, // the next bits of ln 2/2^12
        Ln2Lowest = 3.2042720746546034e-31, // the bits after those
        FastPathError = 2.498747194400186e-19; // 0x1.27p-62, the error bound of the fast path

    /// <summary>e raised to x, correctly rounded.</summary>
    internal static double Exp(double x)
    {
        B64 ix = new() { f = x };
        ulong aix = ix.u & (~(ulong)0 >> 1);
        // exp(x) rounds to 1 to nearest for |x| <= 5.551115123125783e-17
        if (aix <= TinyInputBits) // |x| <= 5.551115123125783e-17
            return 1.0 + x;
        // Above 709.78 (also NaN and infinity) or below -745.13 (also -infinity) the result needs no computation.
        if (aix >= OverflowBits && (ix.u >> 63 == 0 || aix >= UnderflowBits))
            return B64.ExponentialOutOfRange(x);
        double t = B64.RoundEven(x * InverseStep);
        long jt = (long)t, ie = jt >> 12;
        int i0 = (int)((jt >> 6) & 0x3f), i1 = (int)(jt & 0x3f);
        double t0h = T0[(2 * i0) + 1], t0l = T0[2 * i0];
        double t1h = T1[(2 * i1) + 1], t1l = T1[2 * i1];
        double tl, th = DoubleDouble.Multiply(t0h, t0l, t1h, t1l, out tl);
        /* Use Cody-Waite argument reduction: since |x| < 745, we have |t| < 2^23,
           thus since Ln2High is exactly representable on 29 bits, Ln2High*t is exact. */
        double dx = (x - Ln2High * t) + Ln2Low * t, dx2 = dx * dx;
        // |dx| < log(2)/2^13 (experimentally)
        /* 1 + x*(c0 + c1*x + ... + c3*x^3) is a degree-4 approximation of exp(x)
           on [-log(2)/2^13,log(2)/2^13] with absolute error bounded by 2^-76.173
           according to Sollya */

        double p = (FastCoefficients[0] + dx * FastCoefficients[1]) + dx2 * (FastCoefficients[2] + dx * FastCoefficients[3]);
        double fh = th, tx = th * dx, fl = tl + tx * p;
        if (ix.u > SubnormalResultBits)
        {
            // subnormal case: x < -708.3964185322641
            ix.u = (ulong)(1 - ie) << 52;
            double e;
            fh = DoubleDouble.FastTwoSum(ix.f, fh, out e);
            fl += e;
            double ub = fh + (fl + FastPathError), lb = fh + (fl - FastPathError);
            if (ub != lb) return ExpAccurate(x);
            fh = B64.ToDenormal(lb);
        }
        else
        {
            double ub = fh + (fl + FastPathError), lb = fh + (fl - FastPathError);
            if (ub != lb) return ExpAccurate(x);
            fh = B64.Ldexp(lb, ie);
        }
        return fh;
    }

    /* assume |x| > 2^-54 since the case |x| <= 5.551115123125783e-17 is treated directly
       at the beginning of cr_exp() */
    private static double ExpAccurate(double x)
    {
        // Q = AccurateCoefficients[0]*x + AccurateCoefficients[1]*x^2 + ... + AccurateCoefficients[7]*x^7 approximates exp(x)-1 for |x| < 2^-13.528
        B64 ix = new() { f = x };
        double t = B64.RoundEven(x * InverseStep);
        long jt = (long)t, ie = jt >> 12;
        int i0 = (int)((jt >> 6) & 0x3f), i1 = (int)(jt & 0x3f);
        double t0h = T0[(2 * i0) + 1], t0l = T0[2 * i0];
        double t1h = T1[(2 * i1) + 1], t1l = T1[2 * i1];
        double tl, th = DoubleDouble.Multiply(t0h, t0l, t1h, t1l, out tl);

        /* Use Cody-Waite argument reduction: since |x| < 745, we have |t| < 2^23,
           thus since Ln2High is exactly representable on 29 bits, Ln2High*t is exact. */
        double dx = x - Ln2High * t, dxl = Ln2Low * t, dxll = Ln2Lowest * t + Math.FusedMultiplyAdd(Ln2Low, t, -dxl);
        double dxh = DoubleDouble.FastTwoSum(dx, dxl, out dxl);
        dxl += dxll;
        double fl, fh = OPolydd(dxh, dxl, AccurateCoefficients, out fl);
        fh = DoubleDouble.Multiply(dxh, dxl, fh, fl, out fl);
        fh = DoubleDouble.Multiply(fh, fl, th, tl, out fl);
        fh = DoubleDouble.FastSum(th, tl, fh, fl, out fl);
        if (ix.u > SubnormalResultBits)
        {
            // x < -708.3964185322641
            ix.u = (ulong)(1 - ie) << 52; // ix=2^-1022-ie with -1075 <= ie <= -1022
            double e;
            fh = DoubleDouble.FastTwoSum(ix.f, fh, out e);
            fl += e;
            fh = B64.ToDenormal(fh + fl);
        }
        else
        {
            fh = DoubleDouble.FastTwoSum(fh, fl, out fl);
            ix.f = fl;
            ulong d = (ix.u + 4) & (~(ulong)0 >> 12); // d<=4 due to the single argument x=-0.25769183680034063
            if (d <= AmbiguousTailUlps) fh = ExpDatabase(x, fh);
            fh = B64.Ldexp(fh, ie);
        }
        return fh;
    }

    private static double ExpDatabase(double x, double f)
    {
        int a = 0, b = Exceptions.Length / 3;
        // binary search with invariant Exceptions[3 * a] <= x < Exceptions[3 * b]
        while (a + 1 < b)
        {
            int m = (a + b) / 2;
            if (x < Exceptions[3 * m])
                b = m;
            else
                a = m;
        }
        // we have a+1=b thus Exceptions[3 * a] <= x < Exceptions[3 * a+1]
        if (x == Exceptions[3 * a]) return Exceptions[(3 * a) + 1] + Exceptions[(3 * a) + 2];
        return f;
    }

    // Algorithm 4 of Jeannerod, Joldes, Louvet and Muller, "Extended-precision FMA under parameterized double-word overlap",
    // with the last two FMAs written as a product and a sum, as CORE-MATH has them.
    private static double FastFmaDw(double ah, double al, double bh, double bl, double ch, double cl, out double l)
    {
        double dh = Math.FusedMultiplyAdd(ah, bh, ch);
        double t = ch - dh;
        double e = Math.FusedMultiplyAdd(ah, bh, t);
        double f = e + cl;
        double g = ah * bl + f;
        l = al * bh + g;
        return dh;
    }

    // The polynomial with double-double coefficients c, pairs of high and low part, at xh+xl.
    private static double OPolydd(double xh, double xl, ReadOnlySpan<double> c, out double l)
    {
        int i = (c.Length / 2) - 1;
        double ch = c[2 * i], cl = c[(2 * i) + 1];
        while (--i >= 0)
            ch = FastFmaDw(xh, xl, ch, cl, c[2 * i], c[(2 * i) + 1], out cl);
        l = cl;
        return ch;
    }
}
