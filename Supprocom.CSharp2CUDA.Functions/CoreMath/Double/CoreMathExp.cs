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
// ported to C# from src/binary64/exp/exp.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathExp
{
    // UGG override: UGG7001
    // Why: these are the interval ends and case bounds of CORE-MATH's exp; with other values, the result is no longer correctly rounded.
    private const ulong
        TinyInputBits = 0x3c90000000000000ul, // 2^-54: at or below it e^x rounds to 1
        OverflowBits = 0x40862e42fefa39f0ul, // 709.78: e^x is larger than the largest double
        UnderflowBits = 0x40874910d52d3052ul, // 745.13: below -745.13, e^x rounds to 0
        SubnormalResultBits = 0xc086232bdd7abcd2ul; // -708.40: below it e^x is subnormal

    // UGG override: UGG7001
    // Why: these are the interval ends and case bounds of CORE-MATH's exp; with other values, the result is no longer correctly rounded.
    private const double
        InverseStep = 5909.278887481194, // 2^12/ln 2
        Ln2High = 0.00016922538588914904, // ln 2/2^12, 29 high bits
        Ln2Low = 1.0256140314162804e-14, // the next bits of ln 2/2^12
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
            if (ub != lb) return Undecided(x);
            fh = B64.ToDenormal(lb);
        }
        else
        {
            double ub = fh + (fl + FastPathError), lb = fh + (fl - FastPathError);
            if (ub != lb) return Undecided(x);
            fh = B64.Ldexp(lb, ie);
        }
        return fh;
    }

    private static double Undecided(double x) =>
        SecondPass.TryRound(SecondPass.Exp(Dint64.FromDouble(x)), out var result)
            ? result
            : ThirdPass.Of(Float128Transcendental.Exp, x);
}
