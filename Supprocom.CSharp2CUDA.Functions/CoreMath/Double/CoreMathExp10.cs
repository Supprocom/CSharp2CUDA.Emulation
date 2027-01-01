/* Correctly rounded 10^x exponential function for binary64 values.

Copyright (c) 2023-2026 Alexei Sibidanov <sibid@uvic.ca>.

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
// ported to C# from src/binary64/exp10/exp10.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

using static Supprocom.CSharp2CUDA.Functions.CoreMath.Double.CoreMathHyperbolic;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathExp10
{
    // UGG override: UGG7001
    // Why: these are the interval ends, case bounds and step counts of CORE-MATH's exp10; with other values, the result is no longer correctly rounded.
    private const ulong
        OverflowBits = 0x40734413509f79feul, // 308.25: above it 10^x is larger than the largest double
        UnderflowBits = 0x407439b746e36b52ul, // 323.61: below -323.61, 10^x rounds to 0
        LargestExactIntegerHigh = 0x4036, // the top 16 bits of 22: 10^22 is the last exact power of ten
        TinyInputBits = 0x3c7bcb7b1526e50eul, // 2.4e-17: up to it 10^x rounds to 1
        NormalResultBits = 0xc0733a7146f72a42ul; // -307.65: below it 10^x is subnormal

    // UGG override: UGG7001
    // Why: these are the interval ends, case bounds and step counts of CORE-MATH's exp10; with other values, the result is no longer correctly rounded.
    private const double
        InverseStep = 13606.617476658635, // 2^12*log2(10)
        StepHigh = 7.349365125719487e-05, // log10(2)/2^12, high bits
        StepLow = 2.795678930181113e-14, // the next bits of the step
        FastPathError = 2.17e-19; // the error bound of the fast path

    /// <summary>10 raised to x, correctly rounded.</summary>
    internal static double Exp10(double x)
    {
        B64 ix = new() { f = x };
        ulong aix = ix.u & (~(ulong)0 >> 1);
        // Above 308.25 (also NaN and infinity) or below -323.61 (also -infinity) the result needs no computation.
        if (aix > OverflowBits && ((ix.u >> 63) == 0 || aix > UnderflowBits))
            return B64.ExponentialOutOfRange(x);
        // check x integer to avoid a spurious inexact exception
        if ((ix.u << 16) == 0 && (aix >> 48) <= LargestExactIntegerHigh)
        {
            double kx = B64.RoundEven(x);
            if (kx == x && kx >= 0)
                return PowerOfTen((int)kx);
        }
        /* avoid spurious underflow: for |x| <= 2.4108186663832177e-17,
           exp10(x) rounds to 1 to nearest */
        if (aix <= TinyInputBits)
            return 1.0 + x; // |x| <= 2.4108186663832177e-17
        double t = B64.RoundEven(InverseStep * x);
        long jt = (long)t; int i1 = (int)(jt & 0x3f), i0 = (int)((jt >> 6) & 0x3f); long ie = jt >> 12;
        double t0h = T0[(2 * i0) + 1], t0l = T0[2 * i0];
        double t1h = T1[(2 * i1) + 1], t1l = T1[2 * i1];
        double tl, th = DoubleDouble.Multiply(t0h, t0l, t1h, t1l, out tl);
        const double l0 = StepHigh, l1 = StepLow;
        double dx = (x - l0 * t) - l1 * t, dx2 = dx * dx;

        double p = (FastCoefficients[0] + dx * FastCoefficients[1]) + dx2 * (FastCoefficients[2] + dx * FastCoefficients[3]);
        double fh = th, fx = th * dx, fl = tl + fx * p;
        const double eps = FastPathError;
        if (ix.u < NormalResultBits)
        {
            // x > -307.6526555685888
            double ub = fh + (fl + eps), lb = fh + (fl - eps);
            if (lb != ub) return Undecided(x);
            fh = B64.Ldexp(fh + fl, ie);
        }
        else
        { // x <= -307.6526555685888: exp10(x) < 2^-1022
            ix.u = (ulong)(1 - ie) << 52;
            fh = DoubleDouble.FastTwoSum(ix.f, fh, out tl);
            fl += tl;
            double lb = fh + (fl - eps), ub = fh + (fl + eps);
            if (lb != ub) return Undecided(x);
            fh = B64.ToDenormal(fh + fl);
        }
        return fh;
    }

    // 10^k for an integer k from 0 to 22, where every product is exact.
    private static double PowerOfTen(int k)
    {
        double r = 1.0;
        for (int i = 0; i < k; i++) r *= 10.0;
        return r;
    }

    private static double Undecided(double x) =>
        SecondPass.Decide(
            SecondPass.Exp(Dint64.Multiply(Dint64.FromDouble(x), SecondPass.Ln10)),
            Float128Transcendental.Exp10, x);
}
