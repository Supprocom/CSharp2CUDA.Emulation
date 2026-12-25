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
// ported to C# from src/binary64/exp10/exp10.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

internal static partial class CoreMathExp10
{
    // UGG override: UGG7001
    // Why: these are the interval ends, case bounds and step counts of CORE-MATH's exp10; with other values, the result is no longer correctly rounded.
    private const ulong
        OverflowBits = 0x40734413509f79feul, // 308.25: above it 10^x is larger than the largest double
        UnderflowBits = 0x407439b746e36b52ul, // 323.61: below -323.61, 10^x rounds to 0
        LargestExactIntegerHigh = 0x4036, // the top 16 bits of 22: 10^22 is the last exact power of ten
        TinyInputBits = 0x3c7bcb7b1526e50eul, // 2.4e-17: up to it 10^x rounds to 1
        NormalResultBits = 0xc0733a7146f72a42ul, // -307.65: below it 10^x is subnormal
        AmbiguousTailUlps = 4, // a low part this close to a rounding boundary needs the table of exceptions
        ExponentFieldMask = 0x7ff, // the eleven exponent bits
        SmallTailExponent = 918; // a low part below 2^-105 in size also needs the table

    // UGG override: UGG7001
    // Why: these are the interval ends, case bounds and step counts of CORE-MATH's exp10; with other values, the result is no longer correctly rounded.
    private const int
        LastNeighbour = 1; // the table result is one ulp below, at, or one above the computed one

    // UGG override: UGG7001
    // Why: these are the interval ends, case bounds and step counts of CORE-MATH's exp10; with other values, the result is no longer correctly rounded.
    private const double
        InverseStep = 13606.617476658635, // 2^12*log2(10)
        StepHigh = 7.349365125719487e-05, // log10(2)/2^12, high bits
        StepLow = 2.795678930181113e-14, // the next bits of the step, for the fast path
        StepMiddle = -2.795678930181113e-14, // the same bits with their sign, for the accurate path
        StepLowest = -6.5950754538526695e-31, // the bits after those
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
            if (lb != ub) return Exp10Accurate(x);
            fh = B64.Ldexp(fh + fl, ie);
        }
        else
        { // x <= -307.6526555685888: exp10(x) < 2^-1022
            ix.u = (ulong)(1 - ie) << 52;
            fh = DoubleDouble.FastTwoSum(ix.f, fh, out tl);
            fl += tl;
            double lb = fh + (fl - eps), ub = fh + (fl + eps);
            if (lb != ub) return Exp10Accurate(x);
            fh = B64.ToDenormal(fh + fl);
        }
        return fh;
    }

    private static double Exp10Accurate(double x)
    {

        B64 ix = new() { f = x };
        double t = B64.RoundEven(InverseStep * x);
        long jt = (long)t; int i1 = (int)(jt & 0x3f), i0 = (int)((jt >> 6) & 0x3f); long ie = jt >> 12;
        double t0h = T0[(2 * i0) + 1], t0l = T0[2 * i0];
        double t1h = T1[(2 * i1) + 1], t1l = T1[2 * i1];
        double tl, th = DoubleDouble.Multiply(t0h, t0l, t1h, t1l, out tl);
        const double l0 = StepHigh, l1 = StepMiddle, l2 = StepLowest;
        double dx = x - l0 * t, dxl = l1 * t, dxll = l2 * t + Math.FusedMultiplyAdd(l1, t, -dxl);
        double dxh = dx + dxl; dxl = ((dx - dxh) + dxl) + dxll;
        double fl, fh = Opolydd(dxh, dxl, AccurateCoefficients, out fl);
        fh = DoubleDouble.Multiply(dxh, dxl, fh, fl, out fl);
        if (ix.u < NormalResultBits)
        {
            if ((jt & 0xfff) == 0)
            {
                fh = DoubleDouble.FastTwoSum(fh, fl, out fl);
                th = DoubleDouble.FastTwoSum(th, fh, out fh);
                fh = DoubleDouble.FastTwoSum(fh, fl, out fl);
                ix.f = fh;
                if ((ix.u << 12) == 0)
                {
                    B64 l = new() { f = fl };
                    long sfh = ((long)ix.u >> 63) ^ ((long)l.u >> 63);
                    ix.u += (ulong)(((long)1 << 51) ^ sfh);
                }
                fh = th + ix.f;
            }
            else
            {
                fh = DoubleDouble.Multiply(fh, fl, th, tl, out fl);
                fh = DoubleDouble.FastSum(th, tl, fh, fl, out fl);
                fh = DoubleDouble.FastTwoSum(fh, fl, out double low);
                ix.f = low;
                // check that ix is near to 0, 1/2 or 1 ulp
                if (((ix.u + 4) & (~(ulong)0 >> 12)) <= AmbiguousTailUlps || ((ix.u >> 52) & ExponentFieldMask) < SmallTailExponent)
                    fh = Exp10Database(x, fh);
            }
            fh = B64.Ldexp(fh, ie);
        }
        else
        {
            ix.u = (ulong)(1 - ie) << 52;
            fh = DoubleDouble.Multiply(fh, fl, th, tl, out fl);
            fh = DoubleDouble.FastSum(th, tl, fh, fl, out fl);
            fh = DoubleDouble.FastTwoSum(ix.f, fh, out tl);
            fl += tl;
            fh = B64.ToDenormal(fh + fl);
        }
        return fh;
    }

    private static double Exp10Database(double x, double f)
    {

        B64 ix = new() { f = x };
        int a = 0, b = Exceptions.Length - 1, m = (a + b) / 2;
        while (a <= b)
        {
            ulong t = BitConverter.DoubleToUInt64Bits(Exceptions[m]);
            if (t < ix.u)
                a = m + 1;
            else if (t == ix.u)
            {

                const ulong s = 371470981966157ul;
                B64 d = new() { u = ((s >> m) & 1) << 63 | 0x3c90000000000000ul }, jf = new() { f = f };
                ulong p = (ExceptionBits[m >> 5] >> (2 * (m & 31))) & 3;
                for (int k = -1; k <= LastNeighbour; k++)
                {
                    B64 r = new() { u = jf.u + (ulong)k };
                    if ((r.u & 3) == p) return r.f + d.f;
                }
            }
            else
            {
                b = m - 1;
            }
            m = (a + b) / 2;
        }
        return f;
    }

    // 10^k for an integer k from 0 to 22, where every product is exact.
    private static double PowerOfTen(int k)
    {
        double r = 1.0;
        for (int i = 0; i < k; i++) r *= 10.0;
        return r;
    }

    // The polynomial with double-double coefficients c, pairs of high and low part, at xh+xl.
    private static double Opolydd(double xh, double xl, ReadOnlySpan<double> c, out double l)
    {
        int i = (c.Length / 2) - 1;
        double ch = c[2 * i], cl = c[(2 * i) + 1];
        while (--i >= 0)
        {
            ch = DoubleDouble.Multiply(xh, xl, ch, cl, out cl);
            double th = ch + c[2 * i], tl = (c[2 * i] - th) + ch;
            ch = th;
            cl += tl + c[(2 * i) + 1];
        }
        l = cl;
        return ch;
    }
}
