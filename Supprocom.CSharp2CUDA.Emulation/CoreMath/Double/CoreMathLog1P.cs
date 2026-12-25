/* Correctly rounded log(1+x) for binary64 values.

Copyright (c) 2024-2026 Alexei Sibidanov <sibid@uvic.ca>.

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
// ported to C# from src/binary64/log1p/log1p.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

internal static partial class CoreMathLog1P
{
    // UGG override: UGG7001
    // Why: these are the case bounds of CORE-MATH's log1p; with other values, the result is no longer correctly rounded.
    private const ulong
        ReducedBits = 0x7f60000000000000ul, // 0.0625, without the sign bit and shifted left by one: from here the argument is reduced
        TinyBits = 0x7940000000000000ul, // 2^-53, shifted: below it log1p x rounds like x - |x| 2^-54
        CubicBits = 0x7e60000000000000ul, // 2^-12, shifted: from here the longest series is used
        SquareBits = 0x7d43360000000000ul, // about 2^-20, shifted: below it two terms are enough
        AccurateSeriesBits = 0x7ea0000000000000ul, // 2^-10, shifted: below it the accurate path uses a series
        OneLostBits = 0x4690000000000000ul, // 2^106: from here 1 + x is x to the last bit that counts
        ExactSumBits = 0x4340000000000000ul, // 2^53: below it 1 + x is split into sum and error
        MinusOneBits = 0xbff0000000000000ul, // -1
        MinusHalfBits = 0xbfe0000000000000ul, // -0.5
        NotFiniteBits = 0x7ff0000000000000ul, // +infinity
        NanAboveShifted = 0xffe0000000000000ul, // infinity shifted left by one: larger values are NaN
        LargeExponent = 1022; // from this exponent on, the reciprocal would be subnormal

    // UGG override: UGG7001
    // Why: these are the error bounds and constants of CORE-MATH's log1p; with other values, the result is no longer correctly rounded.
    private const double
        SquareError = 8.809142651444724e-20, // the error bound of the two shorter series, times x
        CubicError = 3.7990444123892075e-16, // the error bound of the longest series, times x^3
        ReducedError = 4.404571325722362e-20, // the error bound of the reduced path
        Ln2High = 0.6931471805601177, // ln 2, high bits
        Ln2Low = -1.7239444525614835e-13, // the next bits of ln 2
        AccurateLn2Low = -1.7239444525615996e-13, // the same for the accurate path
        AccurateLn2Lowest = 1.1612227229362532e-26, // the bits after those
        InverseStep = 94548.4621996991; // 2^16/ln 2

    /// <summary>The natural logarithm of 1 + x, correctly rounded.</summary>
    internal static double Log1P(double x)
    {
        ulong u = B64.Bits(x);
        ulong ax = u << 1;
        if (ax >= ReducedBits)
            return Reduced(x);
        if (ax < TinyBits)
            return ax == 0 ? x : Math.FusedMultiplyAdd(Math.Abs(x), -5.551115123125783e-17, x);
        double x2 = x * x;
        double ln1, ln0, eps;
        if (ax < CubicBits)
        {
            ln1 = x;
            eps = SquareError * x;
            if (ax < SquareBits)
                ln0 = x2 * (-0.5000000000000516 + x * 0.33333333333338494);
            else
                ln0 = x2 * ((-0.49999999999999983 + x * 0.3333333333333331) + x2 * (-0.2500000124176421 + x * 0.20000001241526807));
        }
        else
        {
            double x3 = x2 * x, x4 = x2 * x2, hx = -0.5 * x;
            ln1 = Math.FusedMultiplyAdd(hx, x, x);
            ln0 = Math.FusedMultiplyAdd(hx, x, x - ln1);
            double f = ((0.3333333333333333 + x * -0.25) + x2 * (0.20000000000001175 + x * -0.16666666666668725)) +
                x4 * (((0.14285714283910433 + x * -0.1249999999746985) + x2 * (0.11111112429520291 + x * -0.10000001594045592))
                    + x4 * ((0.09090414682710687 + x * -0.08332796485529335) + x2 * (0.07784130897129093 + x * -0.07234720451604476)));
            ln0 += x3 * f;
            eps = x3 * CubicError;
        }
        double lb = ln1 + (ln0 - eps), ub = ln1 + (ln0 + eps);
        return lb == ub ? lb : Refine(x, lb);
    }

    // |x| >= 0.0625: log of the double-double 1 + x, reduced by a table
    private static double Reduced(double x)
    {
        ulong u = B64.Bits(x);
        double t, dt;
        if ((long)u < (long)ExactSumBits && u < MinusOneBits)
        {
            t = DoubleDouble.FastTwoSum(1.0, x, out dt);
        }
        else if (u < OneLostBits)
        {
            t = x;
            dt = 1;
        }
        else if (u < NotFiniteBits)
        {
            t = x;
            dt = 0;
        }
        else
        {
            return Special(x);
        }
        long j = (long)B64.Bits(t) - 0x3fe6a00000000000L;
        int j1 = (int)((j >> (52 - 6)) & 0x3f);
        long je = j >> 52;
        ulong rs = B64.Bits(ReducedReciprocals[j1]);
        if (je < (long)LargeExponent)
        {
            rs -= (ulong)je << 52;
        }
        else
        {
            rs -= 1021UL << 52;
            double scale = B64.Value((ulong)(1023 - 1 - (je - 1022)) << 52); // 1/2, 1/4, 1/8
            t *= scale;
            dt *= scale;
        }
        double r = B64.Value(rs);
        double dh = r * t, dl = Math.FusedMultiplyAdd(r, t, -dh) + r * dt;
        double xh = DoubleDouble.FastTwoSum(dh - 1.0, dl, out double xl), x2 = xh * xh;
        xl += x2 * ((-0.5000000000000068 + xh * 0.3333333333332143)
            + x2 * ((-0.2499999994364062 + xh * 0.20000000456291744) + x2 * (-0.16668167978041729 + xh * 0.1428137457240121)));
        double high = Ln2High * je, low = Ln2Low * je;
        double ln1 = ReducedLogarithms[(2 * j1) + 1] + high;
        double ln0 = ReducedLogarithms[2 * j1] + low;
        ln1 = DoubleDouble.FastSum(ln1, ln0, xh, xl, out ln0);
        double lb = ln1 + (ln0 - ReducedError), ub = ln1 + (ln0 + ReducedError);
        return lb == ub ? lb : Refine(x, lb);
    }

    // NaN, infinity, -1 and below
    private static double Special(double x)
    {
        ulong u = B64.Bits(x);
        if (u << 1 > NanAboveShifted)
            return x + x; // nan
        if (u == NotFiniteBits)
            return x; // +inf
        return u == MinusOneBits ? double.NegativeInfinity : double.NaN;
    }

    private static double Refine(double x, double a)
    {
        ulong u = B64.Bits(x);
        ulong ax = u << 1;
        double ln22, ln21, ln20;
        if (ax < AccurateSeriesBits)
        {
            if (ax < TinyBits)
                return ax == 0 ? x : Math.FusedMultiplyAdd(Math.Abs(x), -5.551115123125783e-17, x);
            double x2h = x * x, x2l = Math.FusedMultiplyAdd(x, x, -x2h);
            double x3h = DoubleDouble.MultiplyByDouble(x2h, x2l, x, out double x3l);
            double sl = x * ((SeriesTail[0] + x * SeriesTail[1]) + x2h * (SeriesTail[2] + x * SeriesTail[3]));
            double sh = DoubleDouble.PolynomialByDouble(x, SeriesCoefficients, ref sl);
            sh = DoubleDouble.Multiply(sh, sl, x3h, x3l, out sl);
            x2h *= -0.5;
            x2l *= -0.5;
            ln22 = x;
            ln21 = DoubleDouble.FastSum(x2h, x2l, sh, sl, out ln20);
        }
        else
        {
            ln21 = Table(x, a, out ln22, out ln20);
        }
        ln22 = DoubleDouble.FastTwoSum(ln22, ln21, out ln21);
        ln21 = DoubleDouble.FastTwoSum(ln21, ln20, out ln20);
        ln21 = B64.NudgePowerOfTwo(ln21, ln20);
        return ln22 + ln21;
    }

    // The accurate logarithm by four tables: the sum ln22 + (result + ln20); a is the fast path's value.
    private static double Table(double x, double a, out double ln22, out double ln20)
    {
        ulong u = B64.Bits(x);
        long i = (long)B64.RoundEven(a * InverseStep) + 34952;
        int j1 = (int)(i >> 12) & 0xf, j2 = (int)(i >> 8) & 0xf, j3 = (int)(i >> 4) & 0xf, j4 = (int)i & 0xf;
        long je = i >> 16;
        int k1 = 3 * j1, k2 = 3 * (16 + j2), k3 = 3 * (32 + j3), k4 = 3 * (48 + j4);
        double l0 = (Logarithms[k1] + Logarithms[k2]) + (Logarithms[k3] + Logarithms[k4]);
        double l1 = (Logarithms[k1 + 1] + Logarithms[k2 + 1]) + (Logarithms[k3 + 1] + Logarithms[k4 + 1]);
        double l2 = (Logarithms[k1 + 2] + Logarithms[k2 + 2]) + (Logarithms[k3 + 2] + Logarithms[k4 + 2]);
        double t, dt = 0;
        if ((long)u < (long)OneLostBits && u < MinusHalfBits)
            t = DoubleDouble.Add(1.0, 0, x, 0, out dt);
        else
            t = (long)u >= (long)OneLostBits ? x : 1 + x;
        t = B64.Value(B64.Bits(t) - ((ulong)je << 52));
        double t12 = Reciprocals[j1] * Reciprocals[16 + j2], t34 = Reciprocals[32 + j3] * Reciprocals[48 + j4];
        double th = t12 * t34, tl = Math.FusedMultiplyAdd(t12, t34, -th);
        double dh = th * t, dl = Math.FusedMultiplyAdd(th, t, -dh);
        double sh = tl * t, sl = Math.FusedMultiplyAdd(tl, t, -sh);
        double xh = DoubleDouble.FastTwoSum(dh - 1, dl, out double xl);
        xh = DoubleDouble.FastSum(xh, xl, sh, sl, out xl);
        if (dt != 0.0)
        {
            dt = B64.Value(B64.Bits(dt) - ((ulong)je << 52));
            double ddh = th * dt, ddl = Math.FusedMultiplyAdd(th, dt, -ddh) + tl * dt;
            xh = DoubleDouble.FastSum(xh, xl, ddh, ddl, out xl);
        }
        sl = xh * ((RefineTail[0] + xh * RefineTail[1]) + (xh * xh) * (RefineTail[2] + xh * RefineTail[3]));
        sh = DoubleDouble.PolynomialFast(xh, xl, RefineCoefficients, ref sl);
        sh = DoubleDouble.Multiply(xh, xl, sh, sl, out sl);
        double ln21;
        if (je != 0)
        {
            ln22 = Ln2High * je;
            ln21 = AccurateLn2Low * je;
            ln20 = AccurateLn2Lowest * je;
            ln22 += l2;
            ln21 = DoubleDouble.FastSum(ln21, ln20, l1, l0, out ln20);
        }
        else
        {
            ln22 = l2;
            ln21 = l1;
            ln20 = l0;
        }
        return DoubleDouble.Add(ln21, ln20, sh, sl, out ln20);
    }
}
