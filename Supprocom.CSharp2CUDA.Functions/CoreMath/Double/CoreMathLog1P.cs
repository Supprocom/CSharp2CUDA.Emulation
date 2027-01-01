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
// ported to C# from src/binary64/log1p/log1p.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathLog1P
{
    // UGG override: UGG7001
    // Why: these are the case bounds of CORE-MATH's log1p; with other values, the result is no longer correctly rounded.
    private const ulong
        ReducedBits = 0x7f60000000000000ul, // 0.0625, without the sign bit and shifted left by one: from here the argument is reduced
        TinyBits = 0x7940000000000000ul, // 2^-53, shifted: below it log1p x rounds like x - |x| 2^-54
        CubicBits = 0x7e60000000000000ul, // 2^-12, shifted: from here the longest series is used
        SquareBits = 0x7d43360000000000ul, // about 2^-20, shifted: below it two terms are enough
        OneLostBits = 0x4690000000000000ul, // 2^106: from here 1 + x is x to the last bit that counts
        ExactSumBits = 0x4340000000000000ul, // 2^53: below it 1 + x is split into sum and error
        MinusOneBits = 0xbff0000000000000ul, // -1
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
        Ln2Low = -1.7239444525614835e-13; // the next bits of ln 2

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
        return lb == ub ? lb : Undecided(x);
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
        return lb == ub ? lb : Undecided(x);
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

    private static double Undecided(double x) =>
        SecondPass.TryRound(SecondPass.Log1P(Dint64.FromDouble(x)), out var result)
            ? result
            : ThirdPass.Of(Float128Transcendental.Log1p, x);
}
