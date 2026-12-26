/* Correctly rounded base-2 logarithm of binary64 values.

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
// ported to C# from src/binary64/log2/log2.c at commit 441f0ee.

using System.Numerics;
using static Supprocom.CSharp2CUDA.Functions.CoreMath.Double.CoreMathTableLog;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathLog2
{
    // UGG override: UGG7001
    // Why: this is the exponent field of CORE-MATH's log2 from which on an argument takes the special path; with another value, the result is wrong.
    private const int SpecialExponent = 0x7ff; // infinity, NaN and, with the sign bit, every negative number

    // UGG override: UGG7001
    // Why: these are the reduction constants and error bound of CORE-MATH's log2; with other values, the result is no longer correctly rounded.
    private const double
        InverseLn2High = 1.4426956176757812, // 1/ln 2, high bits
        InverseLn2Low = -3.9979799673326663e-07, // the rest of 1/ln 2
        LogError = 2.64e-22; // the error bound of the fast path

    /// <summary>The base 2 logarithm of x, correctly rounded.</summary>
    internal static double Log2(double x)
    {
        ulong u = B64.Bits(x);
        int ex = (int)(u >> 52), e = ex - 0x3ff;
        if (ex == 0)
        {
            if (u == 0)
                return double.NegativeInfinity;
            int k = BitOperations.LeadingZeroCount(u);
            e -= k - 12;
            u <<= k - 11;
        }
        if (ex >= SpecialExponent)
            return Special(x);
        u &= ~0UL >> 12;
        if (u == 0)
            return e; // a power of two
        double ed = e;
        Index(u, out int i1, out int i2);
        double mantissa = B64.Value(u | (0x3fful << 52));
        double r = Reciprocal1[i1] * Reciprocal2[i2];
        double o = r * mantissa, dxl = Math.FusedMultiplyAdd(r, mantissa, -o), dxh = o - InverseLn2High, dx = dxh + dxl, dx2 = dx * dx;
        double f = dx2 * ((FastCoefficients[0] + dx * FastCoefficients[1]) + dx2 * (FastCoefficients[2] + dx * FastCoefficients[3]));
        double lt = (Logarithm1[(2 * i1) + 1] + Logarithm2[(2 * i2) + 1]) + ed;
        double lh = lt + dxh, ll = (lt - lh) + dxh;
        ll += ((Logarithm1[2 * i1] + Logarithm2[2 * i2]) + dxl) + dxh * InverseLn2Low;
        ll += f;
        double lb = lh + (ll - LogError), ub = lh + (ll + LogError);
        return lb == ub ? lb : Refine(x, ub);
    }

    // -0, negative numbers, infinity and NaN
    private static double Special(double x)
    {
        if (x == 0)
            return double.NegativeInfinity;
        return x < 0 ? double.NaN : x + x;
    }

    private static double Refine(double x, double a)
    {
        ulong u = B64.Bits(x);
        int ex = (int)(u >> 52), e = ex - 0x3ff;
        if (ex == 0)
        {
            int k = BitOperations.LeadingZeroCount(u);
            e -= k - 12;
            u <<= k - 11;
        }
        double mantissa = B64.Value((u & (~0UL >> 12)) | (0x3fful << 52));
        double ed = e;
        Parts p = Split(RefineLogarithms, a, ed, mantissa);
        double l0 = p.L0 + ed;
        double xh = DoubleDouble.Add(p.Xh, p.Xl, p.Sh, p.Sl, out double xl);
        double sl = xh * (RefineTail[0] + xh * (RefineTail[1] + xh * RefineTail[2]));
        double sh = DoubleDouble.Polynomial(xh, xl, RefineCoefficients, ref sl);
        sh = DoubleDouble.MultiplyNormalized(xh, xl, sh, sl, out sl);
        sh = DoubleDouble.Add(sh, sl, p.L1, p.L2, out sl);
        double v0 = DoubleDouble.FastTwoSum(l0, sh, out double v2);
        double v1 = DoubleDouble.FastTwoSum(v2, sl, out v2);
        v1 = B64.NudgePowerOfTwo(v1, v2);
        return v1 + v0;
    }
}
