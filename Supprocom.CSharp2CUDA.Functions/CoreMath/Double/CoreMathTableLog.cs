/* Correctly-rounded inverse hyperbolic sine function for binary64.

Copyright (c) 2023-2025 Alexei Sibidanov <sibid@uvic.ca>.

Copyright (c) 2023 Alexei Sibidanov.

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
// ported to C# from src/binary64/asinh/asinh.c at commit 441f0ee.
// ported to C# from src/binary64/acosh/acosh.c at commit 441f0ee.

using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// The table-based logarithm that CORE-MATH's asinh, acosh, atanh and log2 share.
internal static partial class CoreMathTableLog
{
    // this is the offset of CORE-MATH's table index in its accurate logarithm; with another value, the results are no longer correctly rounded.
    private const double IndexOffset = 1.0000076293945312; // one plus half a table step

    // The accurate path's parts: logarithms from the table (L0 high, L1, L2) and the residual xh+xl of the table's reciprocals,
    // without the tail sh+sl of the reciprocal's low part.
    [StructLayout(LayoutKind.Auto)]
    internal readonly record struct Parts(double L0, double L1, double L2, double Th, double Sh, double Sl, double Xh, double Xl);

    // table: 4 rows of 17 triples. a is the fast path's logarithm, ed its exponent, mantissa in [1, 2).
    internal static Parts Split(ReadOnlySpan<double> table, double a, double ed, double mantissa)
    {
        double v = a - ed + IndexOffset;
        ulong i = (B64.Bits(v) - (0x3fful << 52)) >> (52 - 16);
        int i1 = (int)(i >> 12), i2 = (int)((i >> 8) & 0xf), i3 = (int)((i >> 4) & 0xf), i4 = (int)(i & 0xf);
        int k1 = 3 * i1, k2 = 3 * (17 + i2), k3 = 3 * (34 + i3), k4 = 3 * (51 + i4);
        double l0 = table[k1] + table[k2] + (table[k3] + table[k4]);
        double l1 = table[k1 + 1] + table[k2 + 1] + (table[k3 + 1] + table[k4 + 1]);
        double l2 = table[k1 + 2] + table[k2 + 2] + (table[k3 + 2] + table[k4 + 2]);
        double t12 = T1[i1] * T2[i2], t34 = T3[i3] * T4[i4];
        double th = t12 * t34, tl = Math.FusedMultiplyAdd(t12, t34, -th);
        double dh = th * mantissa, dl = Math.FusedMultiplyAdd(th, mantissa, -dh);
        double sh = tl * mantissa, sl = Math.FusedMultiplyAdd(tl, mantissa, -sh);
        double xh = DoubleDouble.FastTwoSum(dh - 1, dl, out double xl);
        return new Parts(l0, l1, l2, th, sh, sl, xh, xl);
    }

    // The index into the fast path's tables for the mantissa bits: high 5 bits i1, low 5 bits i2.
    internal static void Index(ulong fraction, out int i1, out int i2)
    {
        ulong i = fraction >> (52 - 5);
        long d = (long)(fraction & (~0UL >> 17));
        ulong j = (fraction + ((ulong)B[2 * (int)i] << 33) + (ulong)(B[(2 * (int)i) + 1] * (d >> 16))) >> (52 - 10);
        i1 = (int)(j >> 5);
        i2 = (int)(j & 0x1f);
    }

    // The same as CORE-MATH's acosh and atanh write it, with renormalizing sums.
    internal static double PolynomialBySums(double xh, double xl, ReadOnlySpan<double> c, ref double l)
    {
        int i = (c.Length / 2) - 1;
        double ch = DoubleDouble.FastTwoSum(c[2 * i], l, out double cl);
        cl += c[(2 * i) + 1];
        while (--i >= 0)
        {
            ch = DoubleDouble.MultiplyNormalized(xh, xl, ch, cl, out cl);
            double th = DoubleDouble.FastTwoSum(c[2 * i], ch, out double tl);
            ch = th;
            cl += tl + c[(2 * i) + 1];
        }
        l = cl;
        return ch;
    }
}
