/* Correctly rounded hyperbolic sine for binary64 values.

Copyright (c) 2023-2026 Alexei Sibidanov and Paul Zimmermann.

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
// ported to C# from src/binary64/sinh/sinh.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// What CORE-MATH's sinh, cosh and tanh share: the tables of 2^(i/64) and 2^(i/4096), and for sinh and cosh the accurate exponential.
internal static partial class CoreMathHyperbolic
{
    // UGG override: UGG7001
    // Why: these are the reduction constants of CORE-MATH's sinh and cosh; with other values, the results are no longer correctly rounded.
    private const double
        Ln2High = 0.00016922538588914904, // ln 2/2^12, high bits
        Ln2Low = 1.0256140314162804e-14, // the next bits of ln 2/2^12
        Ln2Lowest = 3.2042720746546034e-31; // the bits after those

    // exp(x) / 2^ie as a double-double, from th+tl = 2^(i/4096) and t, the integer nearest to 4096 x / ln 2.
    internal static double ExpAccurate(double x, double t, double th, double tl, out double l)
    {
        double dx = x - Ln2High * t, dxl = Ln2Low * t, dxll = Ln2Lowest * t + Math.FusedMultiplyAdd(Ln2Low, t, -dxl);
        double dxh = dx + dxl;
        dxl = ((dx - dxh) + dxl) + dxll;
        double fl = dxh * (0.041666666666666664 + dxh * (0.008333333338507347 + dxh * 0.0013888888882434365));
        double fh = Polynomial(dxh, dxl, AccurateCoefficients, ref fl);
        fh = Multiply(dxh, dxl, fh, fl, out fl);
        fh = Multiply(th, tl, fh, fl, out fl);
        double zh = th + fh, zl = (th - zh) + fh;
        double uh = zh + tl, ul = ((zh - uh) + tl) + zl;
        double vh = uh + fl, vl = ((uh - vh) + fl) + ul;
        l = vl;
        return vh;
    }

    // The product of two double-doubles, with the terms in the order of CORE-MATH's sinh and cosh.
    internal static double Multiply(double xh, double xl, double ch, double cl, out double l)
    {
        double h = xh * ch;
        l = Math.FusedMultiplyAdd(xh, ch, -h) + xh * cl + xl * ch;
        return h;
    }

    // The polynomial with double-double coefficients c, pairs of high and low part, at xh+xl; l on entry is added to the highest one.
    internal static double Polynomial(double xh, double xl, ReadOnlySpan<double> c, ref double l)
    {
        int i = (c.Length / 2) - 1;
        double ch = DoubleDouble.FastTwoSum(c[2 * i], l, out double cl);
        cl += c[(2 * i) + 1];
        while (--i >= 0)
        {
            ch = Multiply(xh, xl, ch, cl, out cl);
            ch = DoubleDouble.FastTwoSum(c[2 * i], ch, out double e);
            cl = (cl + c[(2 * i) + 1]) + e;
        }
        l = cl;
        return ch;
    }
}
