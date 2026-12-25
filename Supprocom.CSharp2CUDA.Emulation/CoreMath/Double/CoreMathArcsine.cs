/* Correctly-rounded binary64 arcsine function.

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
// Ported to C# from src/binary64/asin/asin.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

// What asin and acos share: the piecewise polynomial of the first phase and the angle left in the
// accurate phase after subtracting a tabulated multiple of pi/64.
internal static partial class CoreMathArcsine
{
    // UGG override: UGG7001
    // Why: this is the number of coefficients of an interval in CORE-MATH's asin and acos.
    private const int
        Terms = 8; // numbers in a row of Cc

    // The polynomial for interval j, without its constant term and the low part of it.
    internal static void Interval(long j, double t, out double high, out double low)
    {
        var c = Cc.Slice((int)j * Terms, Terms);
        var t2 = t * t;
        var d = t * ((c[2] + t * c[3]) + t2 * ((c[4] + t * c[5]) + t2 * (c[6] + t * c[7])));
        high = c[0];
        low = c[1] + d;
    }

    // The sine of what is left of the angle after subtracting jf*pi/64, as v + dv.
    internal static double Residual(double x, int jf, out double dv)
    {
        var s2 = x * x;
        var dx2 = Math.FusedMultiplyAdd(x, x, -s2);
        var c2h = DoubleDouble.FastTwoSum(1.0, -s2, out var c2l);
        c2l -= dx2;
        c2h = DoubleDouble.FastTwoSum(c2h, c2l, out c2l);
        var ch = Math.Sqrt(c2h);
        var cl = (c2l - Math.FusedMultiplyAdd(ch, ch, -c2h)) * (0.5 / ch);
        // Ch + Cl and Sh + Sl approximate the cosine and sine of jf*pi/64.
        var cosh = Sines[2 * (Sines.Length / 2 - 1 - jf) + 1];
        var cosl = Sines[2 * (Sines.Length / 2 - 1 - jf)];
        var sinh = Sines[2 * jf + 1];
        var sinl = Sines[2 * jf];
        var ax = Math.Abs(x);
        var dsh = ax - sinh;
        var dsl = -sinl;
        var dch = ch - cosh;
        var dcl = cl - cosl;
        var sc = Math.FusedMultiplyAdd(sinh, dch, 0.09375) - 0.09375;
        var dsc = Math.FusedMultiplyAdd(sinh, dch, -sc);
        var cs = Math.FusedMultiplyAdd(cosh, dsh, 0.09375) - 0.09375;
        var dcs = Math.FusedMultiplyAdd(cosh, dsh, -cs);
        var v = cs - sc;
        dv = (cosh * dsl + cosl * dsh) - (sinh * dcl + sinl * dch) - (dsc - dcs);
        return DoubleDouble.FastTwoSum(v, dv, out dv);
    }

    // asin(v + dv) for the residual, where v2 + dv2 is the square of v + dv before a change of sign.
    internal static double Series(double v, double dv, double v2, double dv2, out double low)
    {
        var fl = v2 * (Tail[0] + v2 * (Tail[1] + v2 * Tail[2]));
        var fh = DoubleDouble.PolynomialFast(v2, dv2, Head, ref fl);
        return DoubleDouble.Multiply(v, dv, fh, fl, out low);
    }
}
