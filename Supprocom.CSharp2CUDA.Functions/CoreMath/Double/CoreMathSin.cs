/* Correctly-rounded sine function for binary64 value.

Copyright (c) 2026 Paul Zimmermann and Alexei Sibidanov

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
// Ported to C# from src/binary64/sin/sin.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathSin
{
    // UGG override: UGG7001
    // Why: these are the range ends of CORE-MATH's sin; with other values, the result is no longer correctly rounded.
    private const int
        TinyExponent = 0x3ff - 26, // biased exponent of 2^-26
        HugeExponent = 0x3ff + 31, // biased exponent of 2^31
        SpecialExponent = 0x7ff; // biased exponent of infinity and NaN

    // UGG override: UGG7001
    // Why: below this bound, CORE-MATH's sin takes its accurate phase for small arguments.
    private const double
        SmallBound = 1.52587890625e-05; // 2^-16

    internal static double Sin(double x)
    {
        var t = BitConverter.DoubleToUInt64Bits(x);
        var e = CoreMathTrig.BiasedExponent(t);
        if (e < TinyExponent)
        {
            return t << 1 == 0 ? x : Math.FusedMultiplyAdd(x, -5.551115123125783e-17, x);
        }

        if (e < HugeExponent)
        {
            return Moderate(x, (int)(t >> 63));
        }

        return e == SpecialExponent ? double.NaN : Large(x);
    }

    private static ReadOnlySpan<double> SmallPoly =>
        [-0.16666666666666666, -9.251854266180608e-18, 0.00833333333327091];

    // For 2^-27 <= |x| < 2^-16, where the sine is close to x.
    internal static double SmallAccurate(double x)
    {
        // x + (c0 + c1)*x^3 + c2*x^5 approximates sin(x) on [0,2^-16] with relative error < 2^-112.
        var x2h = x * x;
        var x2l = Math.FusedMultiplyAdd(x, x, -x2h);
        var h = SmallPoly[2] * x2h;
        h += SmallPoly[1];
        h = DoubleDouble.FastTwoSum(SmallPoly[0], h, out var l);
        h = DoubleDouble.Multiply(h, l, x2h, x2l, out l);
        h = DoubleDouble.Multiply(h, l, x, 0, out l);
        h = DoubleDouble.FastTwoSum(x, h, out var t);
        l += t;
        return h + l;
    }

    private static double Moderate(double x, int sbit)
    {
        var r = CoreMathTrig.ReduceModerate(Math.Abs(x), out var j);
        var r2 = r * r;
        sbit ^= (int)(j >> 14) & 1;
        var i1 = (int)(j >> 7) & 0x7f;
        var i2 = (int)j & 0x7f;
        var u1 = CoreMathTrig.U1Row(i1);
        var u2 = CoreMathTrig.U2Row(i2);
        var s1h = DoubleDouble.Multiply(u1[0], u1[1], u2[2], u2[3], out var s1l);
        var s2h = DoubleDouble.Multiply(u2[0], u2[1], u1[2], u1[3], out var s2l);
        var sh2 = DoubleDouble.FastSum(s1h, s1l, s2h, s2l, out var sl2);
        var ch1 = u1[2] * u2[2] - u1[0] * u2[0];
        // Polynomials for sin(r) and cos(r)-1 on |r| <= 2^-13.339.
        var sh = r * (1.0 - 0.16666666659950335 * r2);
        var ch = r2 * (-0.5 + 0.041666666655141404 * r2);
        var fh = sh2;
        var fl = sl2 + sh2 * ch + ch1 * sh;
        var sign = sbit == 0 ? 1.0 : -1.0;
        fh = sign * fh;
        fl = sign * fl;
        // UGG override: UGG7001
        // Why: this is CORE-MATH's fast-path error bound for sin in the moderate range; with another value, the result is no longer correctly rounded.
        const double eps = 1.0122043719688889e-19;
        var lb = fh + (fl - eps);
        var ub = fh + (fl + eps);
        if (ub == lb)
        {
            return lb;
        }

        return Math.Abs(x) < SmallBound ? SmallAccurate(x) : CoreMathTrig.SinAccurate(x);
    }

    private static double Large(double x)
    {
        var j = CoreMathTrig.ReduceLarge(out var r, Math.Abs(x));
        var sbit = (x > 0) ? 0 : 1;
        var r2 = r * r;
        sbit ^= (int)(j >> 14);
        var i1 = (int)(j >> 7) & 0x7f;
        var i2 = (int)j & 0x7f;
        var u1 = CoreMathTrig.U1Row(i1);
        var u2 = CoreMathTrig.U2Row(i2);
        var s1h = DoubleDouble.Multiply(u1[0], u1[1], u2[2], u2[3], out var s1l);
        var s2h = DoubleDouble.Multiply(u2[0], u2[1], u1[2], u1[3], out var s2l);
        var sh2 = DoubleDouble.FastSum(s1h, s1l, s2h, s2l, out var sl2);
        var ch1 = u1[2] * u2[2] - u1[0] * u2[0];
        var sh = r * (6.283185307179586 - 41.341700961418276 * r2);
        var ch = r2 * (-19.739208802178716 + 64.93938786554104 * r2);
        var fh = sh2;
        var fl = sl2 + sh2 * ch + ch1 * sh;
        var sign = sbit == 0 ? 1.0 : -1.0;
        fh = sign * fh;
        fl = sign * fl;
        // UGG override: UGG7001
        // Why: this is CORE-MATH's fast-path error bound for sin in the large range; with another value, the result is no longer correctly rounded.
        const double eps = 1.088437337221776e-19;
        var lb = fh + (fl - eps);
        var ub = fh + (fl + eps);
        return lb == ub ? lb : CoreMathTrig.SinAccurate(x);
    }
}
