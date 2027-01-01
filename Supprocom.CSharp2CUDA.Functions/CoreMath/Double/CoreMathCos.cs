/* Correctly-rounded cosine function for binary64 value.

Copyright (c) 2026 Paul Zimmermann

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
// ported to C# from src/binary64/cos/cos.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathCos
{
    // UGG override: UGG7001
    // Why: these are the range ends of CORE-MATH's cos; with other values, the result is no longer correctly rounded.
    private const int
        TinyExponent = 0x3ff - 27, // biased exponent of 2^-27
        HugeExponent = 0x3ff + 31, // biased exponent of 2^31
        SpecialExponent = 0x7ff; // biased exponent of infinity and NaN

    internal static double Cos(double x)
    {
        var z = Math.Abs(x);
        var e = (int)(BitConverter.DoubleToUInt64Bits(z) >> 52);
        if (e < TinyExponent)
        {
            return Math.FusedMultiplyAdd(x, -x, 1.0);
        }

        if (e < HugeExponent)
        {
            return Moderate(z);
        }

        return e == SpecialExponent ? double.NaN : Large(z);
    }

    private static double Moderate(double x)
    {
        var r = CoreMathTrig.ReduceModerate(x, out var j);
        var r2 = r * r;
        var sbit = (int)(j >> 14) & 1;
        var i1 = (int)(j >> 7) & 0x7f;
        var i2 = (int)j & 0x7f;
        var u1 = CoreMathTrig.U1Row(i1);
        var u2 = CoreMathTrig.U2Row(i2);
        var c1h = DoubleDouble.Multiply(u1[2], u1[3], u2[2], u2[3], out var c1l);
        var c2h = DoubleDouble.Multiply(u2[0], u2[1], u1[0], u1[1], out var c2l);
        var ch2 = DoubleDouble.FastSum(c1h, c1l, -c2h, -c2l, out var cl2);
        var sh1 = u1[0] * u2[2] + u1[2] * u2[0];
        var sh = r * (1.0 - 0.16666666659950335 * r2);
        var ch = r2 * (-0.5 + 0.041666666655141404 * r2);
        var fh = ch2;
        var fl = cl2 + ch2 * ch - sh1 * sh;
        var sign = sbit == 0 ? 1.0 : -1.0;
        fh = sign * fh;
        fl = sign * fl;
        // UGG override: UGG7001
        // Why: this is CORE-MATH's fast-path error bound for cos in the moderate range; with another value, the result is no longer correctly rounded.
        const double eps = 1.0122043719688889e-19;
        var lb = fh + (fl - eps);
        var ub = fh + (fl + eps);
        return ub == lb ? lb : Undecided(x);
    }

    private static double Large(double x)
    {
        var j = CoreMathTrig.ReduceLarge(out var r, x);
        var r2 = r * r;
        var sbit = (int)(j >> 14);
        var i1 = (int)(j >> 7) & 0x7f;
        var i2 = (int)j & 0x7f;
        var u1 = CoreMathTrig.U1Row(i1);
        var u2 = CoreMathTrig.U2Row(i2);
        var c1h = DoubleDouble.Multiply(u1[2], u1[3], u2[2], u2[3], out var c1l);
        var c2h = DoubleDouble.Multiply(u2[0], u2[1], u1[0], u1[1], out var c2l);
        var ch2 = DoubleDouble.FastSum(c1h, c1l, -c2h, -c2l, out var cl2);
        var sh1 = u1[0] * u2[2] + u1[2] * u2[0];
        var sh = r * (6.283185307179586 - 41.341700961418276 * r2);
        var ch = r2 * (-19.739208802178716 + 64.93938786554104 * r2);
        var fh = ch2;
        var fl = cl2 + ch2 * ch - sh1 * sh;
        var sign = sbit == 0 ? 1.0 : -1.0;
        fh = sign * fh;
        fl = sign * fl;
        // UGG override: UGG7001
        // Why: this is CORE-MATH's fast-path error bound for cos in the large range; with another value, the result is no longer correctly rounded.
        const double eps = 1.088437337221776e-19;
        var lb = fh + (fl - eps);
        var ub = fh + (fl + eps);
        return lb == ub ? lb : Undecided(x);
    }

    internal static double Undecided(double x) =>
        SecondPass.TryRound(SecondPass.SinCosOfRadians(x).Cosine, out var result)
            ? result
            : ThirdPass.Of(Float128Transcendental.Cos, x);
}
