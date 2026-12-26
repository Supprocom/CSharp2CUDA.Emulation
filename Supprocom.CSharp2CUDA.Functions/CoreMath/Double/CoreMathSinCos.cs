/* Correctly-rounded sincos for binary64 value.

Copyright (c) 2026 Alexei Sibidanov <sibid@uvic.ca> and Paul Zimmermann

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
// Ported to C# from src/binary64/sincos/sincos.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathSinCos
{
    // UGG override: UGG7001
    // Why: these are the range ends of CORE-MATH's sincos; with other values, the results are no longer correctly rounded.
    private const int
        TinyExponent = 0x3ff - 27, // biased exponent of 2^-27
        HugeExponent = 0x3ff + 31, // biased exponent of 2^31
        SpecialExponent = 0x7ff; // biased exponent of infinity and NaN

    // UGG override: UGG7001
    // Why: below this bound, CORE-MATH's sincos takes the sine's accurate phase for small arguments.
    private const double
        SmallBound = 1.52587890625e-05; // 2^-16

    internal static void SinCos(double x, out double sine, out double cosine)
    {
        var t = BitConverter.DoubleToUInt64Bits(x);
        var e = CoreMathTrig.BiasedExponent(t);
        if (e < TinyExponent)
        {
            cosine = Math.FusedMultiplyAdd(x, -x, 1.0);
            sine = t << 1 == 0 ? x : Math.FusedMultiplyAdd(x, -5.551115123125783e-17, x);
        }
        else if (e < HugeExponent)
        {
            Moderate(x, out sine, out cosine);
        }
        else if (e == SpecialExponent)
        {
            sine = double.NaN;
            cosine = double.NaN;
        }
        else
        {
            Large(x, out sine, out cosine);
        }
    }

    private static void Moderate(double x, out double sine, out double cosine)
    {
        var sbit = (int)(BitConverter.DoubleToUInt64Bits(x) >> 63);
        var ax = Math.Abs(x);
        var r = CoreMathTrig.ReduceModerate(ax, out var j);
        var r2 = r * r;
        var cbit = (int)(j >> 14) & 1;
        sbit ^= cbit;
        Combine((int)(j >> 7) & 0x7f, (int)j & 0x7f, out var sh, out var sl, out var ch, out var cl);
        var s = r * (1.0 - 0.16666666659950335 * r2);
        var c = r2 * (0.5 - 0.041666666655141404 * r2);
        sl -= sh * c - ch * s;
        cl -= ch * c + sh * s;
        var sineSign = sbit == 0 ? 1.0 : -1.0;
        var cosineSign = cbit == 0 ? 1.0 : -1.0;
        sh *= sineSign;
        sl *= sineSign;
        ch *= cosineSign;
        cl *= cosineSign;
        const double eps = 1.0122043719688889e-19;
        var lb = sh + (sl - eps);
        var ub = sh + (sl + eps);
        if (ub == lb)
        {
            sine = lb;
        }
        else
        {
            sine = ax < SmallBound ? CoreMathSin.SmallAccurate(x) : CoreMathTrig.SinAccurate(x);
        }

        lb = ch + (cl - eps);
        ub = ch + (cl + eps);
        cosine = ub == lb ? lb : CoreMathTrig.CosAccurate(x);
    }

    private static void Large(double x, out double sine, out double cosine)
    {
        var sbit = (int)(BitConverter.DoubleToUInt64Bits(x) >> 63);
        var j = CoreMathTrig.ReduceLarge(out var r, Math.Abs(x));
        var r2 = r * r;
        var cbit = (int)(j >> 14);
        sbit ^= cbit;
        Combine((int)(j >> 7) & 0x7f, (int)j & 0x7f, out var sh, out var sl, out var ch, out var cl);
        var s = r * (6.283185307179586 - 41.341700961418276 * r2);
        var c = r2 * (19.739208802178716 - 64.93938786554104 * r2);
        sl -= sh * c - ch * s;
        cl -= ch * c + sh * s;
        var sineSign = sbit == 0 ? 1.0 : -1.0;
        var cosineSign = cbit == 0 ? 1.0 : -1.0;
        sh *= sineSign;
        sl *= sineSign;
        ch *= cosineSign;
        cl *= cosineSign;
        const double eps = 1.088437337221776e-19;
        var lb = sh + (sl - eps);
        var ub = sh + (sl + eps);
        sine = ub == lb ? lb : CoreMathTrig.SinAccurate(x);
        lb = ch + (cl - eps);
        ub = ch + (cl + eps);
        cosine = ub == lb ? lb : CoreMathTrig.CosAccurate(x);
    }

    // Sine and cosine of pi*i1/2^7 + pi*i2/2^14, each as a high and a low part.
    private static void Combine(
        int i1, int i2, out double sineHigh, out double sineLow, out double cosineHigh, out double cosineLow)
    {
        var u1 = CoreMathTrig.U1Row(i1);
        var u2 = CoreMathTrig.U2Row(i2);
        sineHigh = DoubleDouble.Multiply(u1[0], u1[1], u2[2], u2[3], out sineLow);
        var th = DoubleDouble.Multiply(u1[2], u1[3], u2[0], u2[1], out var tl);
        sineHigh = DoubleDouble.FastSum(sineHigh, sineLow, th, tl, out sineLow);
        cosineHigh = DoubleDouble.Multiply(u1[2], u1[3], u2[2], u2[3], out cosineLow);
        th = DoubleDouble.Multiply(u1[0], u1[1], u2[0], u2[1], out tl);
        cosineHigh = DoubleDouble.FastSum(cosineHigh, cosineLow, -th, -tl, out cosineLow);
    }
}
