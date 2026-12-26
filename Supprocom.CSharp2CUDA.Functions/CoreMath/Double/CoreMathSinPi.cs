/* Correctly-rounded sine of binary64 value for angles in half-revolutions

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
// Ported to C# from src/binary64/sinpi/sinpi.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathSinPi
{
    // UGG override: UGG7001
    // Why: these are the range ends and table steps of CORE-MATH's sinpi.
    private const int
        SpecialExponent = 0x7ff, // biased exponent of infinity and NaN
        TurnMask = 8191, // two turns in steps of pi/2^12
        WholeShift = 10; // above this shift, the argument is a whole number of half turns

    // UGG override: UGG7001
    // Why: below this magnitude, CORE-MATH's sinpi takes its polynomial near zero.
    private const ulong
        SmallBits = 0x3fa2000000000000UL; // bits of 2^-5 * 1.125

    // UGG override: UGG7001
    // Why: these are the bounds and the parts of pi of CORE-MATH's sinpi near zero, where the result is pi*x.
    private const double
        LinearBound = 5.551115123125783e-17, // 2^-54
        ScaledBound = 1.0261342003245941e-289, // 2^-960
        PiHead = 3.140625, // the first bits of pi
        PiMiddle = 0.0009676535897932385, // the next part of pi
        PiTail = -5.016557612668332e-20; // the rest of pi

    internal static double SinPi(double x)
    {
        var ix = BitConverter.DoubleToUInt64Bits(x);
        var ax = ix & (~0UL >> 1);
        if (ax == 0)
        {
            return x;
        }

        var e = (int)(ax >> 52);
        var m0 = (ix & (~0UL >> 12)) | (1UL << 52);
        var sgn = (long)ix >> 63;
        var m = ((long)m0 ^ sgn) - sgn;
        var s = 1063 - e;
        if (s < 0)
        {
            if (e == SpecialExponent)
            {
                return double.NaN;
            }

            return Large(x, (ulong)m, -s - 1);
        }

        if (ax <= SmallBits)
        {
            return Small(x);
        }

        var si = e - 1011;
        if (m0 << (si + 1) == 0)
        {
            // x is a multiple of 1/2
            if ((m0 << si) == 0)
            {
                return Math.CopySign(0.0, x);
            }

            return (int)((m0 << (si - 1)) >> 63) == 0 ? Math.CopySign(1.0, x) : -Math.CopySign(1.0, x);
        }

        var iq = (int)((((ulong)(m >> s) & TurnMask) + 1) >> 1);
        var k = (long)((ulong)m << (e - 1000));
        double z = k;
        return CoreMathSinCosPi.TryFast(iq, z, out var result)
            ? result
            : CoreMathSinCosPi.Refine(iq, z, Exceptions);
    }

    // |x| >= 2^41, or nearly: x is a multiple of 2^-11 of a half turn.
    private static double Large(double x, ulong m, int s)
    {
        if (s > WholeShift)
        {
            return Math.CopySign(0.0, x);
        }

        var iq = m << s;
        if ((iq & 2047) == 0)
        {
            return Math.CopySign(0.0, x);
        }

        CoreMathSinCosPi.Table(unchecked((int)iq), out var sh, out var sl, out _, out _);
        return sh + sl;
    }

    // |x| <= 0.035
    private static double Small(double x)
    {
        const double ph = 3.141592653589793;
        const double pl = 1.2246467991473532e-16;
        double zh, zl;
        if (Math.Abs(x) < LinearBound)
        {
            if (Math.Abs(x) < ScaledBound)
            {
                var t = x * 8.112963841460668e+31;
                zh = ph * t;
                zl = Math.FusedMultiplyAdd(ph, t, -zh) + pl * t;
                var r = zh + zl;
                var rs = r * 1.232595164407831e-32;
                var rt = rs * 8.112963841460668e+31;
                return Math.FusedMultiplyAdd((zh - rt) + zl, 1.232595164407831e-32, rs);
            }

            zh = ph * x;
            zl = Math.FusedMultiplyAdd(ph, x, -zh) + pl * x;
            return zh + zl;
        }

        zh = ph * x;
        zl = Math.FusedMultiplyAdd(ph, x, -zh) + pl * x;
        var x2 = x * x;
        var x3 = x2 * x;
        var x4 = x2 * x2;
        var eps = x * (x2 * 7.105427357601002e-15 + 1.9721522630525295e-31);
        var c = SmallPoly;
        zl += x3 * ((c[0] + x2 * c[1]) + x4 * (c[2] + x2 * c[3]));
        var lb = (zl - eps) + zh;
        var ub = (zl + eps) + zh;
        return lb == ub ? lb : NearZero(x);
    }

    // The accurate phase near zero.
    private static double NearZero(double x)
    {
        var x2 = x * x;
        var dx2 = Math.FusedMultiplyAdd(x, x, -x2);
        var x3 = x2 * x;
        var dx3 = Math.FusedMultiplyAdd(x2, x, -x3) + dx2 * x;
        var cl = TailPoly;
        var fl = x2 * (cl[0] + x2 * (cl[1] + x2 * cl[2]));
        var fh = DoubleDouble.Polynomial(x2, dx2, HeadPoly, ref fl);
        fh = DoubleDouble.MultiplyNormalized(fh, fl, x3, dx3, out fl);
        var y0 = PiHead * x;
        var b = BitConverter.UInt64BitsToDouble(
            (BitConverter.DoubleToUInt64Bits(y0) & (~0UL >> 12)) + (85UL << 51));
        y0 = (y0 + b) - b;
        var y0l = Math.FusedMultiplyAdd(PiHead, x, -y0);
        var y1 = PiMiddle * x;
        var y2 = Math.FusedMultiplyAdd(PiMiddle, x, -y1) + PiTail * x;
        y1 = DoubleDouble.Add(y1, y2, y0l, 0, out y2);
        y1 = DoubleDouble.Add(y1, y2, fh, fl, out y2);
        y0 = DoubleDouble.FastTwoSum(y0, y1, out y1);
        y1 = DoubleDouble.FastTwoSum(y1, y2, out y2);
        var t = BitConverter.DoubleToUInt64Bits(y1);
        if ((t & (~0UL >> 12)) == 0)
        {
            var w = BitConverter.DoubleToUInt64Bits(y2);
            t = ((w ^ t) >> 63) != 0 ? t - 1 : t + 1;
            y1 = BitConverter.UInt64BitsToDouble(t);
        }

        return y0 + y1;
    }
}
