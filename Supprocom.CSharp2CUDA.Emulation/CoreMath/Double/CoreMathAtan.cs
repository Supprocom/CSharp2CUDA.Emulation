/* Correctly-rounded arctangent of binary64 value.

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
// Ported to C# from src/binary64/atan/atan.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

internal static partial class CoreMathAtan
{
    // UGG override: UGG7001
    // Why: these are the interval ends of CORE-MATH's atan, as bits of |x|.
    private const ulong
        PolynomialBits = 0x3f7b21c475e6362aUL, // 0x1.b21c475e6362ap-8
        LinearBits = 0x3e40000000000000UL, // 2^-27
        ReciprocalBits = 0x4062ded8e34a9035UL, // 0x1.2ded8e34a9035p+7
        HalfPiBits = 0x434d02967c31cdb5UL, // 0x1.d02967c31cdb5p+53
        InfinityBits = 0x7ffUL << 52, // infinity
        NearUlps = 2, // low bits this near to a boundary count as too close
        FarExponents = 103; // exponents between the parts beyond which the tail counts as too close

    // UGG override: UGG7001
    // Why: these are the table steps of CORE-MATH's atan.
    private const int
        ExponentMask = 0x7ff, // the 11 exponent bits
        HalfTurn = 128, // pi/2 in steps of pi/256
        Terms = 3, // numbers in a row of Intervals
        Row = 3; // argument, result, correction

    internal static double Atan(double x)
    {
        var bits = BitConverter.DoubleToUInt64Bits(x);
        var at = bits & (~0UL >> 1);
        if (at < PolynomialBits)
        {
            return Small(x, at);
        }

        double h, ah, al;
        if (at > ReciprocalBits)
        {
            // pi/2 - atan(1/x)
            ah = Math.CopySign(1.5707963267948966, x);
            al = Math.CopySign(6.123233995736766e-17, x);
            if (at >= HalfPiBits)
            {
                return at > InfinityBits ? x + x : ah + al;
            }

            h = -1.0 / x;
        }
        else
        {
            var interval = (int)((long)(at >> 51) - 2030);
            var ut = (bits & (~0UL >> 13)) >> (51 - 16);
            var ut2 = ut * ut >> 16;
            var c = Intervals.Slice(interval * Terms, Terms);
            var i = (long)((((ulong)c[0] << 16) + ut * c[1] - ut2 * c[2]) >> (16 + 9));
            var ta = Math.CopySign(1.0, x) * A[2 * (int)i];
            var id = Math.CopySign(1.0, x) * i;
            al = Math.CopySign(1.0, x) * A[2 * (int)i + 1] + 4.2111741079360304e-17 * id;
            h = (x - ta) / (1 + x * ta);
            ah = 0.012271846303085088 * id;
        }

        var h2 = h * h;
        var h4 = h2 * h2;
        var p = Head;
        var f = (p[0] + h2 * p[1]) + h4 * (p[2] + h2 * p[3]);
        al = Math.FusedMultiplyAdd(h, f, al);
        var e = h * 8.743006318923108e-16;
        var ub = (al + e) + ah;
        var lb = (al - e) + ah;
        return ub == lb ? ub : Refine(x, ub);
    }

    // |x| < 0x1.b21c475e6362ap-8
    private static double Small(double x, ulong at)
    {
        if (at == 0)
        {
            return x;
        }

        if (at < LinearBits)
        {
            return Math.FusedMultiplyAdd(-5.551115123125783e-17, x, x);
        }

        var x2 = x * x;
        var x3 = x * x2;
        var x4 = x2 * x2;
        var p = SmallPoly;
        var f = x3 * ((p[0] + x2 * p[1]) + x4 * (p[2] + x2 * p[3]));
        var epsPlus = f * 1.2212453270876722e-15;
        var epsMinus = f * 6.106226635438361e-16;
        var ub = (f + epsPlus) + x;
        var lb = (f - epsMinus) + x;
        return ub == lb ? ub : Refine(x, ub);
    }

    // The accurate phase, from the first phase's approximation a.
    private static double Refine(double x, double a)
    {
        var phi = BitConverter.DoubleToUInt64Bits(Math.Abs(a) * 81.48733086305042 + 256.5);
        var i = (long)((phi >> (52 - 8)) & 0xff);
        double h, hl;
        if (i == HalfTurn)
        {
            h = -1.0 / x;
            hl = Math.FusedMultiplyAdd(h, x, 1) * h;
        }
        else
        {
            var ta = Math.CopySign(A[2 * (int)i], x);
            var zta = x * ta;
            var ztal = Math.FusedMultiplyAdd(x, ta, -zta);
            var zmta = x - ta;
            var v = 1 + zta;
            var d = 1 - v;
            var ev = (d + zta) - ((d + v) - 1) + ztal;
            var r = 1.0 / v;
            var rl = (Math.FusedMultiplyAdd(r, -v, 1.0) - ev * r) * r;
            h = r * zmta;
            hl = Math.FusedMultiplyAdd(r, zmta, -h) + rl * zmta;
        }

        var h2 = DoubleDouble.MultiplyNormalized(h, hl, h, hl, out var h2l);
        var h4 = h2 * h2;
        var h3 = DoubleDouble.MultiplyNormalized(h, hl, h2, h2l, out var h3l);
        var c = AccurateTail;
        var fl = h2 * ((c[0] + h2 * c[1]) + h4 * (c[2] + h2 * c[3]));
        var f = DoubleDouble.Polynomial(h2, h2l, AccurateHead, ref fl);
        f = DoubleDouble.MultiplyNormalized(h3, h3l, f, fl, out fl);
        double ah, al, at;
        if (i == 0)
        {
            ah = h;
            al = f;
            at = fl;
        }
        else
        {
            double df = 0;
            if (i < HalfTurn)
            {
                df = Math.CopySign(1.0, x) * A[2 * (int)i + 1];
            }

            var id = Math.CopySign(i, x);
            // i*pi/256 in three parts
            ah = 0.012271846303085088 * id;
            al = 4.21117410793604e-17 * id;
            at = -9.794523599166037e-32 * id;
            al = DoubleDouble.Add(al, at, df, 0, out at);
            al = DoubleDouble.Add(al, at, h, hl, out at);
            al = DoubleDouble.Add(al, at, f, fl, out at);
        }

        return Round(x, ah, al, at);
    }

    // ah + al + at rounded once, with the list of arguments the accurate phase can't settle.
    private static double Round(double x, double ah, double al, double at)
    {
        var v0 = DoubleDouble.FastTwoSum(ah, al, out var v2);
        var v1 = DoubleDouble.FastTwoSum(v2, at, out v2);
        var ax = Math.Abs(x);
        var t0 = BitConverter.DoubleToUInt64Bits(v0);
        var t1 = BitConverter.DoubleToUInt64Bits(v1);
        if (((t1 + 1) & (~0UL >> 12)) <= NearUlps
            || unchecked(((t0 >> 52) & ExponentMask) - ((t1 >> 52) & ExponentMask)) > FarExponents)
        {
            for (var j = 0; j < Exceptions.Length; j += Row)
            {
                if (ax == Exceptions[j])
                {
                    return Math.CopySign(Exceptions[j + 1], x) + Math.CopySign(1.0, x) * Exceptions[j + 2];
                }
            }

            if ((t1 & (~0UL >> 12)) == 0)
            {
                var w = BitConverter.DoubleToUInt64Bits(v2);
                t1 = ((w ^ t1) >> 63) != 0 ? t1 - 1 : t1 + 1;
                v1 = BitConverter.UInt64BitsToDouble(t1);
            }
        }

        return v1 + v0;
    }
}
