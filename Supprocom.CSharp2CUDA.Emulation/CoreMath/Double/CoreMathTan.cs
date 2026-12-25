/* Correctly-rounded tangent function for binary64 value.

Copyright (c) 2022-2025 Paul Zimmermann and Tom Hubrecht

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
// Ported to C# from src/binary64/tan/tan.c at commit 441f0ee.

using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

internal static partial class CoreMathTan
{
    // UGG override: UGG7001
    // Why: these are the range ends and widths of CORE-MATH's tan.
    private const int
        ExponentMask = 0x7ff, // biased exponent of infinity and NaN
        ShortExponent = 1074, // up to this biased exponent, the first words of 1/(2 pi) suffice
        SmallExponent = 1, // up to this exponent, the reduction needs two words
        ShortLimit = 127, // below this exponent, the reduction starts at the first word
        Word = 64, // bits of a word
        Words = 5, // words of the wide product
        Products = 3, // partial products that follow the first
        SplitExponent = -11, // below this exponent, nothing is left to split off
        Triple = 3, // numbers in a row of Angles and Exceptions
        Quad = 4; // words of a table entry

    // UGG override: UGG7001
    // Why: these are the bit patterns CORE-MATH's tan compares with, and its error bound in the accurate phase.
    private const ulong
        MagnitudeMask = 0x7fffffffffffffffUL, // all bits but the sign
        MantissaMask = 0xfffffffffffffUL, // the 52 stored mantissa bits
        InfinityShifted = 0x7ffUL << 53, // infinity without its sign
        LinearBits = 0x3e4d12ed0af1a27eUL, // up to it, tan(x) rounds like x
        AccurateError = 86; // error of the accurate phase in units of the low word

    // UGG override: UGG7001
    // Why: these are the bounds of CORE-MATH's tan in its first phase.
    private const double
        QuarterGuard = 7.275957614183426e-12, // 2^-37
        FullTurn = 6.283185307179585; // 2 pi rounded down

    internal static double Tan(double x)
    {
        var t = BitConverter.DoubleToUInt64Bits(x);
        var e = (int)(t >> 52) & ExponentMask;
        if (e == ExponentMask)
        {
            // infinity or NaN
            return (t << 1) == InfinityShifted ? x - x : x + x;
        }

        var ux = t & MagnitudeMask;
        if (ux <= LinearBits)
        {
            return x == 0 ? x : Math.FusedMultiplyAdd(x, 5.551115123125783e-17, x);
        }

        var error = Fast(out var h, out var l, x);
        var left = h + (l - error);
        var right = h + (l + error);
        return left == right ? left : Accurate(x);
    }

    // tan(x) as h + l, and the bound of its error.
    private static double Fast(out double h, out double l, double x)
    {
        var neg = x < 0 ? 1 : 0;
        var isTan = 1;
        var absx = neg != 0 ? -x : x;
        var i = ReduceFast(out h, out l, absx);
        i &= 0x3ff;
        isTan ^= i >> 9;
        neg ^= i >> 9;
        i &= 0x1ff;
        if ((i & 0x100) != 0)
        {
            isTan = isTan == 0 ? 1 : 0;
            i = 0x1ff - i;
            h = 0.00048828125 - h;
            l = -l;
        }

        if (i == 0 && h < QuarterGuard)
        {
            // too close to 0 or to a quarter turn: let the accurate phase decide
            return 1.0;
        }

        var sc = Angles.Slice(Triple * i, Triple);
        h -= sc[0];
        FastTwoSum(out h, out l, h, l);
        Multiply(out var uh, out var ul, h, h);
        ul = Math.FusedMultiplyAdd(h + h, l, ul);
        SinFast(out var sh, out var sl, h, l, uh, ul);
        CosFast(out var ch, out var cl, uh, ul);
        Quotient(out h, out l, sc, sh, sl, ch, cl, isTan != 0);
        var sign = neg == 0 ? 1.0 : -1.0;
        h *= sign;
        l *= sign;
        return h * 1.4928955695357043e-20;
    }

    // Combines the tabulated sine and cosine with those of the remainder and divides.
    private static void Quotient(
        out double h, out double l, ReadOnlySpan<double> sc, double sh, double sl, double ch, double cl, bool isTan)
    {
        Scale(out var sh0, out var sl0, sc[2], sh, sl);
        Scale(out var ch0, out var cl0, sc[1], ch, cl);
        FastTwoSum(out var h1, out var l1, ch0, sh0);
        l1 += sl0 + cl0;
        Scale(out ch, out cl, sc[2], ch, cl);
        Scale(out sh, out sl, sc[1], sh, sl);
        FastTwoSum(out var h2, out var l2, ch, -sh);
        l2 += cl - sl;
        if (isTan)
        {
            Divide(out h, out l, h1, l1, h2, l2);
        }
        else
        {
            Divide(out h, out l, h2, l2, h1, l1);
        }
    }

    private static void Multiply(out double hi, out double lo, double a, double b)
    {
        hi = a * b;
        lo = Math.FusedMultiplyAdd(a, b, -hi);
    }

    // a * (bh + bl)
    private static void Scale(out double hi, out double lo, double a, double bh, double bl)
    {
        Multiply(out hi, out lo, a, bh);
        lo = Math.FusedMultiplyAdd(a, bl, lo);
    }

    // (ah + al) * (bh + bl)
    private static void Product(out double hi, out double lo, double ah, double al, double bh, double bl)
    {
        Multiply(out hi, out var s, ah, bh);
        var t = Math.FusedMultiplyAdd(al, bh, s);
        lo = Math.FusedMultiplyAdd(ah, bl, t);
    }

    private static void FastTwoSum(out double hi, out double lo, double a, double b)
    {
        hi = DoubleDouble.FastTwoSum(a, b, out lo);
    }

    private static void SinFast(out double h, out double l, double xh, double xl, double uh, double ul)
    {
        h = SinPolyFast[4];
        h = Math.FusedMultiplyAdd(h, uh, SinPolyFast[3]);
        h = Math.FusedMultiplyAdd(h, uh, SinPolyFast[2]);
        Scale(out h, out l, h, uh, ul);
        FastTwoSum(out h, out var t, SinPolyFast[0], h);
        l += SinPolyFast[1] + t;
        Product(out h, out l, h, l, xh, xl);
    }

    private static void CosFast(out double h, out double l, double uh, double ul)
    {
        h = CosPolyFast[4];
        h = Math.FusedMultiplyAdd(h, uh, CosPolyFast[3]);
        h = Math.FusedMultiplyAdd(h, uh, CosPolyFast[2]);
        Scale(out h, out l, h, uh, ul);
        FastTwoSum(out h, out var t, CosPolyFast[0], h);
        l += CosPolyFast[1] + t;
    }

    private static void Divide(out double h, out double l, double bh, double bl, double ah, double al)
    {
        var y = 1.0 / ah;
        h = bh * y;
        var eh = Math.FusedMultiplyAdd(ah, -h, bh);
        var el = Math.FusedMultiplyAdd(al, -h, bl);
        l = y * (eh + el);
    }

    // x/(2 pi) mod 1 = i/2^11 + h + l for x > 0; returns i.
    private static int ReduceFast(out double h, out double l, double x)
    {
        if (x <= FullTurn)
        {
            // 1/(2 pi) as two doubles
            Multiply(out h, out l, 0.15915494309189535, x);
            l = Math.FusedMultiplyAdd(-9.839338337591243e-18, x, l);
        }
        else
        {
            ReduceLarge(out h, out l, x);
        }

        var i = Math.Floor(h * 2048.0);
        h = Math.FusedMultiplyAdd(i, -0.00048828125, h);
        return (int)i;
    }

    private static void ReduceLarge(out double h, out double l, double x)
    {
        var t = BitConverter.DoubleToUInt64Bits(x);
        var e = (int)(t >> 52) & ExponentMask;
        var m = (1UL << 52) | (t & MantissaMask);
        ulong c0, c1, c2;
        UInt128 u, v;
        if (e <= ShortExponent)
        {
            v = (UInt128)m * TwoOverPi[2];
            u = (UInt128)m * TwoOverPi[1];
            c0 = (ulong)(u + (v >> 64));
            c1 = (ulong)(u >> 64) + (c0 < (ulong)u ? 1UL : 0);
            u = (UInt128)m * TwoOverPi[0];
            c1 += (ulong)u;
            c2 = (ulong)(u >> 64) + (c1 < (ulong)u ? 1UL : 0);
            e = 1075 - e;
        }
        else
        {
            var i = (e - 1138 + 63) >> 6;
            v = (UInt128)m * TwoOverPi[i + 3];
            u = (UInt128)m * TwoOverPi[i + 2];
            c0 = (ulong)(u + (v >> 64));
            c1 = (ulong)(u >> 64) + (c0 < (ulong)u ? 1UL : 0);
            u = (UInt128)m * TwoOverPi[i + 1];
            c1 += (ulong)u;
            c2 = (ulong)(u >> 64) + (c1 < (ulong)u ? 1UL : 0);
            u = (UInt128)m * TwoOverPi[i];
            c2 += (ulong)u;
            e = 1139 + (i << 6) - e;
        }

        if (e == Word)
        {
            c0 = c1;
            c1 = c2;
        }
        else
        {
            c0 = (c1 << (64 - e)) | c0 >> e;
            c1 = (c2 << (64 - e)) | c1 >> e;
        }

        SetFraction(out h, out l, c1, c0);
    }

    // h + l from the 128 fraction bits c1:c0, as two doubles.
    private static void SetFraction(out double h, out double l, ulong c1, ulong c0)
    {
        h = 0;
        l = 0;
        if (c1 != 0)
        {
            var e = BitOperations.LeadingZeroCount(c1);
            if (e != 0)
            {
                c1 = (c1 << e) | (c0 >> (64 - e));
                c0 <<= e;
            }

            var f = (ulong)(0x3fe - e);
            h = BitConverter.UInt64BitsToDouble((f << 52) | ((c1 << 1) >> 12));
            c0 = (c1 << 53) | (c0 >> 11);
            if (c0 != 0)
            {
                var g = BitOperations.LeadingZeroCount(c0);
                if (g != 0)
                {
                    c0 <<= g;
                }

                l = BitConverter.UInt64BitsToDouble(((f - 53 - (ulong)g) << 52) | ((c0 << 1) >> 12));
            }
        }
        else if (c0 != 0)
        {
            var e = BitOperations.LeadingZeroCount(c0);
            var f = (ulong)(0x3fe - 64 - e);
            c0 = (e == Word - 1) ? 0 : c0 << (e + 1);
            h = BitConverter.UInt64BitsToDouble((f << 52) | (c0 >> 12));
            c0 <<= 52;
            if (c0 != 0)
            {
                var g = BitOperations.LeadingZeroCount(c0);
                c0 <<= g + 1;
                l = BitConverter.UInt64BitsToDouble(((f - 53 - (ulong)g) << 52) | (c0 >> 12));
            }
        }
    }

    // The accurate phase, in 128-bit arithmetic.
    private static double Accurate(double x)
    {
        var absx = (x > 0) ? x : -x;
        var r = Reduce(CoreMathDint.FromDouble(absx));
        var isTan = true;
        var neg = x < 0;
        var i = Split(ref r);
        i &= 0x3ff;
        if ((i & 0x200) != 0)
        {
            isTan = false;
            neg = !neg;
            i &= 0x1ff;
        }

        if ((i & 0x100) != 0)
        {
            isTan = !isTan;
            // 2^-11 - r
            r = CoreMathDint.Add(Step, r with { Sign = 1 });
            i = 0x1ff - i;
        }

        var u = Evaluate(r, i, isTan);
        var hi = u.High;
        var low = u.Low;
        var lo0 = unchecked(low - AccurateError);
        var hi0 = unchecked(hi - (lo0 > low ? 1UL : 0));
        var lo1 = unchecked(low + AccurateError);
        var hi1 = unchecked(hi + (lo1 < low ? 1UL : 0));
        if ((hi0 >> 10) != (hi1 >> 10))
        {
            var ax = Math.Abs(x);
            for (var j = 0; j < Exceptions.Length; j += Triple)
            {
                if (ax == Exceptions[j])
                {
                    var high = Exceptions[j + 1];
                    var tail = Exceptions[j + 2];
                    return (x > 0) ? high + tail : -high - tail;
                }
            }
        }

        if (neg)
        {
            u = u.Negated();
        }

        return u.ToDouble();
    }

    // tan (or cot) of pi*i/2^10 + 2 pi r.
    private static CoreMathDint Evaluate(in CoreMathDint r, int i, bool isTan)
    {
        var r2 = CoreMathDint.Multiply(r, r);
        var u = CosAccurate(r2);
        var v = SinAccurate(r, r2);
        var s = Entry(Sines, i);
        var c = Entry(Cosines, i);
        var sine = CoreMathDint.Add(CoreMathDint.Multiply(s, u), CoreMathDint.Multiply(c, v));
        u = CoreMathDint.Multiply(c, u);
        v = CoreMathDint.Multiply(s, v).Negated();
        var cosine = CoreMathDint.Add(u, v);
        return isTan ? CoreMathDint.Divide(sine, cosine) : CoreMathDint.Divide(cosine, sine);
    }

    // An element of a table of dint64_t stored as (high, low, exponent, sign).
    private static CoreMathDint Entry(ReadOnlySpan<ulong> table, int index)
    {
        var e = table.Slice(Quad * index, Quad);
        return new CoreMathDint(new UInt128(e[0], e[1]), unchecked((long)e[2]), e[3]);
    }

    private static CoreMathDint SinAccurate(in CoreMathDint x, in CoreMathDint x2)
    {
        var y = CoreMathDint.MultiplyShort(x2, Entry(SinPoly, 5));
        y = CoreMathDint.Add(y, Entry(SinPoly, 4));
        for (var i = 3; i >= 0; i--)
        {
            y = CoreMathDint.Multiply(y, x2);
            y = CoreMathDint.Add(y, Entry(SinPoly, i));
        }

        return CoreMathDint.Multiply(y, x);
    }

    private static CoreMathDint CosAccurate(in CoreMathDint x2)
    {
        var y = CoreMathDint.MultiplyShort(x2, Entry(CosPoly, 5));
        y = CoreMathDint.Add(y, Entry(CosPoly, 4));
        for (var i = 3; i >= 0; i--)
        {
            y = CoreMathDint.Multiply(y, x2);
            y = CoreMathDint.Add(y, Entry(CosPoly, i));
        }

        return y;
    }

    // Shifts the leading bit of the mantissa to the top.
    private static CoreMathDint Normalize(ulong hi, ulong lo, long exponent)
    {
        if (hi != 0)
        {
            var count = BitOperations.LeadingZeroCount(hi);
            if (count != 0)
            {
                hi = (hi << count) | (lo >> (64 - count));
                lo <<= count;
            }

            exponent -= count;
        }
        else if (lo != 0)
        {
            var count = BitOperations.LeadingZeroCount(lo);
            hi = lo << count;
            lo = 0;
            exponent -= 64 + count;
        }

        return new CoreMathDint(new UInt128(hi, lo), exponent, 0);
    }

    // x/(2 pi) mod 1 for x > 0.
    private static CoreMathDint Reduce(in CoreMathDint x)
    {
        var e = (int)x.Exponent;
        var xh = x.High;
        if (e > SmallExponent)
        {
            return ReduceWide(xh, e);
        }

        var u = (UInt128)xh * TwoOverPi[1];
        var tiny = (ulong)u;
        var lo = (ulong)(u >> 64);
        u = (UInt128)xh * TwoOverPi[0];
        lo += (ulong)u;
        var hi = (ulong)(u >> 64) + (lo < (ulong)u ? 1UL : 0);
        var result = Normalize(hi, lo, e);
        var shift = e - (int)result.Exponent;
        return shift != 0 ? result with { Mantissa = result.Mantissa | (tiny >> (64 - shift)) } : result;
    }

    private static CoreMathDint ReduceWide(ulong xh, int e)
    {
        var i = (e < ShortLimit) ? 0 : (e - 127 + 64 - 1) >> 6;
        Span<ulong> c = stackalloc ulong[Words];
        var u = (UInt128)xh * TwoOverPi[i + 3];
        c[0] = (ulong)u;
        c[1] = (ulong)(u >> 64);
        for (var k = 1; k <= Products; k++)
        {
            u = (UInt128)xh * TwoOverPi[i + 3 - k];
            c[k] += (ulong)u;
            c[k + 1] = (ulong)(u >> 64) + (c[k] < (ulong)u ? 1UL : 0);
        }

        var f = e - 64 * i;
        ulong hi, lo, tiny;
        if (f < Word)
        {
            hi = (c[4] << f) | (c[3] >> (64 - f));
            lo = (c[3] << f) | (c[2] >> (64 - f));
            tiny = (c[2] << f) | (c[1] >> (64 - f));
        }
        else if (f == Word)
        {
            hi = c[3];
            lo = c[2];
            tiny = c[1];
        }
        else
        {
            var g = f - 64;
            u = (UInt128)xh * TwoOverPi[i + 4];
            u >>= 64;
            c[0] += (ulong)u;
            var carry = c[0] < u;
            foreach (ref var word in c[1..])
            {
                if (!carry)
                {
                    break;
                }

                word++;
                carry = word == 0;
            }

            hi = (c[3] << g) | (c[2] >> (64 - g));
            lo = (c[2] << g) | (c[1] >> (64 - g));
            tiny = (c[1] << g) | (c[0] >> (64 - g));
        }

        var result = Normalize(hi, lo, 0);
        return result.Exponent < 0
            ? result with { Mantissa = result.Mantissa | (tiny >> (64 + (int)result.Exponent)) }
            : result;
    }

    // Takes the leading 11 bits of r: returns i and leaves r - i/2^11.
    private static int Split(ref CoreMathDint r)
    {
        if (r.Exponent <= SplitExponent)
        {
            return 0;
        }

        var sh = 64 - 11 - (int)r.Exponent;
        var i = (int)(r.High >> sh);
        r = Normalize(r.High & ((1UL << sh) - 1), r.Low, r.Exponent) with { Sign = r.Sign };
        return i;
    }
}
