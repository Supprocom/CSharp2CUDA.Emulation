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
// ported to C# from src/binary64/tan/tan.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathTan
{
    // UGG override: UGG7001
    // Why: these are the range ends and widths of CORE-MATH's tan.
    private const int
        ExponentMask = 0x7ff, // biased exponent of infinity and NaN
        ShortExponent = 1074, // up to this biased exponent, the first words of 1/(2 pi) suffice
        Word = 64, // bits of a word
        Triple = 3; // numbers in a row of Angles

    // UGG override: UGG7001
    // Why: these are the bit patterns CORE-MATH's tan compares with.
    private const ulong
        MagnitudeMask = 0x7fffffffffffffffUL, // all bits but the sign
        MantissaMask = 0xfffffffffffffUL, // the 52 stored mantissa bits
        InfinityShifted = 0x7ffUL << 53, // infinity without its sign
        LinearBits = 0x3e4d12ed0af1a27eUL; // up to it, tan(x) rounds like x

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
        return left == right ? left : Undecided(x);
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
            // too close to 0 or to a quarter turn: let the second pass decide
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
        var words = CoreMathTrig.TwoOverPi[1..];
        ulong c0, c1, c2;
        UInt128 u, v;
        if (e <= ShortExponent)
        {
            v = (UInt128)m * words[2];
            u = (UInt128)m * words[1];
            c0 = (ulong)(u + (v >> 64));
            c1 = (ulong)(u >> 64) + (c0 < (ulong)u ? 1UL : 0);
            u = (UInt128)m * words[0];
            c1 += (ulong)u;
            c2 = (ulong)(u >> 64) + (c1 < (ulong)u ? 1UL : 0);
            e = 1075 - e;
        }
        else
        {
            var i = (e - 1138 + 63) >> 6;
            v = (UInt128)m * words[i + 3];
            u = (UInt128)m * words[i + 2];
            c0 = (ulong)(u + (v >> 64));
            c1 = (ulong)(u >> 64) + (c0 < (ulong)u ? 1UL : 0);
            u = (UInt128)m * words[i + 1];
            c1 += (ulong)u;
            c2 = (ulong)(u >> 64) + (c1 < (ulong)u ? 1UL : 0);
            u = (UInt128)m * words[i];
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

    private static double Undecided(double x) =>
        SecondPass.TryRound(SecondPass.Tan(x), out var result)
            ? result
            : ThirdPass.Of(Float128Transcendental.Tan, x);
}
