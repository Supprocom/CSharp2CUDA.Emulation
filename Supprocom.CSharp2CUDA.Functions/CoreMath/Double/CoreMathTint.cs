/* Fast 192-bit arithmetic routines.

Copyright (c) 2023-2024 Paul Zimmermann and Alexei Sibidanov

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
// Ported to C# from src/binary64/atan2/tint.h at commit 441f0ee.

using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// CORE-MATH's tint_t: (-1)^Sign * (High/2^128 + Low/2^192) * 2^Exponent with a 192-bit mantissa,
// whose top bit is set unless the value is zero. Used by the accurate phase of atan2.
[StructLayout(LayoutKind.Auto)]
internal readonly partial record struct CoreMathTint(UInt128 High, ulong Low, long Exponent, ulong Sign)
{
    // UGG override: UGG7001
    // Why: these are the word widths and rounding positions of CORE-MATH's 192-bit numbers.
    private const int
        Word = 64, // bits of a word
        OneBitCancelled = 1, // at most one leading bit lost in a subtraction
        TwoWords = 128, // bits of two words
        ThreeWords = 192, // bits of three words
        Overflow = 1025, // from this exponent on, the value rounds to infinity
        Smallest = -1074, // the exponent of the smallest subnormal
        SubnormalExponent = -1022; // up to this exponent, the result is subnormal

    // UGG override: UGG7001
    // Why: these are the bit patterns of CORE-MATH's rounding test on the 11 bits below a double's mantissa.
    private const ulong
        MagnitudeMask = 0x7fffffffffffffffUL, // all bits of a double but the sign
        RoundingBits = 0x7ff, // the 11 bits below the mantissa
        HalfBit = 0x400, // half a unit of the last place
        BelowHalf = 0x3ff; // just below half a unit

    // UGG override: UGG7001
    // Why: this bound decides when the 192-bit reciprocal of CORE-MATH's atan2 starts from a subnormal.
    private const double
        SmallestNormal = 2.2250738585072014e-308; // 2^-1022

    private bool IsZero => (ulong)(High >> 64) == 0;

    internal CoreMathTint Negated() => this with { Sign = 1 - Sign };

    internal static CoreMathTint Multiply(in CoreMathTint a, in CoreMathTint b)
    {
        var exponent = a.Exponent + b.Exponent;
        var sign = a.Sign ^ b.Sign;
        UInt128 ah = (ulong)(a.High >> 64), am = (ulong)a.High, al = a.Low;
        UInt128 bh = (ulong)(b.High >> 64), bm = (ulong)b.High, bl = b.Low;
        UInt128 rh = ah * bh, rm1 = ah * bm, rm2 = am * bh;
        UInt128 rl1 = ah * bl, rl2 = am * bm, rl3 = al * bh;
        var high = (ulong)(rh >> 64);
        var middle = (ulong)rh;
        var low = (ulong)rm1;
        var h = (ulong)(rm1 >> 64);
        middle += h;
        high += middle < h ? 1UL : 0;
        var l = (ulong)rm2;
        h = (ulong)(rm2 >> 64);
        low += l;
        var carry = low < l ? 1UL : 0;
        middle += h;
        high += middle < h ? 1UL : 0;
        rl1 = (rl1 >> 64) + (rl2 >> 64) + (rl3 >> 64);
        l = (ulong)rl1;
        carry += (ulong)(rl1 >> 64);
        low += l;
        carry += low < l ? 1UL : 0;
        middle += carry;
        high += middle < carry ? 1UL : 0;
        if (high >> 63 == 0)
        {
            high = (high << 1) | (middle >> 63);
            middle = (middle << 1) | (low >> 63);
            low <<= 1;
            exponent--;
        }

        return new CoreMathTint(new UInt128(high, middle), low, exponent, sign);
    }

    internal static CoreMathTint Add(in CoreMathTint first, in CoreMathTint second)
    {
        var a = first;
        var b = second;
        var order = CompareMagnitudes(a, b);
        if (order == 0)
        {
            return (a.Sign ^ b.Sign) != 0 ? Zero : a with { Exponent = a.Exponent + 1 };
        }

        if (order < 0)
        {
            (a, b) = (b, a);
        }

        var shift = (ulong)(a.Exponent - b.Exponent);
        ShiftRight(b.High, b.Low, unchecked((int)shift), out var th, out var tl);
        return (a.Sign ^ b.Sign) != 0 ? Difference(a, b, th, tl, shift) : Sum(a, th, tl);
    }

    // |a| - |b| for |a| > |b|, where th:tl is b shifted to a's exponent.
    private static CoreMathTint Difference(
        in CoreMathTint a, in CoreMathTint b, UInt128 th, ulong tl, ulong shift)
    {
        tl = a.Low - tl;
        th = a.High - th - (tl > a.Low ? 1UL : 0);
        var zeros = LeadingZeros(th, tl);
        ulong removed;
        if (zeros <= OneBitCancelled || shift == 0)
        {
            ShiftLeft(th, tl, zeros, out var h, out var l);
            removed = (ulong)zeros;
            return new CoreMathTint(h, l, a.Exponent - (long)removed, a.Sign);
        }

        // most of the leading bits cancel: subtract again with b shifted less
        ShiftLeft(b.High, b.Low, unchecked((int)((ulong)zeros - shift)), out th, out tl);
        ShiftLeft(a.High, a.Low, zeros, out var rh, out var rl);
        tl = rl - tl;
        th = rh - th - (tl > rl ? 1UL : 0);
        var more = LeadingZeros(th, tl);
        ShiftLeft(th, tl, more, out rh, out rl);
        removed = (ulong)(zeros + more);
        return new CoreMathTint(rh, rl, a.Exponent - (long)removed, a.Sign);
    }

    private static CoreMathTint Sum(in CoreMathTint a, UInt128 th, ulong tl)
    {
        var low = a.Low + tl;
        var cl = low < a.Low ? 1UL : 0;
        var high = a.High + th;
        var ch = high < a.High ? 1UL : 0;
        high += cl;
        ch += high < cl ? 1UL : 0;
        if (ch == 0)
        {
            return new CoreMathTint(high, low, a.Exponent, a.Sign);
        }

        low = ((ulong)high << 63) | (low >> 1);
        high = ((UInt128)ch << 127) | (high >> 1);
        return new CoreMathTint(high, low, a.Exponent + 1, a.Sign);
    }

    private static int LeadingZeros(UInt128 high, ulong low)
    {
        var top = (ulong)(high >> 64);
        if (top != 0)
        {
            return BitOperations.LeadingZeroCount(top);
        }

        return high != 0
            ? 64 + BitOperations.LeadingZeroCount((ulong)high)
            : 128 + BitOperations.LeadingZeroCount(low);
    }

    private static int CompareMagnitudes(in CoreMathTint a, in CoreMathTint b)
    {
        if (a.IsZero)
        {
            return b.IsZero ? 0 : -1;
        }

        if (b.IsZero)
        {
            return 1;
        }

        var order = a.Exponent.CompareTo(b.Exponent);
        if (order != 0)
        {
            return order;
        }

        order = a.High.CompareTo(b.High);
        return order != 0 ? order : a.Low.CompareTo(b.Low);
    }

    private static void ShiftRight(UInt128 high, ulong low, int k, out UInt128 resultHigh, out ulong resultLow)
    {
        if (k == 0)
        {
            resultHigh = high;
            resultLow = low;
        }
        else if (k < Word)
        {
            resultHigh = high >> k;
            resultLow = (ulong)((high << (64 - k)) | (low >> k));
        }
        else if (k == Word)
        {
            resultHigh = high >> k;
            resultLow = (ulong)high;
        }
        else if (k < TwoWords)
        {
            resultHigh = high >> k;
            resultLow = (ulong)(high >> (k - 64));
        }
        else if (k < ThreeWords)
        {
            resultHigh = 0;
            resultLow = (ulong)(high >> (k - 64));
        }
        else
        {
            resultHigh = 0;
            resultLow = 0;
        }
    }

    private static void ShiftLeft(UInt128 high, ulong low, int k, out UInt128 resultHigh, out ulong resultLow)
    {
        if (k == 0)
        {
            resultHigh = high;
            resultLow = low;
        }
        else if (k < Word)
        {
            resultHigh = (high << k) | (low >> (64 - k));
            resultLow = low << k;
        }
        else if (k == Word)
        {
            resultHigh = (high << k) | low;
            resultLow = 0;
        }
        else if (k < TwoWords)
        {
            resultHigh = high << k | ((UInt128)low << (k - 64));
            resultLow = 0;
        }
        else if (k < ThreeWords)
        {
            resultHigh = (UInt128)low << (k - 64);
            resultLow = 0;
        }
        else
        {
            resultHigh = 0;
            resultLow = 0;
        }
    }

    // A finite non-zero double, exactly.
    internal static CoreMathTint FromDouble(double x)
    {
        var u = BitConverter.DoubleToUInt64Bits(x);
        var ax = u & MagnitudeMask;
        var e = (long)(ax >> 52);
        long exponent;
        ulong high;
        if (e != 0)
        {
            exponent = e - 0x3fe;
            high = (1UL << 63) | (ax << 11);
        }
        else
        {
            var zeros = BitOperations.LeadingZeroCount(ax);
            exponent = -0x3f2 - zeros;
            high = ax << zeros;
        }

        return new CoreMathTint(new UInt128(high, 0), 0, exponent, u >> 63);
    }

    // b / a
    internal static CoreMathTint Divide(in CoreMathTint b, in CoreMathTint a)
    {
        var y = Invert(a);
        var r = Multiply(y, b);
        var z = Multiply(a, r).Negated();
        z = Add(b, z);
        z = Multiply(y, z);
        return Add(r, z);
    }

    // 1 / a: the double reciprocal refined once.
    private static CoreMathTint Invert(in CoreMathTint a)
    {
        var approximation = a.ToDouble();
        var subnormal = Math.Abs(approximation) < SmallestNormal;
        if (subnormal)
        {
            approximation *= 9007199254740992.0;
        }

        var r = FromDouble(1.0 / approximation);
        if (subnormal)
        {
            r = r with { Exponent = r.Exponent + 53 };
        }

        var q = Multiply(a, r).Negated();
        q = Add(One, q);
        q = Multiply(r, q);
        return Add(r, q);
    }

    // The value truncated to 53 bits; an approximation, with no rounding decision.
    private double ToDouble() => Round(0, out var result) ? result : 0;

    // Rounds to the nearest double a value that stands for itself within error units of the last
    // place of Low. Returns false if that error leaves the rounding open.
    internal bool Round(ulong error, out double result)
    {
        if (Exponent >= Overflow)
        {
            result = Sign != 0 ? double.NegativeInfinity : double.PositiveInfinity;
            return true;
        }

        var hh = (ulong)(High >> 64);
        var mm = (ulong)High;
        var ll = Low;
        if (Exponent <= Smallest)
        {
            var tiny = Sign != 0 ? -double.Epsilon : double.Epsilon;
            if (Exponent < Smallest)
            {
                result = tiny * 0.5;
                return true;
            }

            var mid = hh == (1UL << 63) && mm == 0 && ll == 0;
            result = tiny * (mid ? 0.5 : 0.75);
            return true;
        }

        var ex = (int)Exponent;
        var low = hh & RoundingBits;
        if ((mm == 0 && (low == 0 || low == HalfBit) && ll < error)
            || (~mm == 0 && (low == BelowHalf || low == RoundingBits) && ~ll < error))
        {
            result = 0;
            return false;
        }

        if (ex <= SubnormalExponent)
        {
            var sh = -1021 - ex;
            ll = (mm << (64 - sh)) | (ll >> sh) | (ll > 0 ? 1UL : 0);
            mm = (hh << (64 - sh)) | (mm >> sh);
            hh >>= sh;
            low = hh & RoundingBits;
            ex += sh;
        }

        result = Assemble(hh >> 11, Tail(error, low, mm, ll), ex);
        return true;
    }

    // Where the value lies between two doubles, as a fraction of their distance; the exact
    // fraction is not needed, only its side of one half.
    private static double Tail(ulong error, ulong low, ulong mm, ulong ll)
    {
        if (error == 0)
        {
            return 0;
        }

        if (low < HalfBit)
        {
            return 0.25;
        }

        if (low > HalfBit)
        {
            return 0.75;
        }

        return (mm == 0 && ll == 0) ? 0.5 : 0.75;
    }

    // (h + l) * 2^(ex - 53), rounded once.
    private double Assemble(double h, double l, int ex)
    {
        var s = Sign == 0 ? 1.0 : -1.0;
        h = Math.FusedMultiplyAdd(l, s, s * h);
        h *= 2.220446049250313e-16;
        // times 2^(ex - 1), made by adding to the exponent field of 1
        return h * BitConverter.UInt64BitsToDouble(
            unchecked(BitConverter.DoubleToUInt64Bits(1.0) + ((ulong)(ex - 1) << 52)));
    }
}
