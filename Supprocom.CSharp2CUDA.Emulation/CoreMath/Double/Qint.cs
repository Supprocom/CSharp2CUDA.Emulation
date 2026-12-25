/* Correctly-rounded power function for two binary64 values.

Copyright (c) 2022, 2023 CERN and Inria
Authors: Tom Hubrecht and Paul Zimmermann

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
// ported to C# from src/binary64/pow/qint.h at commit 441f0ee.

using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

// CORE-MATH's qint64_t: (-1)^Sign * (Rh * 2^128 + Rl) / 2^255 * 2^Exponent.
[StructLayout(LayoutKind.Auto)]
internal readonly record struct Qint(UInt128 Rh, UInt128 Rl, long Exponent, ulong Sign)
{
    // UGG override: UGG7001
    // Why: these are the limb widths of CORE-MATH's qint64_t; with other values, the arithmetic is wrong.
    private const int
        HalfBits = 128, // the bits of Rh or Rl
        AllBits = 256, // the bits of both
        UnitFactor = 1, // the product is the other factor
        LimbBits = 64; // the bits of one of the four limbs

    internal ulong Hh => (ulong)(Rh >> 64);

    internal ulong Hl => (ulong)Rh;

    internal ulong Lh => (ulong)(Rl >> 64);

    internal ulong Ll => (ulong)Rl;

    // The entry i of a table of (hh, hl, lh, ll, ex, sgn).
    internal static Qint Read(ReadOnlySpan<ulong> table, int i) =>
        new(new UInt128(table[6 * i], table[(6 * i) + 1]), new UInt128(table[(6 * i) + 2], table[(6 * i) + 3]),
            (long)table[(6 * i) + 4], table[(6 * i) + 5]);

    private static int LeadingZeros(UInt128 x)
    {
        ulong high = (ulong)(x >> 64);
        return high != 0 ? BitOperations.LeadingZeroCount(high) : LimbBits + BitOperations.LeadingZeroCount((ulong)x);
    }

    private static int LeadingZeros(UInt128 high, UInt128 low) => high != 0 ? LeadingZeros(high) : HalfBits + LeadingZeros(low);

    internal static Qint Add(Qint a, Qint b)
    {
        if (a.Rh == 0 && a.Rl == 0)
            return b;
        if (b.Rh == 0 && b.Rl == 0)
            return a;
        int order = a.Exponent != b.Exponent ? a.Exponent.CompareTo(b.Exponent)
            : a.Rh != b.Rh ? a.Rh.CompareTo(b.Rh) : a.Rl.CompareTo(b.Rl);
        if (order == 0)
            return (a.Sign ^ b.Sign) != 0 ? default : a with { Exponent = a.Exponent + 1 };
        if (order < 0)
            (a, b) = (b, a);
        return (a.Sign ^ b.Sign) != 0 ? Subtract(a, b) : Sum(a, b);
    }

    // |a| + |b| with the sign of a, for |a| > |b|.
    private static Qint Sum(in Qint a, in Qint b)
    {
        Shifted(b, a.Exponent - b.Exponent, out UInt128 bh, out UInt128 bl);
        long exponent = a.Exponent;
        UInt128 ch = a.Rh + bh;
        int carry = ch < a.Rh ? 1 : 0;
        UInt128 cl = a.Rl + bl;
        if (cl < a.Rl)
        {
            ++ch;
            carry += ch == 0 ? 1 : 0;
        }
        if (carry != 0)
        {
            cl = (ch << 127) | (cl >> 1);
            ch = ((UInt128)1 << 127) | (ch >> 1);
            exponent++;
        }
        return new Qint(ch, cl, exponent, a.Sign);
    }

    // b's limbs shifted right by k bits, the difference of the exponents.
    private static void Shifted(in Qint b, long k, out UInt128 bh, out UInt128 bl)
    {
        bh = b.Rh;
        bl = b.Rl;
        if (k <= 0)
            return;
        if (k >= HalfBits)
        {
            bl = k < AllBits ? bh >> (int)(k - 128) : 0;
            bh = 0;
        }
        else
        {
            bl = (bl >> (int)k) | (bh << (int)(128 - k));
            bh >>= (int)k;
        }
    }

    // |a| - |b| with the sign of a, for |a| > |b|.
    private static Qint Subtract(in Qint a, in Qint b)
    {
        UInt128 ah = a.Rh, al = a.Rl;
        long exponent = a.Exponent;
        long k = a.Exponent - b.Exponent;
        Shifted(b, k, out UInt128 bh, out UInt128 bl);
        UInt128 ch = ah - bh;
        UInt128 cl = al - bl;
        if (cl > al)
            ch--;
        int ex = LeadingZeros(ch, cl);
        if (ex > 0)
        {
            if (ex >= HalfBits)
            {
                ah = al << (ex - 128);
                al = 0;
            }
            else
            {
                ah = (ah << ex) | (al >> (128 - ex));
                al <<= ex;
            }
            Align(b.Rh, b.Rl, (int)(ex - k), out bh, out bl);
            exponent -= ex;
            ch = ah - bh;
            cl = al - bl;
            if (cl > al)
                ch--;
            ex = LeadingZeros(ch, cl);
        }
        if (ex != 0)
        {
            ch = (ch << ex) | (cl >> (128 - ex));
            cl <<= ex;
        }
        return new Qint(ch, cl, exponent - ex, a.Sign);
    }

    // b shifted left by sh bits, or right when sh is negative.
    private static void Align(UInt128 high, UInt128 low, int sh, out UInt128 bh, out UInt128 bl)
    {
        bh = high;
        bl = low;
        if (sh >= 0)
        {
            if (sh >= HalfBits)
            {
                bh = bl << (sh - 128);
                bl = 0;
            }
            else if (sh > 0)
            {
                bh = (bh << sh) | (bl >> (128 - sh));
                bl <<= sh;
            }
        }
        else
        {
            int j = -sh;
            if (j >= HalfBits)
            {
                bl = bh >> (j - 128);
                bh = 0;
            }
            else
            {
                bl = (bh << (128 - j)) | (bl >> j);
                bh >>= j;
            }
        }
    }

    // The sum from the upper halves alone.
    internal static Qint AddHigh(Qint a, Qint b)
    {
        if (a.Rh == 0)
            return b;
        if (b.Rh == 0)
            return a;
        int order = a.Exponent != b.Exponent ? a.Exponent.CompareTo(b.Exponent) : a.Rh.CompareTo(b.Rh);
        if (order == 0)
            return (a.Sign ^ b.Sign) != 0 ? default : a with { Exponent = a.Exponent + 1 };
        if (order < 0)
            (a, b) = (b, a);
        UInt128 ah = a.Rh, bh = b.Rh;
        long exponent = a.Exponent;
        ulong k = (ulong)(a.Exponent - b.Exponent);
        if (k > 0)
            bh = k >= HalfBits ? 0 : bh >> (int)k;
        UInt128 ch;
        if ((a.Sign ^ b.Sign) != 0)
        {
            ch = ah - bh;
            int ex = LeadingZeros(ch);
            if (ex > 0)
            {
                ah <<= ex;
                bh = (ulong)ex >= k ? b.Rh << (int)((ulong)ex - k) : b.Rh >> (int)(k - (ulong)ex);
                exponent -= ex;
                ch = ah - bh;
                ex = LeadingZeros(ch);
            }
            ch <<= ex;
            exponent -= ex;
        }
        else
        {
            ch = ah + bh;
            if (ch < ah)
            {
                ch = ((UInt128)1 << 127) | (ch >> 1);
                exponent++;
            }
        }
        return new Qint(ch, 0, exponent, a.Sign);
    }

    // Adds b to a and returns the carry.
    private static ulong Carry(UInt128 a, UInt128 b, out UInt128 sum)
    {
        sum = a + b;
        return sum < a ? 1UL : 0UL;
    }

    // The product's upper part t6 and the next 128 bits from t5 and t4, shifted to a leading one.
    private static Qint Normalize(UInt128 t6, UInt128 t5, UInt128 t4, in Qint a, in Qint b)
    {
        t5 = (t5 << 64) | (t4 & ulong.MaxValue);
        return Shift(t6, t5, a, b);
    }

    private static Qint Shift(UInt128 high, UInt128 low, in Qint a, in Qint b)
    {
        int ex = (int)(high >> 127) ^ 1;
        if (ex != 0)
        {
            high = (high << 1) | (low >> 127);
            low <<= 1;
        }
        return new Qint(high, low, a.Exponent + b.Exponent + 1 - ex, a.Sign ^ b.Sign);
    }

    internal static Qint Multiply(in Qint a, in Qint b)
    {
        UInt128 r33 = (UInt128)a.Hh * b.Hh;
        UInt128 r32 = (UInt128)a.Hh * b.Hl;
        UInt128 r23 = (UInt128)a.Hl * b.Hh;
        UInt128 r31 = (UInt128)a.Hh * b.Lh;
        UInt128 r13 = (UInt128)a.Lh * b.Hh;
        UInt128 r22 = (UInt128)a.Hl * b.Hl;
        UInt128 r30 = (UInt128)a.Hh * b.Ll;
        UInt128 r03 = (UInt128)a.Ll * b.Hh;
        UInt128 r21 = (UInt128)a.Hl * b.Lh;
        UInt128 r12 = (UInt128)a.Lh * b.Hl;
        UInt128 t3 = (r12 >> 64) + (r21 >> 64) + (r03 >> 64) + (r30 >> 64);
        ulong c4 = Carry(r22, t3, out UInt128 t4);
        c4 += Carry(r13, t4, out t4);
        c4 += Carry(r31, t4, out t4);
        ulong c5 = Carry(r23, t4 >> 64, out UInt128 t5);
        c5 += Carry(r32, t5, out t5);
        UInt128 t6 = r33 + (((UInt128)c5 << 64) | (t5 >> 64)) + c4;
        return Normalize(t6, t5, t4, a, b);
    }

    // The product from the three upper limbs of each.
    internal static Qint Multiply33(in Qint a, in Qint b)
    {
        UInt128 r33 = (UInt128)a.Hh * b.Hh;
        UInt128 r32 = (UInt128)a.Hh * b.Hl;
        UInt128 r23 = (UInt128)a.Hl * b.Hh;
        UInt128 r31 = (UInt128)a.Hh * b.Lh;
        UInt128 r13 = (UInt128)a.Lh * b.Hh;
        UInt128 r22 = (UInt128)a.Hl * b.Hl;
        UInt128 r21 = (UInt128)a.Hl * b.Lh;
        UInt128 r12 = (UInt128)a.Lh * b.Hl;
        UInt128 t3 = (r12 >> 64) + (r21 >> 64);
        ulong c4 = Carry(r22, t3, out UInt128 t4);
        c4 += Carry(r13, t4, out t4);
        c4 += Carry(r31, t4, out t4);
        ulong c5 = Carry(r23, t4 >> 64, out UInt128 t5);
        c5 += Carry(r32, t5, out t5);
        UInt128 t6 = r33 + (((UInt128)c5 << 64) | (t5 >> 64)) + c4;
        return Normalize(t6, t5, t4, a, b);
    }

    // a times the upper limb of b.
    internal static Qint Multiply41(in Qint a, in Qint b)
    {
        UInt128 r33 = (UInt128)a.Hh * b.Hh;
        UInt128 r23 = (UInt128)a.Hl * b.Hh;
        UInt128 r13 = (UInt128)a.Lh * b.Hh;
        UInt128 r03 = (UInt128)a.Ll * b.Hh;
        UInt128 t3 = r03 >> 64;
        ulong c4 = Carry(r13, t3, out UInt128 t4);
        ulong c5 = Carry(r23, t4 >> 64, out UInt128 t5);
        UInt128 t6 = r33 + (((UInt128)c5 << 64) | (t5 >> 64)) + c4;
        return Normalize(t6, t5, t4, a, b);
    }

    // Three limbs of a times the upper limb of b.
    internal static Qint Multiply31(in Qint a, in Qint b)
    {
        UInt128 r33 = (UInt128)a.Hh * b.Hh;
        UInt128 r23 = (UInt128)a.Hl * b.Hh;
        UInt128 t4 = (UInt128)a.Lh * b.Hh;
        ulong c5 = Carry(r23, t4 >> 64, out UInt128 t5);
        UInt128 t6 = r33 + (((UInt128)c5 << 64) | (t5 >> 64));
        return Normalize(t6, t5, t4, a, b);
    }

    // The product from the two upper limbs of each.
    internal static Qint Multiply22(in Qint a, in Qint b)
    {
        UInt128 r33 = (UInt128)a.Hh * b.Hh;
        UInt128 r32 = (UInt128)a.Hh * b.Hl;
        UInt128 r23 = (UInt128)a.Hl * b.Hh;
        UInt128 t4 = (UInt128)a.Hl * b.Hl;
        ulong c5 = Carry(r23, t4 >> 64, out UInt128 t5);
        c5 += Carry(r32, t5, out t5);
        UInt128 t6 = r33 + (((UInt128)c5 << 64) | (t5 >> 64));
        return Normalize(t6, t5, t4, a, b);
    }

    // Two limbs of a times the upper limb of b.
    internal static Qint Multiply21(in Qint a, in Qint b)
    {
        UInt128 r33 = (UInt128)a.Hh * b.Hh;
        UInt128 r23 = (UInt128)a.Hl * b.Hh;
        return Shift(r33 + (r23 >> 64), r23 << 64, a, b);
    }

    // The product of the upper limbs.
    internal static Qint Multiply11(in Qint a, in Qint b)
    {
        UInt128 t6 = (UInt128)a.Hh * b.Hh;
        int ex = (int)(t6 >> 127) ^ 1;
        return new Qint(t6 << ex, 0, a.Exponent + b.Exponent + 1 - ex, a.Sign ^ b.Sign);
    }

    // a times the integer b.
    internal static Qint Multiply(long b, in Qint a)
    {
        if (b == 0)
            return default;
        ulong c = (ulong)Math.Abs(b);
        ulong sign = (b < 0 ? 1UL : 0UL) ^ a.Sign;
        if (c == UnitFactor)
            return a with { Sign = sign };
        long exponent = a.Exponent + 64;
        int k = BitOperations.LeadingZeroCount(c);
        c <<= k;
        exponent -= k;
        UInt128 t3 = (UInt128)a.Hh * c;
        UInt128 t2 = (UInt128)a.Hl * c;
        UInt128 t1 = (UInt128)a.Lh * c;
        UInt128 t0 = (UInt128)a.Ll * c;
        ulong cy = Carry(t0 >> 64, t1, out t1);
        cy = Carry(((UInt128)cy << 64) | (t1 >> 64), t2, out t2);
        t3 += ((UInt128)cy << 64) | (t2 >> 64);
        int ex = BitOperations.LeadingZeroCount((ulong)(t3 >> 64));
        t2 = (t2 << 64) | (t1 & ulong.MaxValue);
        if (ex != 0)
            return new Qint((t3 << 1) | (t2 >> 127), t2 << 1, exponent - 1, sign);
        return new Qint(t3, t2, exponent, sign);
    }
}
