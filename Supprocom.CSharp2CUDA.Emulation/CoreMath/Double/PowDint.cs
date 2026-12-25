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
// ported to C# from src/binary64/pow/dint.h at commit 441f0ee.

using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

// CORE-MATH's dint64_t as pow uses it: (-1)^Sign * R / 2^127 * 2^Exponent.
[StructLayout(LayoutKind.Auto)]
internal readonly record struct PowDint(UInt128 R, long Exponent, ulong Sign)
{
    // UGG override: UGG7001
    // Why: these are the field widths of CORE-MATH's dint64_t and the exponent of its zero; with other values, the arithmetic is wrong.
    private const int
        Bits = 128, // the bits of R
        HalfBits = 64, // the bits of one half
        OneShift = 1, // exponents one apart: the subtraction keeps the bit shifted out
        ZeroExponent = -1076; // the exponent CORE-MATH gives zero

    internal ulong High => (ulong)(R >> 64);

    internal ulong Low => (ulong)R;

    internal static PowDint Zero => new(0, ZeroExponent, 0);

    // The entry i of a table of (hi, lo, ex, sgn).
    internal static PowDint Read(ReadOnlySpan<ulong> table, int i) =>
        new(new UInt128(table[4 * i], table[(4 * i) + 1]), (long)table[(4 * i) + 2], table[(4 * i) + 3]);

    internal static int CompareMagnitude(in PowDint a, in PowDint b)
    {
        if (a.High == 0)
            return b.High == 0 ? 0 : -1;
        if (b.High == 0)
            return 1;
        return a.Exponent != b.Exponent ? a.Exponent.CompareTo(b.Exponent) : a.R.CompareTo(b.R);
    }

    internal static PowDint Add(PowDint a, PowDint b)
    {
        if (a.R == 0)
            return b;
        int order = CompareMagnitude(a, b);
        if (order == 0)
            return (a.Sign ^ b.Sign) != 0 ? Zero : a with { Exponent = a.Exponent + 1 };
        if (order < 0)
            (a, b) = (b, a);
        UInt128 x = a.R, y = b.R;
        ulong k = (ulong)(a.Exponent - b.Exponent);
        if (k > 0)
            y = k < Bits ? y >> (int)k : 0;
        UInt128 c;
        long exponent = a.Exponent;
        if ((a.Sign ^ b.Sign) != 0)
        {
            c = x - y;
            ulong high = (ulong)(c >> 64);
            int zeros = high != 0 ? BitOperations.LeadingZeroCount(high) : HalfBits + BitOperations.LeadingZeroCount((ulong)c);
            if (zeros > 0)
            {
                c = k == OneShift ? (x << zeros) - (b.R << (zeros - 1)) : (x << zeros) - (y << zeros);
                exponent -= zeros;
                zeros = BitOperations.LeadingZeroCount((ulong)(c >> 64));
            }
            c <<= zeros;
            exponent -= zeros;
        }
        else
        {
            c = x + y;
            if (c < x)
            {
                c = ((UInt128)1 << 127) | (c >> 1);
                exponent++;
            }
        }
        return new PowDint(c, exponent, a.Sign);
    }

    // The sum from the high halves alone; only the high half of the result is meant to be read.
    internal static PowDint AddHigh(PowDint a, PowDint b)
    {
        if (a.High == 0)
            return b;
        if (b.High == 0)
            return a;
        int order = a.Exponent != b.Exponent ? a.Exponent.CompareTo(b.Exponent) : a.High.CompareTo(b.High);
        if (order == 0)
            return (a.Sign ^ b.Sign) != 0 ? Zero : a with { Exponent = a.Exponent + 1 };
        if (order < 0)
            (a, b) = (b, a);
        ulong x = a.High, y = b.High;
        if (a.Exponent > b.Exponent)
        {
            ulong k = (ulong)(a.Exponent - b.Exponent);
            y = k < HalfBits ? y >> (int)k : 0;
        }
        ulong c;
        long exponent = a.Exponent;
        if ((a.Sign ^ b.Sign) != 0)
        {
            c = x - y;
            int zeros = BitOperations.LeadingZeroCount(c);
            if (zeros > 0)
            {
                c = (x << zeros) - (y << zeros);
                exponent -= zeros;
                zeros = BitOperations.LeadingZeroCount(c);
            }
            c <<= zeros;
            exponent -= zeros;
        }
        else
        {
            c = x + y;
            if (c < x)
            {
                c = (1UL << 63) | (c >> 1);
                exponent++;
            }
        }
        return new PowDint(new UInt128(c, 0), exponent, a.Sign);
    }

    // Shifts the product r to a leading one; exponent is that of the factors.
    private static PowDint Normalize(UInt128 r, long exponent, ulong sign)
    {
        int top = (int)(r >> 127);
        return new PowDint(r << (1 - top), exponent + top, sign);
    }

    internal static PowDint Multiply(in PowDint a, in PowDint b)
    {
        UInt128 m1 = (UInt128)a.High * b.Low;
        UInt128 m2 = (UInt128)a.Low * b.High;
        UInt128 r = (UInt128)a.High * b.High;
        r += (m1 >> 64) + (m2 >> 64);
        return Normalize(r, a.Exponent + b.Exponent, a.Sign ^ b.Sign);
    }

    // a times the high half of b.
    internal static PowDint MultiplyByHigh(in PowDint a, in PowDint b)
    {
        UInt128 r = (UInt128)a.High * b.High;
        r += ((UInt128)a.Low * b.High) >> 64;
        return Normalize(r, a.Exponent + b.Exponent, a.Sign ^ b.Sign);
    }

    // The product of the two high halves.
    internal static PowDint MultiplyHigh(in PowDint a, in PowDint b) =>
        Normalize((UInt128)a.High * b.High, a.Exponent + b.Exponent, a.Sign ^ b.Sign);

    // a times the integer b.
    internal static PowDint Multiply(in PowDint a, long b)
    {
        if (b == 0)
            return Zero;
        ulong c = (ulong)Math.Abs(b);
        ulong sign = b < 0 ? a.Sign ^ 1 : a.Sign;
        long exponent = a.Exponent + 64;
        UInt128 r = (UInt128)a.High * c;
        ulong high = (ulong)(r >> 64);
        int m = high != 0 ? BitOperations.LeadingZeroCount(high) : HalfBits;
        r <<= m;
        exponent -= m;
        UInt128 l = (UInt128)a.Low * c;
        l = (l << (m - 1)) >> 63;
        r += l;
        if (r < l)
        {
            r = ((UInt128)1 << 127) | (r >> 1);
            exponent++;
        }
        return new PowDint(r, exponent, sign);
    }
}
