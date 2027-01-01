/* Correctly rounded logarithm of binary64 values.

Copyright (c) 2022-2026 INRIA and CERN.
Authors: Paul Zimmermann and Tom Hubrecht.

Copyright (c) 2022 CERN.
Author: Tom Hubrecht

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
// ported to C# from src/binary64/log/log.c at commit 441f0ee.
// ported to C# from src/binary64/log/dint.h at commit 441f0ee.

using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// CORE-MATH's dint64_t as log and log10 use it: (-1)^Sign * Mantissa / 2^127 * 2^Exponent.
[StructLayout(LayoutKind.Auto)]
internal readonly record struct Dint64(UInt128 Mantissa, long Exponent, ulong Sign)
{
    // UGG override: UGG7001
    // Why: these are the field widths of CORE-MATH's dint64_t and of a double; with other values, the arithmetic is wrong.
    private const int
        MantissaBits = 128, // the bits of the mantissa
        ExponentFieldMask = 0x7ff, // the eleven exponent bits of a double
        SpareBits = 11; // the bits above a double's 53-bit mantissa in 64

    // The entry i of a table of (hi, lo, ex, sgn).
    internal static Dint64 Read(ReadOnlySpan<ulong> table, int i) =>
        new(new UInt128(table[4 * i], table[(4 * i) + 1]), (long)table[(4 * i) + 2], table[(4 * i) + 3]);

    internal Dint64 Negate() => this with { Sign = Sign ^ 1 };

    // Times 2^power.
    internal Dint64 Scale(long power) => this with { Exponent = Exponent + power };

    private int CompareMagnitude(in Dint64 b) =>
        Exponent != b.Exponent ? Exponent.CompareTo(b.Exponent) : Mantissa.CompareTo(b.Mantissa);

    internal static Dint64 Add(Dint64 a, Dint64 b)
    {
        if (a.Mantissa == 0)
            return b;
        if (b.Mantissa == 0)
            return a;
        int order = a.CompareMagnitude(b);
        if (order == 0)
            return (a.Sign ^ b.Sign) != 0 ? default : a with { Exponent = a.Exponent + 1 };
        if (order < 0)
            (a, b) = (b, a);
        UInt128 x = a.Mantissa, y = b.Mantissa;
        long exponent = a.Exponent;
        if (a.Exponent > b.Exponent)
        {
            long shift = a.Exponent - b.Exponent;
            if (shift <= MantissaBits)
                y += 1 & (y >> (int)(shift - 1));
            y = shift < MantissaBits ? y >> (int)shift : 0;
        }
        UInt128 c;
        if ((a.Sign ^ b.Sign) != 0)
        {
            c = x - y;
        }
        else
        {
            c = x + y;
            if (c < x)
            {
                c += c & 1;
                c = ((UInt128)1 << 127) | (c >> 1);
                exponent++;
            }
        }
        ulong high = (ulong)(c >> 64), low = (ulong)c;
        long zeros = high != 0 ? BitOperations.LeadingZeroCount(high) : 64 + (low != 0 ? BitOperations.LeadingZeroCount(low) : a.Exponent);
        return new Dint64(c << (int)zeros, exponent - zeros, a.Sign);
    }

    internal static Dint64 Multiply(in Dint64 a, in Dint64 b)
    {
        ulong ah = (ulong)(a.Mantissa >> 64), al = (ulong)a.Mantissa, bh = (ulong)(b.Mantissa >> 64), bl = (ulong)b.Mantissa;
        UInt128 t = (UInt128)ah * bh;
        UInt128 m1 = (UInt128)ah * bl;
        UInt128 m2 = (UInt128)al * bh;
        UInt128 m = m1 + m2;
        t += new UInt128(m < m1 ? 1UL : 0UL, 0);
        t += (ulong)(m >> 64);
        int ex = (ulong)(t >> 127) == 0 ? 1 : 0;
        t <<= ex;
        t += (ulong)m >> 63;
        return new Dint64(t, a.Exponent + b.Exponent - ex + 1, a.Sign ^ b.Sign);
    }

    // The product with the integer b.
    internal static Dint64 Multiply(long b, in Dint64 a)
    {
        if (b == 0)
            return default;
        ulong c = (ulong)Math.Abs(b);
        ulong sign = b < 0 ? (a.Sign == 0 ? 1UL : 0UL) : a.Sign;
        UInt128 t = (UInt128)(ulong)(a.Mantissa >> 64) * c;
        ulong high = (ulong)(t >> 64);
        int m = high != 0 ? BitOperations.LeadingZeroCount(high) : 64;
        t <<= m;
        UInt128 l = (UInt128)(ulong)a.Mantissa * c;
        l = (l << (m - 1)) >> 63;
        UInt128 sum = l + t;
        if (sum < l)
        {
            sum += sum & 1;
            sum = ((UInt128)1 << 127) | (sum >> 1);
            m--;
        }
        return new Dint64(sum, a.Exponent + 64 - m, sign);
    }

    // A double other than zero.
    internal static Dint64 FromDouble(double b)
    {
        ulong u = B64.Bits(b);
        long e = (long)((u >> 52) & ExponentFieldMask);
        ulong m = (u & (~0UL >> 12)) + (e != 0 ? 1UL << 52 : 0);
        e -= 0x3ff;
        int t = BitOperations.LeadingZeroCount(m);
        return new Dint64(new UInt128(m << t, 0), e - (t > SpareBits ? t - 12 : 0), b < 0.0 ? 1UL : 0UL);
    }

    // Rounded to nearest, for results in the normal range.
    internal double ToDouble()
    {
        ulong high = (ulong)(Mantissa >> 64);
        double rd = 5.551115123125783e-17;
        if (((high >> 10) & 0x1) != 0)
            rd += 1.1102230246251565e-16;
        double r = B64.Value((high >> 11) | (0x3fful << 52) | (Sign << 63));
        r += Sign == 0 ? rd : -rd;
        return r * B64.Value((ulong)((Exponent + 1023) & ExponentFieldMask) << 52);
    }
}
