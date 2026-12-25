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
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

// CORE-MATH's dint64_t: (-1)^Sign * Mantissa/2^127 * 2^Exponent. The mantissa's top bit is set
// unless the value is zero. Used by the accurate phase of tan.
[StructLayout(LayoutKind.Auto)]
internal readonly partial record struct CoreMathDint(UInt128 Mantissa, long Exponent, ulong Sign)
{
    // UGG override: UGG7001
    // Why: these are the width and field values of CORE-MATH's 128-bit numbers.
    private const int
        TwoWords = 128, // bits of the mantissa
        ExponentMask = 0x7ff, // the 11 exponent bits of a double
        OneApart = 1; // exponent difference at which b keeps one bit more

    internal ulong High => (ulong)(Mantissa >> 64);

    internal ulong Low => (ulong)Mantissa;

    internal CoreMathDint Negated() => this with { Sign = 1 - Sign };

    // A positive normal double, exactly.
    internal static CoreMathDint FromDouble(double x)
    {
        var bits = BitConverter.DoubleToUInt64Bits(x);
        var high = (bits << 11) | (1UL << 63);
        return new CoreMathDint(new UInt128(high, 0), (long)(bits >> 52) - 0x3fe, 0);
    }

    internal static CoreMathDint Add(in CoreMathDint first, in CoreMathDint second)
    {
        if (first.Mantissa == 0)
        {
            return second;
        }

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

        var k = (ulong)(a.Exponent - b.Exponent);
        var shifted = b.Mantissa;
        if (k > 0)
        {
            shifted = (k < TwoWords) ? shifted >> (int)k : 0;
        }

        return (a.Sign ^ b.Sign) != 0 ? Difference(a, b.Mantissa, shifted, k) : Sum(a, shifted);
    }

    // |a| - |b|, where shifted is b at a's exponent.
    private static CoreMathDint Difference(in CoreMathDint a, UInt128 b, UInt128 shifted, ulong k)
    {
        var c = a.Mantissa - shifted;
        var high = (ulong)(c >> 64);
        var zeros = high != 0
            ? BitOperations.LeadingZeroCount(high)
            : 64 + BitOperations.LeadingZeroCount((ulong)c);
        var exponent = a.Exponent;
        if (zeros > 0)
        {
            c = k == OneApart ? (a.Mantissa << zeros) - (b << (zeros - 1)) : (a.Mantissa << zeros) - (shifted << zeros);
            exponent -= zeros;
            zeros = BitOperations.LeadingZeroCount((ulong)(c >> 64));
        }

        c <<= zeros;
        exponent -= zeros;
        return new CoreMathDint(c, exponent, a.Sign);
    }

    private static CoreMathDint Sum(in CoreMathDint a, UInt128 shifted)
    {
        var c = a.Mantissa + shifted;
        var exponent = a.Exponent;
        if (c < a.Mantissa)
        {
            c = ((UInt128)1 << 127) | (c >> 1);
            exponent++;
        }

        return new CoreMathDint(c, exponent, a.Sign);
    }

    private static int CompareMagnitudes(in CoreMathDint a, in CoreMathDint b)
    {
        if (a.High == 0)
        {
            return b.High == 0 ? 0 : -1;
        }

        if (b.High == 0)
        {
            return 1;
        }

        var order = a.Exponent.CompareTo(b.Exponent);
        return order != 0 ? order : a.Mantissa.CompareTo(b.Mantissa);
    }

    // a * b without the product of the two low words.
    internal static CoreMathDint Multiply(in CoreMathDint a, in CoreMathDint b)
    {
        UInt128 bh = b.High, bl = b.Low;
        var m1 = a.High * bl;
        var m2 = a.Low * bh;
        var r = a.High * bh;
        r += (m1 >> 64) + (m2 >> 64);
        return Normalized(r, a, b);
    }

    // a * b for a b whose low word is zero.
    internal static CoreMathDint MultiplyShort(in CoreMathDint a, in CoreMathDint b)
    {
        UInt128 bh = b.High;
        var high = a.High * bh;
        var low = a.Low * bh;
        high += low >> 64;
        return Normalized(high, a, b);
    }

    private static CoreMathDint Normalized(UInt128 product, in CoreMathDint a, in CoreMathDint b)
    {
        var top = (int)(product >> 127);
        product <<= 1 - top;
        return new CoreMathDint(product, a.Exponent + b.Exponent + top - 1, a.Sign ^ b.Sign);
    }

    // 1/a: a table value refined by Newton's iteration.
    private static CoreMathDint Invert(in CoreMathDint a)
    {
        var h = a.High;
        var t = Reciprocals[(int)(h >> 55) & 0xff];
        var one = (UInt128)1 << 127;
        var e = one - (UInt128)h * t;
        e = (UInt128)t * (ulong)(e >> 55);
        t += (ulong)(e >> 72);
        e = one - (UInt128)h * t;
        e = (UInt128)t * (ulong)(e >> 47);
        t += (ulong)(e >> 80);
        e = one - (UInt128)h * t;
        e = (UInt128)t * (ulong)(e >> 31);
        t += (ulong)(e >> 96);
        var r = new CoreMathDint(new UInt128(t, 0), 1 - a.Exponent, 1);
        var q = MultiplyShort(a, r);
        r = r with { Sign = 0 };
        q = Add(One, q);
        q = Multiply(r, q);
        return Add(r, q);
    }

    // b / a
    internal static CoreMathDint Divide(in CoreMathDint b, in CoreMathDint a) => Multiply(Invert(a), b);

    // The nearest double, for magnitudes in the normal range.
    internal double ToDouble()
    {
        var high = High;
        var r = BitConverter.UInt64BitsToDouble((high >> 11) | (0x3ffUL << 52) | (Sign << 63));
        var rd = 0.0;
        if (((high >> 10) & 1) != 0)
        {
            rd += 1.1102230246251565e-16;
        }

        if ((high & 0x3ff) != 0 || Low != 0)
        {
            rd += 5.551115123125783e-17;
        }

        if (Sign != 0)
        {
            rd = -rd;
        }

        r += rd;
        return r * BitConverter.UInt64BitsToDouble((ulong)((Exponent + 1022) & ExponentMask) << 52);
    }
}
