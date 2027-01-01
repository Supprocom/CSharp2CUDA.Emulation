/* Correctly-rounded sine function for binary64 value.

Copyright (c) 2026 Paul Zimmermann and Alexei Sibidanov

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
// Ported to C# from src/binary64/sin/sin.c at commit 441f0ee.

using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// What sin, cos and sincos share: the reduction of the argument modulo 2*pi and the accurate phase in
// 128-bit fixed point.
internal static partial class CoreMathTrig
{
    // UGG override: UGG7001
    // Why: these are the field widths and table steps of CORE-MATH's sin, cos and sincos.
    private const int
        ExponentMask = 0x7ff, // the 11 exponent bits
        QuarterTurn = 32, // table index of pi/2 in steps of pi/2^6
        RowLength = 4; // numbers in a row of U1 and U2

    // UGG override: UGG7001
    // Why: these are the mantissa mask and the window of CORE-MATH's cos exceptions.
    private const ulong
        MantissaMask = 0xfffffffffffffUL, // the 52 stored mantissa bits
        ExceptionWindow = 3; // low words that need the exception list

    // -pi/2^13 as a high and a low part.
    private const double Pih = -0.00019174759848570515;
    // UGG override: UGG7001
    // Why: this is the low part of -pi/2^13 in CORE-MATH's sin and cos argument reduction; with another value, the result is no longer correctly rounded.
    private const double Pil = -7.474650873702107e-21;

    // 0x1.45f306dc9c883p+12 approximates 2^13/pi.
    private const double InvPi = 5215.189175235227;

    internal static int BiasedExponent(ulong bits) => (int)(bits >> 52) & ExponentMask;

    // Word i of 1/(2 pi), the word i weighing 2^(-64 i); zero past the end of the table.
    internal static ulong InverseTwoPiWord(int i) => i < TwoOverPi.Length ? TwoOverPi[i] : 0;

    internal static ReadOnlySpan<double> U1Row(int index) => U1.Slice(index * RowLength, RowLength);

    internal static ReadOnlySpan<double> U2Row(int index) => U2.Slice(index * RowLength, RowLength);

    // For 2^-27 <= x < 2^31: the reduced argument r, with x = j*pi/2^13 + r (up to the sign of pih).
    internal static double ReduceModerate(double x, out long j)
    {
        var k = Math.Round(InvPi * x, MidpointRounding.ToEven);
        var rh = Math.FusedMultiplyAdd(k, Pih, x);
        var rl = k * Pil;
        j = (long)k;
        return rh + rl;
    }

    // For x >= 2^31: returns j = floor(x/(2pi) * 2^15) mod 2^15 and r with |r| <= 2^-16.
    internal static ulong ReduceLarge(out double r, double x)
    {
        var t = BitConverter.DoubleToUInt64Bits(x);
        var e = BiasedExponent(t);
        var m = (1UL << 52) | (t & MantissaMask);
        // TwoOverPi[j] stands for TwoOverPi[j]/2^(64*j). To get a non-zero fractional value
        // we need e-1075-64*j < 0.
        var i = (e - 1011) >> 6;
        var f = (e - 1011) & 0x3f;
        ulong v0, v1;
        if (f == 0)
        {
            v0 = TwoOverPi[i];
            v1 = TwoOverPi[i + 1];
        }
        else
        {
            v0 = (TwoOverPi[i] << f) | (TwoOverPi[i + 1] >> (64 - f));
            v1 = (TwoOverPi[i + 1] << f) | (TwoOverPi[i + 2] >> (64 - f));
        }

        var u = new UInt128(v0, v1);
        u = (UInt128)m * u;
        var magic = ((UInt128)1 << 112) + ((UInt128)129 << 52);
        u += magic;
        double bits = (ulong)((u << 15) >> 75);
        r = bits * 3.3881317890172014e-21 - 1.52587890625e-05;
        return (ulong)(u >> 113);
    }

    // x/(2pi) mod 1 = k/2^13 + r/2^128 (negated r if neg) with |r/2^128| <= 2^-14.
    private static ulong ReduceLargeAccurate(out UInt128 r, out bool neg, double x)
    {
        var t = BitConverter.DoubleToUInt64Bits(x);
        var e = BiasedExponent(t);
        var m = (1UL << 52) | (t & MantissaMask);
        var i = -1 + ((e - 947) >> 6);
        var f = (e - 1011) & 0x3f;
        var v0 = (i >= 0) ? TwoOverPi[i] : 0;
        var v1 = TwoOverPi[i + 1];
        var v2 = TwoOverPi[i + 2];
        if (f != 0)
        {
            v0 = (v0 << f) | (v1 >> (64 - f));
            v1 = (v1 << f) | (v2 >> (64 - f));
            v2 = (v2 << f) | (TwoOverPi[i + 3] >> (64 - f));
        }

        // m*v0 contributes to the weights 2^-1 to 2^-64 of the fractional part of x/(2pi),
        // m*v1 to 2^-12 to 2^-128, m*v2 to 2^-76 to 2^-192; what follows is below 2^-139.
        var u = new UInt128(v0, v1);
        u = (UInt128)m * u;
        var v = (UInt128)m * (UInt128)v2;
        u += v >> 64;
        var k = (ulong)(u >> (128 - 13));
        var mask = new UInt128(0x7ffffffffffffUL, 0xffffffffffffffffUL);
        u &= mask;
        neg = (int)(u >> 114) != 0;
        if (neg)
        {
            k = (k + 1) & ((1UL << 13) - 1);
            u = mask + 1 - u;
        }

        r = u;
        return k;
    }

    // Element index of a table of 128-bit numbers stored as pairs (low half, high half).
    private static UInt128 Wide(ReadOnlySpan<ulong> table, int index) =>
        new(table[2 * index + 1], table[2 * index]);

    // The high half of the 256-bit product, without the product of the two low halves.
    private static UInt128 MulHigh(UInt128 a, UInt128 b)
    {
        var ah = (ulong)(a >> 64);
        var al = (ulong)a;
        var bh = (ulong)(b >> 64);
        var bl = (ulong)b;
        var ahbh = (UInt128)ah * bh;
        var ahbl = (UInt128)ah * bl;
        var albh = (UInt128)al * bh;
        return ahbh + (ahbl >> 64) + (albh >> 64);
    }

    // sin(2 pi u/2^128) in fixed point; a product of two such numbers is floor(a*b/2^128).
    private static UInt128 SinSeries(UInt128 u, UInt128 u2, ulong u2h, UInt128 u4)
    {
        var sh = Wide(SinPoly, 2) - Wide(SinPoly, 3) * u2h;
        sh = MulHigh(sh, u4);
        var s = MulHigh(Wide(SinPoly, 1), u2);
        s = Wide(SinPoly, 0) - s;
        s += sh;
        return MulHigh(s, u);
    }

    private static UInt128 CosSeries(UInt128 u2, ulong u2h, UInt128 u4)
    {
        var sh = Wide(CosPoly, 3) - u2h * Wide(CosPoly, 4);
        sh = Wide(CosPoly, 2) - MulHigh(sh, u2);
        var s = MulHigh(Wide(CosPoly, 1), u2);
        s = Wide(CosPoly, 0) - s;
        return s + MulHigh(sh, u4);
    }

    // The double nearest to (-1)^s * r/2^128; hard cases are settled by the callers.
    private static double ToDouble(UInt128 r, int s)
    {
        // r >> 64 is never zero here: no double is closer than 2^-60.888 to a multiple of pi/2.
        var sh = BitOperations.LeadingZeroCount((ulong)(r >> 64));
        var h = (ulong)(r >> (75 - sh));
        var rbit = (int)(r >> (74 - sh)) & 1;
        var v = BitConverter.UInt64BitsToDouble(
            BitConverter.DoubleToUInt64Bits(s == 0 ? 1.1102230246251565e-16 : -1.1102230246251565e-16)
            - ((ulong)sh << 52));
        var a = h * v;
        var b = (rbit == 0 ? 0.375 : 0.75) * v;
        return a + b;
    }

    // k = 2^12*s + 2^6*i1 + i2: sine and cosine of pi*i1/2^6 + pi*i2/2^12, combined from the tables.
    private static void Combine(ulong k, out int i1, out UInt128 sine, out UInt128 cosine)
    {
        i1 = (int)(k >> 6) & 0x3f;
        var i2 = (int)k & 0x3f;
        var s1 = (i1 <= QuarterTurn) ? Wide(S1, i1) : Wide(S1, 2 * QuarterTurn - i1);
        var c1 = (i1 <= QuarterTurn) ? Wide(S1, QuarterTurn - i1) : Wide(S1, i1 - QuarterTurn);
        sine = MulHigh(s1, Wide(C2, i2));
        var t = MulHigh(c1, Wide(S2, i2));
        sine = (i1 < QuarterTurn) ? sine + t : sine - t;
        cosine = MulHigh(c1, Wide(C2, i2));
        t = MulHigh(s1, Wide(S2, i2));
        cosine = (i1 < QuarterTurn) ? cosine - t : cosine + t;
    }

    // The accurate phase of the sine.
    internal static double SinAccurate(double x)
    {
        var k = ReduceLargeAccurate(out var r, out var neg, x);
        r <<= 3;
        var u2 = MulHigh(r, r);
        var u4 = MulHigh(u2, u2);
        var u2h = (ulong)(u2 >> 64);
        var sbit = (x > 0) ? 0 : 1;
        sbit ^= (int)(k >> 12);
        Combine(k, out var i1, out var s1u, out var c1u);
        var sr = SinSeries(r, u2, u2h, u4);
        var cr = CosSeries(u2, u2h, u4);
        s1u = MulHigh(s1u, cr);
        c1u = MulHigh(c1u, sr);
        // s1u stands for sin(z)*cos(r) >= 0, c1u for cos(z)*sin(r); cos(z) > 0 for i1 < QuarterTurn.
        if ((i1 < QuarterTurn) != neg)
        {
            s1u += c1u;
        }
        else if (s1u < c1u)
        {
            s1u = c1u - s1u;
            sbit ^= 1;
        }
        else
        {
            s1u -= c1u;
        }

        return ToDouble(s1u, sbit);
    }

    // The accurate phase of the cosine.
    internal static double CosAccurate(double x)
    {
        var k = ReduceLargeAccurate(out var r, out var neg, x);
        r <<= 3;
        var u2 = MulHigh(r, r);
        var u4 = MulHigh(u2, u2);
        var u2h = (ulong)(u2 >> 64);
        var sbit = (int)(k >> 12) & 1;
        Combine(k, out var i1, out var s1u, out var c1u);
        var sr = SinSeries(r, u2, u2h, u4);
        var cr = CosSeries(u2, u2h, u4);
        c1u = MulHigh(c1u, cr);
        s1u = MulHigh(s1u, sr);
        if ((i1 >= QuarterTurn) != neg)
        {
            c1u += s1u;
        }
        else if (c1u <= s1u)
        {
            c1u = s1u - c1u;
            sbit ^= 1;
        }
        else
        {
            c1u -= s1u;
        }

        var result = ToDouble(c1u, sbit ^ (i1 >= QuarterTurn ? 1 : 0));
        var d = unchecked((ulong)c1u + 5);
        return d <= ExceptionWindow ? Exceptions(x, result) : result;
    }

    // Arguments whose cosine has too many equal bits after the round bit for the accurate phase.
    private static double Exceptions(double x, double result)
    {
        // UGG override: UGG7001
        // Why: these are CORE-MATH's exact cosine exception values for arguments whose accurate phase has too many equal bits after the round bit.
        return Math.Abs(x) switch
        {
            1.788139343261721e-07 => 0.999999999999984 + 1.5323198707391886e-43,
            3.5762786865234566e-07 => 0.999999999999936 + 9.80684717273083e-42,
            7.152557373047027e-07 => 0.9999999999997442 + 6.276382190547788e-40,
            1.0728836059570827e-06 => 0.9999999999994245 + 7.14919158892095e-39,
            _ => result,
        };
    }
}
