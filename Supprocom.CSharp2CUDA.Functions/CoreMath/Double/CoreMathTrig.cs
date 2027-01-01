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
// ported to C# from src/binary64/sin/sin.c at commit 441f0ee: the argument reductions.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// What the first passes of sin, cos and sincos share: the reduction of the argument modulo 2*pi. The one to
// 128 bits is for Turns.
internal static partial class CoreMathTrig
{
    // UGG override: UGG7001
    // Why: these are the field widths and table steps of CORE-MATH's sin, cos and sincos.
    private const int
        ExponentMask = 0x7ff, // the 11 exponent bits
        RowLength = 4; // numbers in a row of U1 and U2

    // UGG override: UGG7001
    // Why: this is the mantissa mask of a double, as CORE-MATH's reductions use it.
    private const ulong
        MantissaMask = 0xfffffffffffffUL; // the 52 stored mantissa bits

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
}
