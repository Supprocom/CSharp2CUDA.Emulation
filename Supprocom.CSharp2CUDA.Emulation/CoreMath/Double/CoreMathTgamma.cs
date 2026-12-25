/* Correctly-rounded true gamma function for binary64 value.

Copyright (c) 2024 Alexei Sibidanov <sibid@uvic.ca>.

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
// Ported to C# from src/binary64/tgamma/tgamma.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

internal static partial class CoreMathTgamma
{
    // UGG override: UGG7001
    // Why: these are the range ends of CORE-MATH's tgamma, as bits of x without the sign.
    private const ulong
        InfinityShifted = 0x7ffUL << 53, // infinity
        ReciprocalBits = 0x71e0000000000000UL; // 2^-112

    // UGG override: UGG7001
    // Why: these are the bounds between the methods and the two-part constants of CORE-MATH's tgamma.
    private const double
        OverflowBound = 171.62437695630274, // from here Gamma overflows
        UnderflowBound = -184.0, // from here down Gamma rounds to zero
        ReflectionBound = -3, // below it, the reflection formula
        AsymptoticBound = 4, // above it, the Stirling series
        WideSeriesBound = 11.5, // above it, the shorter Stirling series
        NearZeroBound = 0.25, // below it, the series around zero
        PiHigh = 3.141592653589793, // pi
        PiLow = 1.2246467991473532e-16, // what PiHigh lacks of pi
        InverseLog2High = 1477.3197218702985, // 2^10/ln 2
        InverseLog2Low = 2.0843800310713378e-14; // what InverseLog2High lacks of it

    // UGG override: UGG7001
    // Why: these are the table steps of CORE-MATH's tgamma.
    private const int
        SubnormalBound = -170, // below this floor the result can be subnormal
        QuarterTurn = 64, // pi/2 in steps of pi/128
        ExponentMask = 0x7ff; // the 11 exponent bits

    internal static double Tgamma(double x)
    {
        var t = BitConverter.DoubleToUInt64Bits(x);
        var ax = t << 1;
        if (ax >= InfinityShifted)
        {
            if (ax == InfinityShifted)
            {
                // Gamma(-inf) is undefined
                return t >> 63 != 0 ? double.NaN : x;
            }

            return x + x;
        }

        if (Math.Abs(x) < NearZeroBound)
        {
            return Near0(x, ax);
        }

        if (x >= OverflowBound)
        {
            return double.PositiveInfinity;
        }

        var fx = Math.Floor(x);
        if (fx == x)
        {
            if (x < 0.0)
            {
                return double.NaN;
            }

            return Factorial((long)fx);
        }

        if (x <= UnderflowBound)
        {
            // +-0, with the sign of Gamma between the poles
            var sign = ((long)fx & 1) == 0 ? 2.2250738585072014e-308 : -2.2250738585072014e-308;
            return 2.2250738585072014e-308 * sign;
        }

        if (x < ReflectionBound)
        {
            return Reflection(x);
        }

        return x > AsymptoticBound ? Asymptotic(x) : Middle(x);
    }

    // |x| < 0.25
    private static double Near0(double x, ulong ax)
    {
        if (ax < ReciprocalBits)
        {
            // Gamma(x) rounds like 1/x
            var reciprocal = 1 / x;
            if (x == 0)
            {
                return reciprocal;
            }

            if (Math.FusedMultiplyAdd(reciprocal, x, -1.0) == 0)
            {
                reciprocal -= 0.5;
            }

            return reciprocal;
        }

        var c = NearZeroTail;
        var x2 = x * x;
        var x4 = x2 * x2;
        var x8 = x4 * x4;
        var c0 = c[0] + x * c[1] + x2 * (c[2] + x * c[3]);
        var c4 = c[4] + x * c[5] + x2 * (c[6] + x * c[7]);
        var c8 = c[8] + x * c[9] + x2 * (c[10] + x * c[11]);
        var c12 = c[12] + x * c[13] + x2 * (c[14] + x * c[15]);
        c0 += x4 * c4;
        c8 += x4 * c12;
        var cl = x * (c0 + x8 * c8);
        var ch = DoubleDouble.PolynomialByDoubleOrdered(x, NearZeroHead, ref cl);
        var fh = 1.0 / x;
        var fl = Math.FusedMultiplyAdd(fh, -x, 1.0) * fh;
        fh = DoubleDouble.FastSum(fh, fl, ch, cl, out fl);
        var eps = fh * (3.5e-19 + (x2 * x4) * 4e-15);
        var ub = fh + (fl + eps);
        var lb = fh + (fl - eps);
        return ub != lb ? Accurate(x) : ub;
    }

    // (k - 1)!
    private static double Factorial(long k)
    {
        var high = 1.0;
        var low = 0.0;
        for (var i = 1; i < k; i++)
        {
            high = DoubleDouble.MultiplyDouble(i, high, low, out low);
        }

        return high + low;
    }

    // Gamma(x) = pi / (sin(pi x) Gamma(1 - x))
    private static double Reflection(double x)
    {
        var lh = DoubleDouble.FastTwoSum(-x, 1, out var ll);
        lh = LogGamma(lh, ref ll);
        lh = Exponential(lh, ref ll, out var e);
        var ix = Math.Floor(x);
        var dx = x - ix;
        var ip = (int)ix;
        var sh = SinPi(dx, out var sl);
        lh = DoubleDouble.Multiply(sh, sl, lh, ll, out ll);
        var rcp = 1 / lh;
        var rh = rcp * PiHigh;
        var rl = rcp * (PiLow - ll * rh - Math.FusedMultiplyAdd(rh, lh, -PiHigh));
        if ((ip & 1) != 0)
        {
            rh = -rh;
            rl = -rl;
        }

        var eps = rh * (8.7e-21 - x * 1.46e-22);
        if (ip < SubnormalBound)
        {
            return Subnormal(x, rh, rl, eps, e);
        }

        var ub = rh + (rl + eps);
        var lb = rh + (rl - eps);
        return ub != lb ? Accurate(x) : DividedByPowerOfTwo(ub, e);
    }

    // (rh + rl) / 2^e where the result can be subnormal: it is rounded once.
    private static double Subnormal(double x, double rh, double rl, double eps, int e)
    {
        var bits = BitConverter.DoubleToUInt64Bits(rh);
        var exponent = (int)(bits >> 52) & ExponentMask;
        if (exponent - e > 0)
        {
            var upper = rh + (rl + eps);
            return upper != rh + (rl - eps) ? Accurate(x) : DividedByPowerOfTwo(upper, e);
        }

        bits = unchecked(bits + ((ulong)(e - exponent + 1) << 52));
        bits &= 0xfffUL << 52;
        rh = DoubleDouble.FastTwoSum(BitConverter.UInt64BitsToDouble(bits), rh, out var l);
        rl += l;
        var ub = rh + (rl + eps);
        var lb = rh + (rl - eps);
        if (ub != lb)
        {
            return Accurate(x);
        }

        return BitConverter.UInt64BitsToDouble(BitConverter.DoubleToUInt64Bits(ub) & ~(0x7ffUL << 52));
    }

    // value * 2^-e by the exponent field, for results in the normal range.
    private static double DividedByPowerOfTwo(double value, int e) =>
        BitConverter.UInt64BitsToDouble(unchecked(BitConverter.DoubleToUInt64Bits(value) - ((ulong)e << 52)));

    // x > 4, by Stirling's series.
    private static double Asymptotic(double x)
    {
        var ll = 0.0;
        var lh = LogGamma(x, ref ll);
        lh = Exponential(lh, ref ll, out var e);
        var eps = lh * (2e-21 + x * 1.84e-22);
        var ub = lh + (ll + eps);
        var lb = lh + (ll - eps);
        return ub != lb
            ? Accurate(x)
            : BitConverter.UInt64BitsToDouble(unchecked(BitConverter.DoubleToUInt64Bits(ub) + ((ulong)e << 52)));
    }

    // -3 <= x <= 4: a polynomial around 3.5 and the recurrence.
    private static double Middle(double x)
    {
        var c = MiddleTail;
        var i = Math.Round(x - 3.5, MidpointRounding.ToEven);
        var d = x - (i + 3.5);
        var d2 = d * d;
        var d4 = d2 * d2;
        var fl = d * ((c[10] + d * c[11]) + d2 * (c[12] + d * c[13])
            + d4 * ((c[14] + d * c[15]) + d2 * (c[16] + d * c[17])));
        var fh = DoubleDouble.PolynomialByDoubleOrdered(d, MiddleHead, ref fl);
        var jm = (int)Math.Abs(i);
        double wh = 1, wl = 0;
        var xph = x;
        double xpl = 0;
        if (jm != 0)
        {
            wh = xph;
            for (var j = jm - 1; j != 0; j--)
            {
                xph = DoubleDouble.OrderedTwoSum(xph, 1, out var l);
                xpl += l;
                wh = DoubleDouble.Multiply(xph, xpl, wh, wl, out wl);
            }
        }

        var rh = 1.0 / wh;
        var rl = (Math.FusedMultiplyAdd(rh, -wh, 1.0) - wl * rh) * rh;
        fh = DoubleDouble.Multiply(rh, rl, fh, fl, out fl);
        var eps = fh * 1e-21;
        var ub = fh + (fl + eps);
        var lb = fh + (fl - eps);
        return ub != lb ? Accurate(x) : ub;
    }

    // sin(pi x) for 0 <= x < 1, from a table at multiples of pi/128.
    private static double SinPi(double x, out double low)
    {
        x -= 0.5;
        x = Math.Abs(x);
        x *= 128;
        var ix = Math.Round(x, MidpointRounding.ToEven);
        var d = ix - x;
        var d2 = d * d;
        var ky = (int)ix;
        var kx = QuarterTurn - ky;
        var sh = SineTable[2 * kx + 1];
        var sl = SineTable[2 * kx];
        var ch = SineTable[2 * ky + 1];
        var cl = SineTable[2 * ky];
        var c = CosineSeries;
        var s = SineSeries;
        var p = d2 * (c[1] + d2 * (c[2] + d2 * c[3]));
        var q = d2 * (s[1] + d2 * (s[2] + d2 * s[3]));
        var qh = DoubleDouble.FastTwoSum(s[0], q, out var ql);
        ql += 9.567540887362087e-19;
        ch = DoubleDouble.Multiply(qh, ql, ch, cl, out cl);
        var th = DoubleDouble.FastTwoSum(c[0], p, out var tl);
        tl += -1.912015617779642e-20;
        th = DoubleDouble.MultiplyDouble(d, th, tl, out tl);
        var ph = DoubleDouble.Multiply(th, tl, sh, sl, out var pl);
        ch = DoubleDouble.FastSum(ch, cl, ph, pl, out cl);
        ch = DoubleDouble.MultiplyDouble(d, ch, cl, out cl);
        return DoubleDouble.FastSum(sh, sl, ch, cl, out low);
    }

    // exp(x + low) as a double-double times 2^e.
    private static double Exponential(double x, ref double low, out int e)
    {
        var xh = DoubleDouble.Multiply(x, low, InverseLog2High, InverseLog2Low, out var xl);
        var ix = Math.Round(xh, MidpointRounding.ToEven);
        xh = DoubleDouble.FastTwoSum(xh - ix, xl, out xl);
        var k = (int)ix;
        var i0 = (k >> 5) & 31;
        var i1 = k & 31;
        e = k >> 10;
        var rh = DoubleDouble.Multiply(E0[2 * i0 + 1], E0[2 * i0], E1[2 * i1 + 1], E1[2 * i1], out var rl);
        var fl = xh * DoubleDouble.PolynomialOfHighParts(xh, ExpTail);
        var fh = DoubleDouble.PolynomialFast(xh, xl, ExpHead, ref fl);
        fh = DoubleDouble.Multiply(xh, xl, fh, fl, out fl);
        fh = DoubleDouble.FastTwoSum(1, fh, out var el);
        fl += el;
        rh = DoubleDouble.Multiply(rh, rl, fh, fl, out rl);
        low = rl;
        return rh;
    }

    // ln Gamma(x + low) by Stirling's series, for x >= 4.
    private static double LogGamma(double x, ref double low)
    {
        var zh = 1.0 / x;
        var dz = low * zh;
        var zl = (Math.FusedMultiplyAdd(zh, -x, 1.0) - dz) * zh;
        var lh = CoreMathGammaLog.Log(x, out var ll);
        ll += dz;
        lh = DoubleDouble.Multiply(x - 0.5, low, lh - 1, ll, out ll);
        var z2h = DoubleDouble.Multiply(zh, zl, zh, zl, out var z2l);
        var x2 = z2h * z2h;
        double fh, fl;
        if (x > WideSeriesBound)
        {
            var c = ShortStirlingTail;
            lh = DoubleDouble.FastSum(lh, ll, ShortStirlingLead[0], ShortStirlingLead[1], out ll);
            var q0 = c[0] + z2h * c[2];
            var q2 = c[4] + z2h * c[6];
            var q4 = c[8] + z2h * c[10];
            fl = z2h * (q0 + x2 * (q2 + x2 * q4));
            fh = DoubleDouble.PolynomialFast(z2h, z2l, ShortStirlingHead, ref fl);
        }
        else
        {
            var c = LongStirlingTail;
            lh = DoubleDouble.FastSum(lh, ll, LongStirlingLead[0], LongStirlingLead[1], out ll);
            var x4 = x2 * x2;
            var q0 = c[0] + z2h * c[2];
            var q2 = c[4] + z2h * c[6];
            var q4 = c[8] + z2h * c[10];
            var q6 = c[12] + z2h * c[14];
            var q8 = c[16] + z2h * c[18];
            q4 += x2 * (q6 + x2 * q8);
            q0 += x2 * q2;
            q0 += x4 * q4;
            fl = z2h * q0;
            fh = DoubleDouble.PolynomialFast(z2h, z2l, LongStirlingHead, ref fl);
        }

        fh = DoubleDouble.Multiply(zh, zl, fh, fl, out fl);
        return DoubleDouble.FastSum(lh, ll, fh, fl, out low);
    }
}
