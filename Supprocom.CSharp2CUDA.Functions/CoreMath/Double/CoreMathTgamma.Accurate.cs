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

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathTgamma
{
    // UGG override: UGG7001
    // Why: these are the interval ends, the scales and the row width of the accurate phase of CORE-MATH's tgamma.
    private const int
        Above159 = 159, // start of the ninth interval
        Above127 = 127, // start of the eighth
        Above95 = 95, // start of the seventh
        Above63 = 63, // start of the sixth
        Above31 = 31, // start of the fifth
        Above25 = 25, // start of the fourth
        Above15 = 15, // start of the third
        Above7 = 7, // start of the second
        Power9 = 942, // scale of the ninth interval
        Power8 = 713, // scale of the eighth
        Power7 = 495, // scale of the seventh
        Power6 = 293, // scale of the sixth
        Power5 = 115, // scale of the fifth
        Power4 = 86, // scale of the fourth
        Power3 = 42, // scale of the third
        Power2 = 14, // scale of the second
        Power1 = 3, // scale of the first
        RescalePower = 500, // bits moved out of a large product
        Row = 3; // argument, result, correction

    // UGG override: UGG7001
    // Why: above this product, CORE-MATH's tgamma moves 2^500 into the exponent, and its splitting constant.
    private const double
        Rescale = 8.580997075163262e+155, // about 2^518
        Splitter = 201326592.0; // 1.5 * 2^27

    private static double Accurate(double x)
    {
        if (Math.Abs(x) < NearZeroBound)
        {
            return AccurateNear0(x);
        }

        var ix = Math.Floor(x);
        var d = 2 * (x - (ix + 0.5));
        Interval((int)ix, out var head, out var tail, out var jm, out var eoff);
        var fh = Series(d, head, tail, out var fl);
        if (jm > 0)
        {
            var wh = ProductBelow(x, jm, ref eoff, out var wl);
            var rh = 1.0 / wh;
            var rl = (Math.FusedMultiplyAdd(rh, -wh, 1.0) - wl * rh) * rh;
            fh = DoubleDouble.MultiplyFull(fh, fl, rh, rl, out fl);
        }
        else if (jm < 0)
        {
            var wh = ProductAbove(x, jm, out var wl);
            fh = DoubleDouble.MultiplyFull(fh, fl, wh, wl, out fl);
        }

        return Scaled(x, fh, fl, eoff);
    }

    // (fh + fl) * 2^eoff, rounded once also where the result is subnormal.
    private static double Scaled(double x, double fh, double fl, int eoff)
    {
        var eps = 1.8488927466117464e-31 * fh;
        var ub = fh + (fl + eps);
        var lb = fh + (fl - eps);
        var bits = BitConverter.DoubleToUInt64Bits(fh + fl);
        var exponent = (int)(bits >> 52) & ExponentMask;
        double result;
        if (exponent + eoff <= 0)
        {
            bits = unchecked(bits - ((ulong)(eoff + exponent - 1) << 52));
            bits &= 0xfffUL << 52;
            var sum = DoubleDouble.FastTwoSum(BitConverter.UInt64BitsToDouble(bits), fh, out var l);
            fl += l;
            var whole = BitConverter.DoubleToUInt64Bits(sum + fl);
            result = BitConverter.UInt64BitsToDouble(whole & ~(0x7ffUL << 52));
        }
        else
        {
            result = BitConverter.UInt64BitsToDouble(unchecked(bits + ((ulong)eoff << 52)));
        }

        return ub != lb ? Database(x, result) : result;
    }

    private static double AccurateNear0(double x)
    {
        var c = AccurateNearZeroTail;
        var x2 = x * x;
        var x4 = x2 * x2;
        var c0 = c[0] + x * c[1] + x2 * (c[2] + x * c[3]);
        var c4 = c[4] + x * c[5] + x2 * (c[6] + x * c[7]);
        c0 += x4 * c4;
        var cl = x * c0;
        var ch = DoubleDouble.PolynomialByDoubleOrdered(x, AccurateNearZeroHead, ref cl);
        var fh = 1.0 / x;
        var dh = Math.FusedMultiplyAdd(fh, -x, 1.0);
        var fl = dh * fh;
        var fll = Math.FusedMultiplyAdd(fl, -x, dh) * fh;
        fl = DoubleDouble.OrderedSum(fl, fll, ch, cl, out fll);
        fl = DoubleDouble.OrderedTwoSum(fl, fll, out fll);
        fh = DoubleDouble.FastTwoSum(fh, fl, out fl);
        fl = DoubleDouble.FastTwoSum(fl, fll, out fll);
        DoubleDouble.FastTwoSum(fh, 2 * fl, out var et);
        if (et == 0)
        {
            // fl ties: fll tells the side
            fl *= Math.CopySign(1, fl) * Math.CopySign(1, fll) > 0
                ? 1 + 8.881784197001252e-16
                : 1 - 8.881784197001252e-16;
        }

        return fh + fl;
    }

    // The polynomials for the unit interval of i, the number jm of factors of the recurrence that
    // lead from there to i, and the power of two eoff the polynomials are scaled down by.
    private static void Interval(
        int i, out ReadOnlySpan<double> head, out ReadOnlySpan<double> tail, out int jm, out int eoff)
    {
        if (i > Above159)
        {
            head = Head9;
            tail = Tail9;
            jm = 160 - i;
            eoff = Power9;
        }
        else if (i > Above127)
        {
            head = Head8;
            tail = Tail8;
            jm = 128 - i;
            eoff = Power8;
        }
        else if (i > Above95)
        {
            head = Head7;
            tail = Tail7;
            jm = 96 - i;
            eoff = Power7;
        }
        else if (i > Above63)
        {
            head = Head6;
            tail = Tail6;
            jm = 64 - i;
            eoff = Power6;
        }
        else if (i > Above31)
        {
            head = Head5;
            tail = Tail5;
            jm = 32 - i;
            eoff = Power5;
        }
        else
        {
            LowInterval(i, out head, out tail, out jm, out eoff);
        }
    }

    private static void LowInterval(
        int i, out ReadOnlySpan<double> head, out ReadOnlySpan<double> tail, out int jm, out int eoff)
    {
        if (i > Above25)
        {
            head = Head4;
            tail = Tail4;
            jm = 26 - i;
            eoff = Power4;
        }
        else if (i > Above15)
        {
            head = Head3;
            tail = Tail3;
            jm = 16 - i;
            eoff = Power3;
        }
        else if (i > Above7)
        {
            head = Head2;
            tail = Tail2;
            jm = 8 - i;
            eoff = Power2;
        }
        else
        {
            head = Head1;
            tail = Tail1;
            jm = 4 - i;
            eoff = Power1;
        }
    }

    // Multiplies (x0, x1, x2) by x: returns a short high part and leaves two lower parts.
    private static double ShortProduct(double x, ref double x1, ref double x2, double x0)
    {
        var z0 = x * x0;
        var z0l = Math.FusedMultiplyAdd(x, x0, -z0);
        var z1 = x * x1;
        var z2 = x * x2 + Math.FusedMultiplyAdd(x, x1, -z1);
        // 1.5 * 2^27: adding and subtracting it rounds to multiples of 2^-25
        var high = (z0 + Splitter) - Splitter;
        var e = z0 - high;
        e = DoubleDouble.FastTwoSum(e, z0l, out z0l);
        x1 = DoubleDouble.OrderedTwoSum(e, z1, out e);
        x2 = e + z0l + z2;
        return high;
    }

    // head are coefficients in double, taken in triple precision, tail (high, low) pairs.
    private static double Series(double d, ReadOnlySpan<double> head, ReadOnlySpan<double> tail, out double low)
    {
        double t0 = 1, t1 = 0, t2 = 0;
        var s0 = head[0];
        double s1 = 0, s2 = 0;
        foreach (ref readonly var coefficient in head[1..])
        {
            t0 = ShortProduct(d, ref t1, ref t2, t0);
            s0 += t0 * coefficient;
            var h = DoubleDouble.MultiplyDouble(coefficient, t1, t2, out var l);
            s1 = DoubleDouble.OrderedSum(s1, s2, h, l, out s2);
        }

        var fl = 0.0;
        var fh = DoubleDouble.PolynomialByDoubleOrdered(d, tail, ref fl);
        s1 = DoubleDouble.OrderedSum(s1, s2, fh, fl, out s2);
        s0 = DoubleDouble.FastTwoSum(s0, s1, out s1);
        s1 = DoubleDouble.FastTwoSum(s1, s2, out s2);
        low = s1;
        return s0;
    }

    // x (x+1) ... (x+jm-1), with large powers of two moved into eoff.
    private static double ProductBelow(double x, int jm, ref int eoff, out double low)
    {
        var xph = x;
        double xpl = 0;
        var wh = xph;
        double wl = 0;
        for (var j = jm - 1; j != 0; j--)
        {
            xph = DoubleDouble.OrderedTwoSum(xph, 1, out var l);
            xpl += l;
            xph = DoubleDouble.FastTwoSum(xph, xpl, out xpl);
            wh = DoubleDouble.MultiplyFull(xph, xpl, wh, wl, out wl);
            if (Math.Abs(wh) > Rescale)
            {
                wh *= 3.054936363499605e-151;
                wl *= 3.054936363499605e-151;
                eoff -= RescalePower;
            }
        }

        low = wl;
        return wh;
    }

    // (x-1) (x-2) ... (x+jm)
    private static double ProductAbove(double x, int jm, out double low)
    {
        var xph = x - 1;
        double xpl = 0;
        var wh = xph;
        double wl = 0;
        for (var j = -1 - jm; j != 0; j--)
        {
            xph = DoubleDouble.FastTwoSum(xph, -1, out var l);
            xpl += l;
            xph = DoubleDouble.FastTwoSum(xph, xpl, out xpl);
            wh = DoubleDouble.MultiplyFull(xph, xpl, wh, wl, out wl);
        }

        low = wl;
        return wh;
    }

    // Arguments too close to a rounding boundary, sorted: (argument, result, correction) per row.
    private static double Database(double x, double fallback)
    {
        var a = 0;
        var b = Exceptions.Length / Row - 1;
        while (a <= b)
        {
            var m = (a + b) / 2;
            var key = Exceptions[Row * m];
            if (key < x)
            {
                a = m + 1;
            }
            else if (key == x)
            {
                return Exceptions[Row * m + 1] + Exceptions[Row * m + 2];
            }
            else
            {
                b = m - 1;
            }
        }

        return fallback;
    }
}
