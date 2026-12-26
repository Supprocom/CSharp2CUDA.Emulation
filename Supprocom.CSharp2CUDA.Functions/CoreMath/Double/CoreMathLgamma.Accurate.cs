/* Correctly-rounded natural logarithm of the gamma function for binary64 value.

Copyright (c) 2025 Alexei Sibidanov <sibid@uvic.ca>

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
// Ported to C# from src/binary64/lgamma/lgamma.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathLgamma
{
    // UGG override: UGG7001
    // Why: these are the bounds between the methods of the accurate phase of CORE-MATH's lgamma.
    private const double
        TinyBound = 7.888609052210118e-31, // 2^-100
        SeriesAroundZeroBound = 0.25, // below it, one series around zero
        Window = 0.25, // half width of the intervals around 0.5, 1, ... 3.5
        NearZeroLimit = 0.375, // results this small may lie next to a zero
        ProductBound = 1.329227995784916e+36, // 2^120
        ShortSeriesBound = 48, // from here the short series in 1/x
        MiddleSeriesBound = 14.5, // from here the middle one
        ReflectDirectBound = -0.5; // above it, the sine's argument is -x itself

    // UGG override: UGG7001
    // Why: these are the row width, the exponent and the rounding window of the accurate phase of CORE-MATH's lgamma.
    private const int
        Row = 3, // numbers in a row of the exception list and the log tables
        WholeExponent = 0x3ff + 51, // above this biased exponent, x - 0.5 is no longer exact
        BoundaryWindow = 2; // low bits this near to a boundary count as too close

    // ln|Gamma(x)| as fh + fl, rounded.
    private static double Accurate(double sx)
    {
        var x = Math.Abs(sx);
        double fh, fl, fll;
        if (x < TinyBound)
        {
            fh = LogAccurate(x, out var ll, out var lll);
            fh = -fh;
            fl = -ll;
            fll = -lll;
            fh = DoubleDouble.FastTwoSum(fh, fl, out fl);
            fl = DoubleDouble.FastTwoSum(fl, fll, out fll);
            NudgeOffTie(fh, ref fl, fll);
        }
        else if (x < SeriesAroundZeroBound)
        {
            fh = AroundZero(sx, x, out fl, out fll);
        }
        else
        {
            fh = AroundHalfIntegers(sx, x, out fl, out fll);
            if (sx < 0)
            {
                ReflectAccurate(sx, ref fh, ref fl, ref fll);
            }

            Settle(ref fh, ref fl, ref fll);
        }

        if (Math.Abs(fh) < NearZeroLimit)
        {
            NearZeros(sx, ref fh, ref fl);
        }

        var t = BitConverter.DoubleToUInt64Bits(fl);
        var ft = (uint)(unchecked(t + 2) & (~0UL >> 12));
        return ft <= BoundaryWindow ? Database(sx, fh + fl) : fh + fl;
    }

    private static double AroundZero(double sx, double x, out double fl, out double fll)
    {
        fl = 0;
        var fh = DoubleDouble.PolynomialByDouble(sx, ZeroSeries, ref fl);
        fh = DoubleDouble.MultiplyDouble(sx, fh, fl, out fl);
        var lh = LogAccurate(x, out var ll, out var lll);
        fh = DoubleDouble.OrderedSum(fh, fl, -ll, -lll, out fl);
        fh = DoubleDouble.OrderedTwoSum(-lh, fh, out fll);
        fl = DoubleDouble.OrderedTwoSum(fll, fl, out fll);
        NudgeOffTie(fh, ref fl, fll);
        return fh;
    }

    // Where fh + fl ties, fll tells the side.
    private static void NudgeOffTie(double fh, ref double fl, double fll)
    {
        DoubleDouble.FastTwoSum(fh, 2 * fl, out var e);
        if (e == 0)
        {
            fl *= 1 + Math.CopySign(2.220446049250313e-16, fl) * Math.CopySign(1, fll);
        }
    }

    // Renormalizes the three parts and steps fl off a tie.
    private static void Settle(ref double fh, ref double fl, ref double fll)
    {
        fh = DoubleDouble.FastTwoSum(fh, fl, out fl);
        fl = DoubleDouble.FastTwoSum(fl, fll, out fll);
        fh = DoubleDouble.FastTwoSum(fh, fl, out fl);
        fl = DoubleDouble.FastTwoSum(fl, fll, out fll);
        DoubleDouble.FastTwoSum(fh, 2 * fl, out var e);
        if (e == 0)
        {
            fl *= 1 + Math.CopySign(1.4901161193847656e-08, fl) * Math.CopySign(1.4901161193847656e-08, fll);
        }
    }

    // (fh : fl : fll) += (lh : ll : lll)
    private static void AddTriple(ref double fh, ref double fl, ref double fll, double lh, double ll, double lll)
    {
        fl = DoubleDouble.OrderedSum(fl, fll, ll, lll, out fll);
        fh = DoubleDouble.OrderedTwoSum(fh, lh, out lh);
        fl = DoubleDouble.OrderedSum(fl, fll, lh, 0, out fll);
    }

    // (fh : fl : fll) += ln y
    private static void AddLog(ref double fh, ref double fl, ref double fll, double y)
    {
        var lh = LogAccurate(y, out var ll, out var lll);
        AddTriple(ref fh, ref fl, ref fll, lh, ll, lll);
    }

    // For x >= 0.25: ln Gamma(x), and for negative arguments the part of the reflection formula
    // that the sine does not give.
    private static double AroundHalfIntegers(double sx, double x, out double fl, out double fll)
    {
        fl = 0;
        fll = 0;
        double fh;
        if (Math.Abs(x - 0.5) < Window)
        {
            fh = DoubleDouble.PolynomialByDouble(x - 0.5, HalfSeries, ref fl);
            if (sx > 0)
            {
                var lh = LogAccurate(x, out var ll, out var lll);
                AddTriple(ref fh, ref fl, ref fll, -lh, -ll, -lll);
            }
        }
        else if (Math.Abs(x - 2.5) < Window)
        {
            fh = DoubleDouble.PolynomialByDouble(x - 2.5, HalfSeries, ref fl);
            AddLog(ref fh, ref fl, ref fll, x - 1);
            if (sx < 0)
            {
                AddLog(ref fh, ref fl, ref fll, x);
            }
        }
        else if (Math.Abs(x - 3.5) < Window)
        {
            var lh = LogPair(x, out var ll, out var lll);
            fh = DoubleDouble.PolynomialByDouble(x - 3.5, HalfSeries, ref fl);
            AddTriple(ref fh, ref fl, ref fll, lh, ll, lll);
            if (sx < 0)
            {
                AddLog(ref fh, ref fl, ref fll, x);
            }
        }
        else
        {
            fh = AroundIntegers(sx, x, ref fl, ref fll);
        }

        return fh;
    }

    // ln(x - 1) + ln(x - 2) as a triple.
    private static double LogPair(double x, out double low, out double lowest)
    {
        var l2h = LogAccurate(x - 2, out var l2l, out var l2ll);
        var l1h = LogAccurate(x - 1, out var l1l, out var l1ll);
        l1l = DoubleDouble.OrderedSum(l1l, l1ll, l2l, l2ll, out l1ll);
        l1h = DoubleDouble.FastTwoSum(l1h, l2h, out l2h);
        low = DoubleDouble.OrderedSum(l1l, l1ll, l2h, 0, out lowest);
        return l1h;
    }

    private static double AroundIntegers(double sx, double x, ref double fl, ref double fll)
    {
        double fh;
        if (Math.Abs(x - 1) < Window)
        {
            fh = DoubleDouble.PolynomialByDouble(x - 1, ZeroSeries, ref fl);
            fh = DoubleDouble.MultiplyDouble(x - 1, fh, fl, out fl);
            if (sx < 0)
            {
                AddLog(ref fh, ref fl, ref fll, x);
            }
        }
        else if (Math.Abs(x - 1.5) < Window)
        {
            fh = DoubleDouble.PolynomialByDouble(x - 1.5, HalfSeries, ref fl);
            if (sx < 0)
            {
                AddLog(ref fh, ref fl, ref fll, x);
            }
        }
        else if (Math.Abs(x - 2) < Window)
        {
            var lh = LogAccurate(x - 1, out var ll, out var lll);
            fh = DoubleDouble.PolynomialByDouble(x - 2, ZeroSeries, ref fl);
            fh = DoubleDouble.MultiplyDouble(x - 2, fh, fl, out fl);
            AddTriple(ref fh, ref fl, ref fll, lh, ll, lll);
            if (sx < 0)
            {
                AddLog(ref fh, ref fl, ref fll, x);
            }
        }
        else if (Math.Abs(x - 3) < Window)
        {
            var lh = LogPair(x, out var ll, out var lll);
            fh = DoubleDouble.PolynomialByDouble(x - 3, ZeroSeries, ref fl);
            fh = DoubleDouble.MultiplyDouble(x - 3, fh, fl, out fl);
            AddTriple(ref fh, ref fl, ref fll, lh, ll, lll);
            if (sx < 0)
            {
                AddLog(ref fh, ref fl, ref fll, x);
            }
        }
        else
        {
            // x > 3.75
            if (sx < 0)
            {
                x = DoubleDouble.FastTwoSum(x, 1, out fl);
            }

            fh = AsymptoticAccurate(x, ref fl, out fll);
        }

        return fh;
    }

    private static void ReflectAccurate(double sx, ref double fh, ref double fl, ref double fll)
    {
        var phi = (sx < ReflectDirectBound) ? sx - Math.Floor(sx) : -sx;
        var sh = SinPiAccurate(phi, out var sl);
        var lh = LogAccurate(sh, out var ll, out var lll);
        ll += sl / sh + lll;
        AddTriple(ref fh, ref fl, ref fll, lh, ll, 0);
        fh = -fh;
        fl = -fl;
        fll = -fll;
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

    // ln x in three parts.
    private static double LogAccurate(double x, out double low, out double lowest)
    {
        CoreMathGammaLog.Normalize(x, out var mantissa, out var exponent);
        CoreMathGammaLog.Split(mantissa, out var i1, out var i2);
        var t = BitConverter.UInt64BitsToDouble(mantissa | (0x3ffUL << 52));
        var r = CoreMathGammaLog.Reciprocal(i1, i2);
        var o = r * t;
        var dxl = Math.FusedMultiplyAdd(r, t, -o);
        var dxh = DoubleDouble.FastTwoSum(o - 1, dxl, out dxl);
        var c = LogTail;
        var fl = dxh * (c[0] + dxh * (c[2] + dxh * c[4]));
        var fh = DoubleDouble.PolynomialFast(dxh, dxl, LogHead, ref fl);
        fh = DoubleDouble.Multiply(dxh, dxl, fh, fl, out fl);
        var h1 = LogTable1.Slice(Row * i1, Row);
        var h2 = LogTable2.Slice(Row * i2, Row);
        var s2 = h1[2] + h2[2];
        var s1 = h1[1] + h2[1];
        var s0 = h1[0] + h2[0];
        double ed = exponent;
        var l0 = 0.6931471805598903 * ed;
        var l1 = 5.49792301870721e-14 * ed;
        var l2 = 1.1612227229362532e-26 * ed;
        l0 += s2;
        l1 = DoubleDouble.OrderedSum(l1, l2, s1, s0, out l2);
        l1 = DoubleDouble.OrderedSum(l1, l2, fh, fl, out l2);
        l0 = DoubleDouble.FastTwoSum(l0, l1, out l1);
        l1 = DoubleDouble.FastTwoSum(l1, l2, out l2);
        low = l1;
        lowest = l2;
        return l0;
    }

    // sin(pi x) as a double-double.
    private static double SinPiAccurate(double x, out double low)
    {
        x -= 0.5;
        x = Math.Abs(x);
        x *= 128;
        var ix = Math.Round(x, MidpointRounding.ToEven);
        var d = ix - x;
        var ky = (int)ix;
        var kx = QuarterTurn - ky;
        var sh = SineTable[2 * kx + 1];
        var sl = SineTable[2 * kx];
        var ch = SineTable[2 * ky + 1];
        var cl = SineTable[2 * ky];
        var d2h = d * d;
        var d2l = Math.FusedMultiplyAdd(d, d, -d2h);
        var pl = 0.0;
        var ph = DoubleDouble.PolynomialFast(d2h, d2l, CosineAccurate, ref pl);
        var ql = 0.0;
        var qh = DoubleDouble.PolynomialFast(d2h, d2l, SineAccurate, ref ql);
        ph = DoubleDouble.MultiplyDouble(d, ph, pl, out pl);
        ph = DoubleDouble.Multiply(sh, sl, ph, pl, out pl);
        qh = DoubleDouble.Multiply(ch, cl, qh, ql, out ql);
        ch = DoubleDouble.FastSum(qh, ql, ph, pl, out cl);
        ch = DoubleDouble.MultiplyDouble(d, ch, cl, out cl);
        return DoubleDouble.FastSum(sh, sl, ch, cl, out low);
    }

    // ln Gamma(xh + xl) by Stirling's series in three parts.
    private static double AsymptoticAccurate(double xh, ref double xl, out double lowest)
    {
        var l0 = LogAccurate(xh, out var l1, out var l2);
        double l0x, l1x, l2x;
        if (xh < ProductBound)
        {
            var zh = 1.0 / xh;
            var dz = xl * zh;
            var zl = (Math.FusedMultiplyAdd(zh, -xh, 1.0) - dz) * zh;
            if (xl != 0)
            {
                var dl1 = DoubleDouble.MultiplyDouble(
                    xl, zh, Math.FusedMultiplyAdd(zh, -xh, 1.0) * zh, out var dl2);
                dl2 -= dl1 * dl1 / 2;
                l1 = DoubleDouble.OrderedSum(l1, l2, dl1, dl2, out l2);
            }

            double wh, wl;
            if ((BitConverter.DoubleToUInt64Bits(xh) >> 52) > WholeExponent)
            {
                wh = xh;
                wl = xl - 0.5;
            }
            else
            {
                wh = xh - 0.5;
                wl = xl;
            }

            TimesShifted(l0, l1, l2, wh, wl, out l0x, out l1x, out l2x);
            AddSeries(xh, zh, zl, ref l1x, ref l2x);
            l0x = DoubleDouble.FastTwoSum(l0x, l1x, out l1x);
            l1x = DoubleDouble.FastTwoSum(l1x, l2x, out l2x);
        }
        else
        {
            TimesShifted(l0, l1, l2, xh, xl - 0.5, out l0x, out l1x, out l2x);
        }

        xl = l1x;
        lowest = l2x;
        return l0x;
    }

    // (l0 : l1 : l2 - 1) * (wh + wl)
    private static void TimesShifted(
        double l0, double l1, double l2, double wh, double wl, out double l0x, out double l1x, out double l2x)
    {
        l0 -= 1;
        l0x = l0 * wh;
        var l0xl = Math.FusedMultiplyAdd(l0, wh, -l0x);
        l1x = l1 * wh;
        var l1xl = Math.FusedMultiplyAdd(l1, wh, -l1x);
        l2x = l2 * wh;
        l1x = DoubleDouble.OrderedSum(l1x, l2x, l0xl, l1xl, out l2x);
        l1x = DoubleDouble.OrderedSum(l1x, l2x, l0 * wl, l1 * wl, out l2x);
    }

    // The series in 1/x, as long as the size of x asks for.
    private static void AddSeries(double xh, double zh, double zl, ref double l1x, ref double l2x)
    {
        var z2h = DoubleDouble.Multiply(zh, zl, zh, zl, out var z2l);
        ReadOnlySpan<double> lead, tail;
        if (xh >= ShortSeriesBound)
        {
            lead = ShortSeriesLead;
            tail = ShortSeries;
        }
        else if (xh >= MiddleSeriesBound)
        {
            lead = MiddleSeriesLead;
            tail = MiddleSeries;
        }
        else
        {
            lead = LongSeriesLead;
            tail = LongSeries;
        }

        l1x = DoubleDouble.OrderedSum(l1x, l2x, lead[0], lead[1], out l2x);
        var fl = 0.0;
        var fh = DoubleDouble.PolynomialFast(z2h, z2l, tail, ref fl);
        fh = DoubleDouble.Multiply(zh, zl, fh, fl, out fl);
        l1x = DoubleDouble.OrderedSum(l1x, l2x, fh, fl, out l2x);
    }
}
