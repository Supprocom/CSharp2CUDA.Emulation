/* Correctly-rounded complementary error function for the binary64 format

Copyright (c) 2022-2026 Alexei Sibidanov, Paul Zimmermann, Tom Hubrecht and
Claude-Pierre Jeannerod.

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
// Ported to C# from src/binary64/erfc/erfc.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathErfc
{
    // UGG override: UGG7001
    // Why: these are the range ends of CORE-MATH's erfc, as bits of x.
    private const ulong
        SignBit = 0x8000000000000000UL, // -0
        MagnitudeMask = 0x7fffffffffffffffUL, // all bits but the sign
        TwoBits = 0xc017744f8f74e94bUL, // from -0x1.7744f8f74e94bp+2 down, erfc(x) rounds to 2
        NegativeInfinityBits = 0xfff0000000000000UL, // -infinity
        ZeroBits = 0x403b39dc41e48bfdUL, // from 0x1.b39dc41e48bfdp+4 up, erfc(x) rounds to 0
        InfinityBits = 0x7ff0000000000000UL; // infinity

    // UGG override: UGG7001
    // Why: these are the bounds between the methods of CORE-MATH's erfc.
    private const double
        NegativeOneBound = -9.83909537680414e-17, // about -0x1.c5bf891b4ef6ap-54
        PositiveOneBound = 4.91954768840207e-17, // about 0x1.c5bf891b4ef6ap-55
        AsymptoticStart = 2.8845070422535213, // where the first phase leaves 1 - erf(x)
        AsymptoticAccurateStart = 1.7094723742995113, // where the accurate phase leaves 1 - erf(x)
        HalfValue = 0.4769362762044699, // erfc(x) is 1/2 here
        FastUnderflow = 25.85589130550742, // from here the first phase gives up
        RelativeBound = 3.5543726719065856e-288, // from here the error bound is relative
        SmallestNormal = 2.2250738585072014e-308; // 2^-1022

    // UGG override: UGG7001
    // Why: these are the row widths and step counts of CORE-MATH's erfc.
    private const int
        Row = 3, // argument, result, correction
        Pair = 2, // degrees per step over one parity
        LastPair = 1, // lowest degree of those steps
        FastWidth = 13, // numbers in a row of FastPolynomials
        AccurateWidth = 30, // numbers in a row of AccuratePolynomials
        FastTop = 15, // first degree of the double-double steps
        FastEnd = 3, // last degree of the double-double steps
        AccurateTop = 27, // first degree of the accurate steps in the first interval
        AccurateMiddle = 13, // last degree with a double coefficient
        AccuratePairTop = 11, // first degree with a two-double coefficient
        ExpDoubleTop = 18, // first degree of the exponential summed in double
        ExpDoubleEnd = 16, // last degree of the exponential summed in double
        ExpSingleTop = 14, // first degree with a double coefficient
        ExpSingleEnd = 8, // last degree with a double coefficient
        ExpPairTop = 7; // first degree with a two-double coefficient

    internal static double Erfc(double x)
    {
        var t = BitConverter.DoubleToUInt64Bits(x);
        var at = t & MagnitudeMask;
        if (t >= SignBit)
        {
            if (t >= TwoBits)
            {
                if (t >= NegativeInfinityBits)
                {
                    return t == NegativeInfinityBits ? 2.0 : x + x;
                }

                return 2.0 - 5.551115123125783e-17;
            }

            if (NegativeOneBound <= x)
            {
                return Math.FusedMultiplyAdd(-x, 5.551115123125783e-17, 1.0);
            }
        }
        else
        {
            if (at >= ZeroBits)
            {
                if (at >= InfinityBits)
                {
                    return at == InfinityBits ? 0.0 : x + x;
                }

                return double.Epsilon * 0.25;
            }

            if (x <= PositiveOneBound)
            {
                return Math.FusedMultiplyAdd(-x, 5.551115123125783e-17, 1.0);
            }
        }

        var error = Fast(out var h, out var l, x);
        var left = h + (l - error);
        var right = h + (l + error);
        return left == right ? left : Accurate(x);
    }

    // h + l approximates erfc(x); returns the bound of the absolute error.
    private static double Fast(out double h, out double l, double x)
    {
        double error, t;
        if (x < 0)
        {
            // 1 + erf(-x)
            error = CoreMathErf.Fast(out h, out l, -x);
            error *= h;
            h = DoubleDouble.FastTwoSum(1.0, h, out t);
            l = t + l;
            return error + 2.465190328815662e-31;
        }

        if (x <= AsymptoticStart)
        {
            // 1 - erf(x)
            error = CoreMathErf.Fast(out h, out l, x);
            error *= h;
            h = DoubleDouble.FastTwoSum(1.0, -h, out t);
            l = t - l;
            return x >= HalfValue ? error : error + 6.162975822039155e-32;
        }

        return AsymptoticFast(out h, out l, x);
    }

    // erfc(x) = exp(-x^2) / x * p(1/x)
    private static double AsymptoticFast(out double h, out double l, double x)
    {
        if (x >= FastUnderflow)
        {
            h = 0;
            l = 0;
            return 1.0;
        }

        Multiply(out var uh, out var ul, x, x);
        Exponential(out var eh, out var el, -uh, -ul);
        var yh = 1.0 / x;
        var yl = yh * Math.FusedMultiplyAdd(-x, yh, 1.0);
        var i = 0;
        while (yh > FastIntervals[i])
        {
            i++;
        }

        var p = FastPolynomials.Slice(i * FastWidth, FastWidth);
        Multiply(out uh, out ul, yh, yh);
        ul = Math.FusedMultiplyAdd(2.0 * yh, yl, ul);
        var zh = p[12];
        zh = Math.FusedMultiplyAdd(zh, uh, p[11]);
        zh = Math.FusedMultiplyAdd(zh, uh, p[10]);
        Scale(out h, out l, zh, uh, ul);
        zh = DoubleDouble.FastTwoSum(p[9], h, out var zl);
        zl += l;
        for (var j = FastTop; j >= FastEnd; j -= Pair)
        {
            Product(out h, out l, zh, zl, uh, ul);
            zh = DoubleDouble.FastTwoSum(p[(j + 1) / 2], h, out zl);
            zl += l;
        }

        Product(out h, out l, zh, zl, uh, ul);
        zh = DoubleDouble.FastTwoSum(p[0], h, out zl);
        zl += l + p[1];
        Product(out uh, out ul, zh, zl, yh, yl);
        Product(out h, out l, uh, ul, eh, el);
        // below this, the error bound is no longer relative
        return h >= RelativeBound ? 6.2601028758013134e-21 * h : 2.2250738585072014e-308;
    }

    private static void Multiply(out double hi, out double lo, double a, double b)
    {
        hi = a * b;
        lo = Math.FusedMultiplyAdd(a, b, -hi);
    }

    // a * (bh + bl)
    private static void Scale(out double hi, out double lo, double a, double bh, double bl)
    {
        Multiply(out hi, out lo, a, bh);
        lo = Math.FusedMultiplyAdd(a, bl, lo);
    }

    // (ah + al) * (bh + bl)
    private static void Product(out double hi, out double lo, double ah, double al, double bh, double bl)
    {
        Multiply(out hi, out lo, ah, bh);
        lo = Math.FusedMultiplyAdd(ah, bl, lo);
        lo = Math.FusedMultiplyAdd(al, bh, lo);
    }

    // hi + lo approximates exp(xh + xl).
    private static void Exponential(out double hi, out double lo, double xh, double xl)
    {
        var k = Math.Round(xh * 5909.278887481194, MidpointRounding.ToEven);
        Scale(out var kh, out var kl, k, 0.0001692253858788929, 5.661735385366942e-21);
        var yh = DoubleDouble.FastTwoSum(xh - kh, xl, out var yl);
        yl -= kl;
        var n = (long)k;
        var m = (n >> 12) + 0x3ff;
        var i2 = (int)(n >> 6) & 0x3f;
        var i1 = (int)n & 0x3f;
        ReadOnlySpan<double> coarse = CoreMathPow.Powers1, fine = CoreMathPow.Powers2;
        Product(out hi, out lo, fine[2 * i1], fine[2 * i1 + 1], coarse[2 * i2], coarse[2 * i2 + 1]);
        var z = yh + yl;
        var q = Math.FusedMultiplyAdd(ExpSeries[4], yh, ExpSeries[3]);
        q = Math.FusedMultiplyAdd(q, z, ExpSeries[2]);
        var qh = DoubleDouble.FastTwoSum(ExpSeries[1], q * z, out var ql);
        Product(out qh, out ql, yh, yl, qh, ql);
        qh = DoubleDouble.FastTwoSum(ExpSeries[0], qh, out var tail);
        ql = tail + ql;
        Product(out hi, out lo, hi, lo, qh, ql);
        var power = BitConverter.UInt64BitsToDouble((ulong)m << 52);
        hi *= power;
        lo *= power;
    }

    // h + l approximates exp(xh + xl) / 2^e for the accurate phase.
    private static void ExponentialAccurate(out double h, out double l, out int e, double xh, double xl)
    {
        var k = (int)Math.Round(xh * 1.4426950408889634, MidpointRounding.ToEven);
        var yh = Math.FusedMultiplyAdd(-k, 0.6931471805599453, xh);
        var th = DoubleDouble.TwoSum(-(double)k * 2.31904681384628e-17, xl, out var tl);
        yh = DoubleDouble.FastTwoSum(yh, th, out var yl);
        yl = Math.FusedMultiplyAdd(-k, 1.94704509238075e-31, yl + tl);
        h = ExpAccurate[19 + 8];
        for (var i = ExpDoubleTop; i >= ExpDoubleEnd; i--)
        {
            h = Math.FusedMultiplyAdd(h, yh, ExpAccurate[i + 8]);
        }

        Multiply(out th, out tl, h, yh);
        tl = Math.FusedMultiplyAdd(h, yl, tl);
        h = DoubleDouble.FastTwoSum(ExpAccurate[15 + 8], th, out l);
        l += tl;
        for (var i = ExpSingleTop; i >= ExpSingleEnd; i--)
        {
            Multiply(out th, out tl, h, yh);
            tl = Math.FusedMultiplyAdd(h, yl, tl);
            tl = Math.FusedMultiplyAdd(l, yh, tl);
            h = DoubleDouble.FastTwoSum(ExpAccurate[i + 8], th, out l);
            l += tl;
        }

        for (var i = ExpPairTop; i >= 0; i--)
        {
            Multiply(out th, out tl, h, yh);
            tl = Math.FusedMultiplyAdd(h, yl, tl);
            tl = Math.FusedMultiplyAdd(l, yh, tl);
            h = DoubleDouble.FastTwoSum(ExpAccurate[2 * i], th, out l);
            l += tl + ExpAccurate[2 * i + 1];
        }

        e = k;
    }

    private static double Accurate(double x)
    {
        double h, l, t;
        if (x < 0)
        {
            if (Listed(NegativeExceptions, x, out var negative))
            {
                return negative;
            }

            CoreMathErf.AccurateShared(out h, out l, -x);
            h = DoubleDouble.FastTwoSum(1.0, h, out t);
            l = t + l;
            return h + l;
        }

        if (x <= AsymptoticAccurateStart)
        {
            if (Listed(MiddleExceptions, x, out var middle))
            {
                return middle;
            }

            CoreMathErf.AccurateShared(out h, out l, x);
            h = DoubleDouble.FastTwoSum(1.0, -h, out t);
            l = t - l;
            return h + l;
        }

        return AsymptoticAccurate(x);
    }

    // A table of (argument, result, correction) rows.
    private static bool Listed(ReadOnlySpan<double> table, double x, out double result)
    {
        for (var i = 0; i < table.Length; i += Row)
        {
            if (x == table[i])
            {
                result = table[i + 1] + table[i + 2];
                return true;
            }
        }

        result = 0;
        return false;
    }

    private static double AsymptoticAccurate(double x)
    {
        if (Listed(LargeExceptions, x, out var listed))
        {
            return listed;
        }

        if (x == 26.560485590559058)
        {
            return Math.FusedMultiplyAdd(double.Epsilon, -0.25, 8.907573520005566e-309);
        }

        Multiply(out var uh, out var ul, x, x);
        ExponentialAccurate(out var eh, out var el, out var e, -uh, -ul);
        var yh = 1.0 / x;
        var yl = yh * Math.FusedMultiplyAdd(-x, yh, 1.0);
        var i = 0;
        while (yh > AccurateIntervals[i])
        {
            i++;
        }

        var p = AccuratePolynomials.Slice(i * AccurateWidth, AccurateWidth);
        Multiply(out uh, out ul, yh, yh);
        ul = Math.FusedMultiplyAdd(2.0 * yh, yl, ul);
        var zh = p[14 + 6 + i];
        double zl = 0;
        double h, l;
        for (var j = AccurateTop + 2 * i; j >= AccurateMiddle; j -= Pair)
        {
            Multiply(out h, out l, zh, uh);
            l = Math.FusedMultiplyAdd(zh, ul, l);
            l = Math.FusedMultiplyAdd(zl, uh, l);
            zh = DoubleDouble.TwoSum(p[(j - 1) / 2 + 6], h, out zl);
            zl += l;
        }

        for (var j = AccuratePairTop; j >= LastPair; j -= Pair)
        {
            Multiply(out h, out l, zh, uh);
            l = Math.FusedMultiplyAdd(zh, ul, l);
            l = Math.FusedMultiplyAdd(zl, uh, l);
            zh = DoubleDouble.TwoSum(p[j - 1], h, out zl);
            zl += l + p[j];
        }

        Multiply(out uh, out ul, zh, yh);
        ul = Math.FusedMultiplyAdd(zh, yl, ul);
        ul = Math.FusedMultiplyAdd(zl, yh, ul);
        uh = DoubleDouble.FastTwoSum(uh, ul, out ul);
        Multiply(out h, out l, uh, eh);
        l = Math.FusedMultiplyAdd(uh, el, l);
        l = Math.FusedMultiplyAdd(ul, eh, l);
        return ScaleByPowerOfTwo(h, l, e);
    }

    // (h + l) * 2^e, rounded once also where the result is subnormal.
    private static double ScaleByPowerOfTwo(double h, double l, int e)
    {
        // 2^e in two factors, so that each is a normal double
        var first = PowerOfTwo(e / 2);
        var second = PowerOfTwo(e - e / 2);
        var result = (h + l) * first * second;
        if (result < SmallestNormal)
        {
            var correction = h - result * PowerOfTwo(-(e / 2)) * PowerOfTwo(-(e - e / 2));
            correction += l;
            result += correction * first * second;
        }

        return result;
    }

    private static double PowerOfTwo(int e) => BitConverter.UInt64BitsToDouble((ulong)(e + 1023) << 52);
}
