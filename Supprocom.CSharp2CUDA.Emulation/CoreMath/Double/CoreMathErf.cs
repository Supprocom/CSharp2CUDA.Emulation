/* Correctly-rounded error function for binary64 value.

Copyright (c) 2023-2025 Paul Zimmermann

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
// Ported to C# from src/binary64/erf/erf.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

// erf, and the two phases for 0 <= z that erfc shares.
internal static partial class CoreMathErf
{
    // UGG override: UGG7001
    // Why: these are the range ends of CORE-MATH's erf, as bits of |x|.
    private const ulong
        OneBits = 0x4017afb48dc96626UL, // 0x1.7afb48dc96626p+2, above it erf(x) rounds to 1
        InfinityBits = 0x7ff0000000000000UL; // infinity

    // UGG override: UGG7001
    // Why: these are the bounds between the methods of CORE-MATH's erf.
    private const double
        LinearBound = 4.336808689942018e-19, // 2^-61
        TableStart = 0.0625, // 1/16
        SeriesBound = 0.125; // 1/8

    // UGG override: UGG7001
    // Why: these are the row widths and step counts of CORE-MATH's erf.
    private const int
        Row = 3, // argument, high, low
        Pair = 2, // degrees per step over one parity
        LastPair = 1, // lowest degree of those steps
        CWidth = 13, // numbers in a row of C
        C2Width = 27, // numbers in a row of C2
        DoubleTop = 17, // highest degree summed in double
        DoubleDoubleTop = 10, // highest degree of the steps with a double coefficient
        PairTop = 7, // highest degree with a two-double coefficient
        SeriesTop = 19, // highest degree of the series summed in double
        SeriesDoubleEnd = 11, // highest degree of the series with a double coefficient
        SeriesPairTop = 7; // highest degree of the series with a two-double coefficient

    internal static double Erf(double x)
    {
        var z = Math.Abs(x);
        var ux = BitConverter.DoubleToUInt64Bits(z);
        if (ux > OneBits)
        {
            // erf(x) rounds to +-1
            var os = Math.CopySign(1.0, x);
            if (ux > InfinityBits)
            {
                return x + x;
            }

            return ux == InfinityBits ? os : os - 5.551115123125783e-17 * os;
        }

        if (z < LinearBound)
        {
            return Linear(x);
        }

        var error = Fast(out var h, out var l, z);
        var sign = BitConverter.DoubleToUInt64Bits(x) & (1UL << 63);
        var u = BitConverter.UInt64BitsToDouble(BitConverter.DoubleToUInt64Bits(h) ^ sign);
        var v = BitConverter.UInt64BitsToDouble(BitConverter.DoubleToUInt64Bits(l) ^ sign);
        var left = u + Math.FusedMultiplyAdd(error, -u, v);
        var right = u + Math.FusedMultiplyAdd(error, u, v);
        if (left == right)
        {
            return left;
        }

        Accurate(out h, out l, z);
        return (x >= 0) ? h + l : (-h) + (-l);
    }

    // erf(x) = 2/sqrt(pi) * x for tiny x, scaled up so that the low part keeps its bits.
    private static double Linear(double x)
    {
        if (x == 0)
        {
            return x;
        }

        const double ch = 1.1283791670955126;
        const double cl = 1.533545961316588e-17;
        var y = ch * x;
        var sx = x * 8.112963841460668e+31;
        Multiply(out var h, out var l, ch, sx);
        l = Math.FusedMultiplyAdd(cl, sx, l);
        l += h - y * 8.112963841460668e+31;
        return Math.FusedMultiplyAdd(l, 1.232595164407831e-32, y);
    }

    // The accurate phase of erf: a few arguments are listed, the rest goes to the shared one.
    private static void Accurate(out double h, out double l, double z)
    {
        for (var i = 0; i < Exceptions.Length; i += Row)
        {
            if (z == Exceptions[i])
            {
                h = Exceptions[i + 1];
                l = Exceptions[i + 2];
                return;
            }
        }

        if (z < SeriesBound && TinyException(out h, out l, z))
        {
            return;
        }

        AccurateShared(out h, out l, z);
    }

    // A binary search in the exceptions below SeriesBound, sorted by z.
    private static bool TinyException(out double h, out double l, double z)
    {
        var i = 0;
        var j = TinyExceptions.Length / Row;
        while (i + 1 < j)
        {
            var k = (i + j) / 2;
            if (TinyExceptions[Row * k] <= z)
            {
                i = k;
            }
            else
            {
                j = k;
            }
        }

        var found = z == TinyExceptions[Row * i];
        h = found ? TinyExceptions[Row * i + 1] : 0;
        l = found ? TinyExceptions[Row * i + 2] : 0;
        return found;
    }

    // h + l approximates erf(z); returns the bound of the relative error.
    internal static double Fast(out double h, out double l, double z)
    {
        return z < TableStart ? FastSeries(out h, out l, z) : FastTable(out h, out l, z);
    }

    private static double FastSeries(out double h, out double l, double z)
    {
        var c0 = Series;
        Multiply(out var z2h, out var z2l, z, z);
        var z4 = z2h * z2h;
        var c9 = Math.FusedMultiplyAdd(c0[7], z2h, c0[6]);
        var c5 = Math.FusedMultiplyAdd(c0[5], z2h, c0[4]);
        c5 = Math.FusedMultiplyAdd(c9, z4, c5);
        Multiply(out var th, out var tl, z2h, c5);
        FastTwoSum(out h, out l, c0[2], th);
        l += tl + c0[3];
        var copy = h;
        Multiply(out th, out tl, z2h, h);
        tl += Math.FusedMultiplyAdd(z2h, l, c0[1]);
        FastTwoSum(out h, out l, c0[0], th);
        l += Math.FusedMultiplyAdd(z2l, copy, tl);
        Multiply(out h, out tl, h, z);
        l = Math.FusedMultiplyAdd(l, z, tl);
        return 2.4881592825595072e-21;
    }

    // A polynomial of degree 12 on each interval of width 1/16.
    private static double FastTable(out double h, out double l, double z)
    {
        var v = Math.Floor(16.0 * z);
        var i = (int)(16.0 * z);
        z = (z - 0.03125) - 0.0625 * v;
        var c = C.Slice((i - 1) * CWidth, CWidth);
        var z2 = z * z;
        var z4 = z2 * z2;
        var c9 = Math.FusedMultiplyAdd(c[12], z, c[11]);
        var c7 = Math.FusedMultiplyAdd(c[10], z, c[9]);
        var c5 = Math.FusedMultiplyAdd(c[8], z, c[7]);
        FastTwoSum(out var c3h, out var c3l, c[5], z * c[6]);
        c7 = Math.FusedMultiplyAdd(c9, z2, c7);
        FastTwoSum(out c3h, out var tl, c3h, c5 * z2);
        c3l += tl;
        FastTwoSum(out c3h, out tl, c3h, c7 * z4);
        c3l += tl;
        Multiply(out var th, out tl, z, c3h);
        FastTwoSum(out var c2h, out var c2l, c[4], th);
        c2l += Math.FusedMultiplyAdd(z, c3l, tl);
        Multiply(out th, out tl, z, c2h);
        FastTwoSum(out h, out l, c[2], th);
        l += tl + Math.FusedMultiplyAdd(z, c2l, c[3]);
        Multiply(out th, out tl, z, h);
        tl = Math.FusedMultiplyAdd(z, l, tl);
        FastTwoSum(out h, out l, c[0], th);
        l += tl + c[1];
        return 1.8065624578158124e-21;
    }

    // h + l approximates erf(z) closely enough to round it, except for listed arguments.
    internal static void AccurateShared(out double h, out double l, double z)
    {
        if (z < SeriesBound)
        {
            AccurateSeries(out h, out l, z);
            return;
        }

        var v = Math.Floor(8.0 * z);
        var i = (int)(8.0 * z);
        z = (z - 0.0625) - 0.125 * v;
        var p = C2.Slice((i - 1) * C2Width, C2Width);
        h = p[26];
        for (var j = DoubleTop; j > DoubleDoubleTop; j--)
        {
            h = Math.FusedMultiplyAdd(h, z, p[8 + j]);
        }

        l = 0;
        for (var j = DoubleDoubleTop; j > PairTop; j--)
        {
            Multiply(out var th, out var tl, h, z);
            tl = Math.FusedMultiplyAdd(l, z, tl);
            TwoSum(out h, out l, p[8 + j], th);
            l += tl;
        }

        for (var j = PairTop; j >= 0; j--)
        {
            Multiply(out var th, out var tl, h, z);
            tl = Math.FusedMultiplyAdd(l, z, tl);
            TwoSum(out h, out l, p[2 * j], th);
            l += p[2 * j + 1] + tl;
        }
    }

    // The accurate series of odd powers around 0.
    private static void AccurateSeries(out double h, out double l, double z)
    {
        var p = SeriesAccurate;
        var z2 = z * z;
        h = p[21 / 2 + 4];
        for (var j = SeriesTop; j > SeriesDoubleEnd; j -= Pair)
        {
            h = Math.FusedMultiplyAdd(h, z2, p[j / 2 + 4]);
        }

        l = 0;
        double th, tl;
        for (var j = SeriesDoubleEnd; j > SeriesPairTop; j -= Pair)
        {
            Multiply(out th, out tl, h, z);
            tl = Math.FusedMultiplyAdd(l, z, tl);
            Multiply(out h, out l, th, z);
            l = Math.FusedMultiplyAdd(tl, z, l);
            FastTwoSum(out h, out tl, p[j / 2 + 4], h);
            l += tl;
        }

        for (var j = SeriesPairTop; j >= LastPair; j -= Pair)
        {
            Multiply(out th, out tl, h, z);
            tl = Math.FusedMultiplyAdd(l, z, tl);
            Multiply(out h, out l, th, z);
            l = Math.FusedMultiplyAdd(tl, z, l);
            FastTwoSum(out h, out tl, p[j - 1], h);
            l += p[j] + tl;
        }

        Multiply(out h, out tl, h, z);
        l = Math.FusedMultiplyAdd(l, z, tl);
    }

    private static void FastTwoSum(out double hi, out double lo, double a, double b) =>
        hi = DoubleDouble.FastTwoSum(a, b, out lo);

    private static void TwoSum(out double hi, out double lo, double a, double b) =>
        hi = DoubleDouble.TwoSum(a, b, out lo);

    private static void Multiply(out double hi, out double lo, double a, double b)
    {
        hi = a * b;
        lo = Math.FusedMultiplyAdd(a, b, -hi);
    }
}
