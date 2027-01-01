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

// ln|Gamma(x)|
internal static partial class CoreMathLgamma
{
    // UGG override: UGG7001
    // Why: these are the range ends of CORE-MATH's lgamma, as bits of x without the sign, and two arguments it rounds itself.
    private const ulong
        HugeShifted = 0xfeaea9b24f16a34cUL, // from here ln|Gamma| overflows or x is huge
        LargestFiniteFirst = 0x7f5754d9278b51a6UL, // first of the two largest finite results
        LargestFiniteSecond = 0x7f5754d9278b51a7UL, // second of them
        InfinityShifted = 0x7ffUL << 53; // infinity without its sign

    // UGG override: UGG7001
    // Why: these are the interval keys, the piece numbers and the table steps of CORE-MATH's lgamma.
    private const int
        TinyKey = 0x1da0000, // 2^-75
        SmallKey = 0x1fd0000, // 1/32
        ExpansionKey = 0x2198000, // 2^52
        HugeProductKey = 0x3fabaa6, // about 2^1014
        RootAtOne = 4, // the piece around the zero at 1
        RootAtTwo = 10, // the piece around the zero at 2
        QuarterTurn = 64, // pi/2 in steps of pi/128
        NearPole = 2, // table steps next to a zero of the sine
        TailTerms = 8, // numbers in a row of PieceTails
        HeadNumbers = 10; // numbers in a row of PieceHeads

    // UGG override: UGG7001
    // Why: above this magnitude, CORE-MATH's lgamma needs no series in 1/x.
    private const double
        SeriesBound = 1.2676506002282294e+30; // 2^100

    internal static double Lgamma(double x)
    {
        var t = BitConverter.DoubleToUInt64Bits(x);
        var nx = t << 1;
        if (nx >= HugeShifted)
        {
            return Huge(x, t, nx);
        }

        var fx = Math.Floor(x);
        if (fx == x)
        {
            // a pole, or one of the two zeros
            if (x <= 0.0)
            {
                return double.PositiveInfinity;
            }

            if (x == 1.0 || x == 2.0)
            {
                return 0.0;
            }
        }

        var au = (uint)(nx >> 38);
        double fh, fl, eps;
        if (au < Breaks[0])
        {
            // |x| < 0.5
            fh = BelowHalf(x, t, au, out fl, out eps);
        }
        else
        {
            var ax = Math.Abs(x);
            fh = au >= Breaks[Breaks.Length - 1]
                ? Stirling(ax, au, out fl, out eps)
                : Piecewise(ax, au, out fl, out eps);
            if (t >> 63 != 0)
            {
                Reflect(x, ref fh, ref fl, ref eps);
            }
        }

        var ub = fh + (fl + eps);
        var lb = fh + (fl - eps);
        return ub != lb ? Accurate(x) : ub;
    }

    // Huge arguments, infinities and NaN.
    private static double Huge(double x, ulong t, ulong nx)
    {
        if (t == LargestFiniteFirst)
        {
            return 1.7976931348623155e+308 - 4.9896007738368e+291;
        }

        if (t == LargestFiniteSecond)
        {
            return 1.7976931348623157e+308 - 4.9896007738368e+291;
        }

        if (nx >= InfinityShifted)
        {
            return nx == InfinityShifted ? Math.Abs(x) : x + x;
        }

        // a pole if negative, overflow if positive
        return double.PositiveInfinity;
    }

    // The reflection formula for x < 0, from the value at -x.
    private static void Reflect(double x, ref double fh, ref double fl, ref double eps)
    {
        var sh = SinPi(x - Math.Floor(x), out var sl);
        sh = DoubleDouble.MultiplyDouble(-x, sh, sl, out sl);
        var lh = Log(sh, out var ll);
        ll += sl / sh;
        fh = -DoubleDouble.OrderedSum(fh, fl, lh, ll, out fl);
        fl = -fl;
        eps += Math.Abs(lh) * 8e-22;
    }

    // ln x for x > 0, subnormals included.
    private static double Log(double x, out double low)
    {
        CoreMathGammaLog.Normalize(x, out var mantissa, out var exponent);
        return CoreMathGammaLog.Log(mantissa, exponent, out low);
    }

    private static double BelowHalf(double x, ulong t, uint au, out double fl, out double eps)
    {
        var lh = Log(Math.Abs(x), out var ll);
        if (au < TinyKey)
        {
            fl = -ll;
            eps = 1.5e-22;
            return -lh;
        }

        double fh;
        if (au < SmallKey)
        {
            var q = SmallTail;
            var z = x;
            var z2 = z * z;
            var z4 = z2 * z2;
            var q0 = q[0] + z * q[1];
            var q2 = q[2] + z * q[3];
            var q4 = q[4] + z * q[5];
            var q6 = q[6] + z * q[7];
            fl = z * ((q0 + z2 * q2) + z4 * (q4 + z2 * q6));
            fh = DoubleDouble.PolynomialByDouble(z, SmallHead, ref fl);
            fh = DoubleDouble.MultiplyDouble(x, fh, fl, out fl);
            fh = DoubleDouble.OrderedSum(-lh, -ll, fh, fl, out fl);
            eps = 1.5e-22;
            return fh;
        }

        // 0.03125 < |x| < 0.5: x + 1 is covered by the piecewise approximation
        var whole = DoubleDouble.FastTwoSum(1, BitConverter.UInt64BitsToDouble(t), out var xl);
        var j = Piece((uint)(BitConverter.DoubleToUInt64Bits(whole) >> 37));
        fh = PiecePolynomial(j, (whole - Offsets[j]) + xl, out fl);
        if (j == RootAtOne)
        {
            fh = DoubleDouble.MultiplyDouble(-x, fh, fl, out fl);
        }

        eps = Math.Abs(fh) * 8.3e-20;
        fh = DoubleDouble.OrderedSum(-lh, -ll, fh, fl, out fl);
        eps += Math.Abs(lh) * 5e-22;
        return fh;
    }

    // The number of the piece that holds the argument with the key au.
    private static int Piece(uint au)
    {
        var ou = unchecked(au - Breaks[0]);
        var j = (int)(unchecked((0x157ced865UL - (ulong)(ou * 0x150dU)) * ou + 0x128000000000UL) >> 45);
        return au < Breaks[j] ? j - 1 : j;
    }

    private static double PiecePolynomial(int j, double z, out double fl)
    {
        var z2 = z * z;
        var z4 = z2 * z2;
        var q = PieceTails.Slice(j * TailTerms, TailTerms);
        var q0 = q[0] + z * q[1];
        var q2 = q[2] + z * q[3];
        var q4 = q[4] + z * q[5];
        var q6 = q[6] + z * q[7];
        fl = z * ((q0 + z2 * q2) + z4 * (q4 + z2 * q6));
        return DoubleDouble.PolynomialByDouble(z, PieceHeads.Slice(j * HeadNumbers, HeadNumbers), ref fl);
    }

    // 0.5 <= |x| < 8.29541
    private static double Piecewise(double ax, uint au, out double fl, out double eps)
    {
        var j = Piece(au);
        var fh = PiecePolynomial(j, ax - Offsets[j], out fl);
        if (j == RootAtOne)
        {
            fh = DoubleDouble.MultiplyDouble(1 - ax, fh, fl, out fl);
        }

        if (j == RootAtTwo)
        {
            fh = DoubleDouble.MultiplyDouble(ax - 2, fh, fl, out fl);
        }

        eps = Math.Abs(fh) * 9.613823951336309e-20 + 1.001664023013432e-24;
        return fh;
    }

    // |x| >= 8.29541: Stirling's formula.
    private static double Stirling(double ax, uint au, out double fl, out double eps)
    {
        var lh = Log(ax, out var ll);
        lh -= 1;
        // (x - 0.5) * (lh + ll)
        if (au >= ExpansionKey)
        {
            if (au >= HugeProductKey)
            {
                lh = DoubleDouble.FastTwoSum(lh, ll, out ll);
            }

            var hlh = lh * 0.5;
            lh = DoubleDouble.MultiplyDouble(ax, lh, ll, out ll);
            ll -= hlh;
        }
        else
        {
            lh = DoubleDouble.MultiplyDouble(ax - 0.5, lh, ll, out ll);
        }

        var c = StirlingHead;
        lh = DoubleDouble.FastSum(lh, ll, c[0], c[1], out ll);
        double fh;
        if (ax < SeriesBound)
        {
            var q = StirlingTail;
            var zh = 1.0 / ax;
            var zl = Math.FusedMultiplyAdd(zh, -ax, 1.0) * zh;
            var z2h = zh * zh;
            var z4h = z2h * z2h;
            var q0 = q[0] + z2h * q[1];
            var q2 = q[2] + z2h * q[3];
            var q4 = q[4];
            fl = z2h * (q0 + z4h * (q2 + z4h * q4));
            fh = DoubleDouble.FastTwoSum(c[2], fl, out fl);
            fl += c[3];
            fh = DoubleDouble.Multiply(fh, fl, zh, zl, out fl);
        }
        else
        {
            fh = 0;
            fl = 0;
        }

        fh = DoubleDouble.FastSum(lh, ll, fh, fl, out fl);
        eps = Math.Abs(fh) * 4.5e-20;
        return fh;
    }

    // sin(pi x) for 0 < x < 1, from a table at multiples of pi/128.
    private static double SinPi(double x, out double low)
    {
        x -= 0.5;
        var ax = Math.Abs(x);
        var sx = ax * 128;
        var ix = Math.Round(sx, MidpointRounding.ToEven);
        var ky = (int)ix;
        var kx = QuarterTurn - ky;
        if (kx < NearPole)
        {
            return SinPiNearPole(0.5 - ax, out low);
        }

        var d = ix - sx;
        var sh = SineTable[2 * kx + 1];
        var sl = SineTable[2 * kx];
        var ch = SineTable[2 * ky + 1];
        var cl = SineTable[2 * ky];
        return SinPiNextTo(d, sh, sl, ch, cl, out low);
    }

    // The sine d steps of pi/128 from a place where the sine is sh + sl and the cosine is ch + cl. lgamma's table has both
    // divided by pi, and so the result.
    internal static double SinPiNextTo(double d, double sh, double sl, double ch, double cl, out double low)
    {
        var d2 = d * d;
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

    // sin(pi z) for z next to 0.
    private static double SinPiNearPole(double z, out double low)
    {
        var p = PoleSeries;
        var z2 = z * z;
        var z2l = Math.FusedMultiplyAdd(z, z, -z2);
        var fl = z2 * (p[0] + z2 * (p[1] + z2 * p[2]));
        var fh = DoubleDouble.FastTwoSum(PiParts[0], fl, out fl);
        fl += PiParts[1];
        fh = DoubleDouble.Multiply(z2, z2l, fh, fl, out fl);
        fh = DoubleDouble.MultiplyDouble(z, fh, fl, out fl);
        fh = DoubleDouble.FastTwoSum(z, fh, out var e);
        fl += e;
        low = fl;
        return fh;
    }
}
