/* Correctly rounded hyperbolic tangent function for binary64 values.

Copyright (c) 2023-2026 Alexei Sibidanov, Cyprien Peignier, Paul Zimmermann

Alexei Sibidanov designed the original algorithm, while Cyprien Peignier and
Paul Zimmermann extended the fma formula for |x0| <= 0x1.d12ed0af1a27fp-27,
and improved the minimax polynomial for x0 <= |x| < 0.25.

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
// ported to C# from src/binary64/tanh/tanh.c at commit 441f0ee.

using static Supprocom.CSharp2CUDA.Emulation.CoreMath.Double.CoreMathHyperbolic;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

internal static partial class CoreMathTanh
{
    // UGG override: UGG7001
    // Why: these are the interval ends and case bounds of CORE-MATH's tanh; with other values, the result is no longer correctly rounded.
    private const ulong
        OneBits = 0x40330fc1931f09caul, // 19.06: from here on the result rounds like 1 - 2^-55
        NotFiniteBits = 0x7ff0000000000000ul, // infinity: larger magnitudes are NaN
        QuotientBits = 0x400d76c8b4395810ul, // 3.68: below it the quotient form is used
        SmallBits = 0x3fd0000000000000ul, // 0.25: below it a polynomial is used
        TinyBits = 0x3e4d12ed0af1a27ful, // 1.35e-8: up to it tanh x rounds like x (1 - 2^-55)
        AmbiguousTailUlps = 65; // a low part this close to a rounding boundary needs the table of exceptions

    // UGG override: UGG7001
    // Why: these are the reduction constants and error bounds of CORE-MATH's tanh; with other values, the result is no longer correctly rounded.
    private const double
        InverseStep = -11818.557774962388, // -2^13/ln 2
        Ln2High = -8.461269294457452e-05, // -ln 2/2^13, high bits
        Ln2Low = -5.128070157081402e-15, // the next bits
        Ln2Double = -8.461269293944645e-05, // -ln 2/2^13 in one double
        SmallError = 3.885780586188048e-16, // the error bound of the polynomial near zero, times x^3
        QuotientError = 2.278518628114068e-19, // the error bound of the quotient form, times the numerator
        DifferenceError = 1.887379141862766e-15, // the error bound of the difference from 1, times the difference
        HardZeroArgument = 0.2090839974007307, // 0.209..: an argument near zero that needs the table
        ExpLn2High = 0.00016922538588914904, // ln 2/2^12, high bits
        ExpLn2Low = 1.0256140314162804e-14, // the next bits of ln 2/2^12
        ExpLn2Lowest = 3.2042720746546034e-31; // the bits after those

    /// <summary>The hyperbolic tangent of x, correctly rounded.</summary>
    internal static double Tanh(double x)
    {
        double ax = Math.Abs(x);
        ulong aix = B64.Bits(ax);
        if (aix >= OneBits)
        {
            if (aix > NotFiniteBits)
                return x + x; // nan
            double f = Math.CopySign(1.0, x);
            if (aix == NotFiniteBits)
                return f;
            return f - Math.CopySign(2.7755575615628914e-17, x);
        }
        if (aix < SmallBits)
            return Small(x, aix);
        double v0 = Math.FusedMultiplyAdd(ax, InverseStep, 50331648.5);
        ulong jt = B64.Bits(v0);
        double t = B64.Value(jt & ~((1UL << 27) - 1)) - 50331648.0;
        return aix < QuotientBits ? Quotient(x, ax, t, jt) : Difference(x, ax, t, jt);
    }

    private static double Small(double x, ulong aix)
    {
        if (aix <= TinyBits)
            return x == 0.0 ? x : Math.FusedMultiplyAdd(x, -2.7755575615628914e-17, x);
        double x2 = x * x, x3 = x2 * x, x4 = x2 * x2, x8 = x4 * x4;
        double p1 = (SmallCoefficients[4] + x2 * SmallCoefficients[5]) + x4 * (SmallCoefficients[6] + x2 * SmallCoefficients[7]);
        double p0 = (SmallCoefficients[0] + x2 * SmallCoefficients[1]) + x4 * (SmallCoefficients[2] + x2 * SmallCoefficients[3]);
        p0 += x8 * p1;
        p0 *= x3;
        double rh = DoubleDouble.FastTwoSum(x, p0, out double rl);
        double e = x3 * SmallError, lb = rh + (rl - e), ub = rh + (rl + e);
        return lb == ub ? lb : Zero(x);
    }

    // 2^(i/4096) as th+tl times 2^ie, for the integer i in the bits of jt
    private static double Power(ulong jt, out double tl)
    {
        int i1 = (int)((jt >> 27) & 0x3f), i0 = (int)((jt >> 33) & 0x3f);
        long ie = (long)(jt << 13) >> 52;
        double scale = B64.Value((ulong)(1023 + ie) << 52);
        double t0h = T0[(2 * i0) + 1], t1h = T1[(2 * i1) + 1], th = t0h * t1h;
        double t0l = T0[2 * i0], t1l = T1[2 * i1];
        tl = t0h * t1l + t1h * t0l + Math.FusedMultiplyAdd(t0h, t1h, -th);
        th *= scale;
        tl *= scale;
        return th;
    }

    // (exp(2d) - 1)/(2d) * 2d for the reduced argument
    private static double Tail(double d)
    {
        double d2 = d * d;
        return d * ((2.0 + d * 2.0) + d2 * (1.3333333339299427 + d * 0.6666666664683292));
    }

    // 0.25 <= |x| < 3.68: tanh x = 1/2 - 1/(1 + exp(-2x)), twice
    private static double Quotient(double x, double ax, double t, ulong jt)
    {
        double th = Power(jt, out double tl);
        double p = Tail((Ln2High * t - ax) - Ln2Low * t);
        double rh = th, rl = tl + rh * p;
        rh = DoubleDouble.FastTwoSum(rh, rl, out rl);
        double ph = rh, pl = rl;
        double qh = rh, ql = rl;
        qh = DoubleDouble.FastTwoSum(1, qh, out double qd);
        ql += qd;
        double rqh = 1 / qh, rql = (ql * rqh + Math.FusedMultiplyAdd(rqh, qh, -1)) * -rqh;
        ph = DoubleDouble.MultiplyNormalized(ph, pl, rqh, rql, out pl);
        double e = rh * QuotientError;
        rh = DoubleDouble.FastTwoSubtract(0.5, ph, out rl);
        rl -= pl;
        rh *= Math.CopySign(2, x);
        rl *= Math.CopySign(2, x);
        double lb = rh + (rl - e), ub = rh + (rl + e);
        return lb == ub ? lb : Accurate(x, ax, t, th, tl);
    }

    // 3.68 <= |x| < 19.06: tanh x = 1 - 2 exp(-2x)/(1 + exp(-2x))
    private static double Difference(double x, double ax, double t, ulong jt)
    {
        int i1 = (int)((jt >> 27) & 0x3f), i0 = (int)((jt >> 33) & 0x3f);
        long ie = (long)(jt << 13) >> 52;
        double p = Tail(Math.FusedMultiplyAdd(Ln2Double, t, -ax));
        double rh = T0[(2 * i0) + 1] * T1[(2 * i1) + 1] * B64.Value((ulong)(1023 + ie) << 52);
        rh += (p + ((2 * 3.2959746043559335e-17) * ax)) * rh;
        double e = rh * DifferenceError;
        rh = (2 * rh) / (1 + rh);
        double one = Math.CopySign(1, x);
        rh = Math.CopySign(rh, x);
        double lb = one - (rh + e), ub = one - (rh - e);
        if (lb == ub)
            return lb;
        double th = Power(jt, out double tl);
        return Accurate(x, ax, t, th, tl);
    }

    private static double Accurate(double x, double ax, double t, double th, double tl)
    {
        double rh = ExpAccurately(-2 * ax, t, th, tl, out double rl);
        double qh = DoubleDouble.FastTwoSum(1, rh, out double qd), ql = rl + qd;
        qh = DoubleDouble.FastTwoSum(qh, ql, out ql);
        double rqh = 1 / qh, rql = (ql * rqh + Math.FusedMultiplyAdd(rqh, qh, -1)) * -rqh;
        double ph = DoubleDouble.MultiplyNormalized(rh, rl, rqh, rql, out double pl);
        rh = DoubleDouble.FastTwoSubtract(0.5, ph, out rl);
        rl -= pl;
        rh = DoubleDouble.FastTwoSum(rh, rl, out rl);
        double result = Math.CopySign(2, x) * rh + Math.CopySign(2, x) * rl;
        return ((B64.Bits(rl) + 32) & (~0UL >> 12)) < AmbiguousTailUlps ? Database(x, result) : result;
    }

    // exp(x) / 2^ie in CORE-MATH's tanh: as for sinh and cosh, but every product is renormalized.
    private static double ExpAccurately(double x, double t, double th, double tl, out double l)
    {
        double dx = x - ExpLn2High * t, dxl = ExpLn2Low * t, dxll = ExpLn2Lowest * t + Math.FusedMultiplyAdd(ExpLn2Low, t, -dxl);
        double dxh = dx + dxl;
        dxl = ((dx - dxh) + dxl) + dxll;
        double fl = dxh * (0.041666666666666664 + dxh * (0.008333333338507347 + dxh * 0.0013888888882434365));
        double fh = PolynomialAccurately(dxh, dxl, AccurateCoefficients, ref fl);
        fh = DoubleDouble.MultiplyNormalized(dxh, dxl, fh, fl, out fl);
        fh = DoubleDouble.MultiplyNormalized(th, tl, fh, fl, out fl);
        double zh = th + fh, zl = (th - zh) + fh;
        double uh = zh + tl, ul = ((zh - uh) + tl) + zl;
        double vh = uh + fl, vl = ((uh - vh) + fl) + ul;
        l = vl;
        return vh;
    }

    private static double PolynomialAccurately(double xh, double xl, ReadOnlySpan<double> c, ref double l)
    {
        int i = (c.Length / 2) - 1;
        double ch = DoubleDouble.FastTwoSum(c[2 * i], l, out double t);
        double cl = t + c[(2 * i) + 1];
        while (--i >= 0)
        {
            ch = DoubleDouble.MultiplyNormalized(xh, xl, ch, cl, out cl);
            ch = DoubleDouble.FastTwoSum(c[2 * i], ch, out double tl);
            cl = (cl + c[(2 * i) + 1]) + tl;
        }
        l = cl;
        return ch;
    }

    private static double Zero(double x)
    {
        double x2 = x * x, x2l = Math.FusedMultiplyAdd(x, x, -x2);
        double y2 = x2 * (ZeroTail[0] + x2 * (ZeroTail[1] + x2 * (ZeroTail[2] + x2 * (ZeroTail[3] + x2 * ZeroTail[4]))));
        double y1 = PolynomialAccurately(x2, x2l, ZeroCoefficients, ref y2);
        // y1 times x, renormalized
        double low = y2 * x, high = y1 * x, rest = Math.FusedMultiplyAdd(y1, x, -high);
        y1 = DoubleDouble.FastTwoSum(high, rest + low, out y2);
        y1 = DoubleDouble.MultiplyNormalized(y1, y2, x2, x2l, out y2);
        double y0 = DoubleDouble.FastTwoSum(x, y1, out y1);
        y1 = DoubleDouble.FastTwoSum(y1, y2, out y2);
        bool powerOfTwo = (B64.Bits(y1) & (~0UL >> 12)) == 0;
        y1 = B64.NudgePowerOfTwo(y1, y2);
        return powerOfTwo && Math.Abs(x) == HardZeroArgument ? Database(x, y0 + y1) : y0 + y1;
    }

    private static double Database(double x, double f) =>
        B64.TryFind(Exceptions, Math.Abs(x), out double high, out double low) ? Math.CopySign(1, x) * high + Math.CopySign(1, x) * low : f;
}
