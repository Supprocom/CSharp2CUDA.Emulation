/* Correctly rounded hyperbolic sine for binary64 values.

Copyright (c) 2023-2026 Alexei Sibidanov and Paul Zimmermann.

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
// ported to C# from src/binary64/sinh/sinh.c at commit 441f0ee.

using static Supprocom.CSharp2CUDA.Emulation.CoreMath.Double.CoreMathHyperbolic;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

internal static partial class CoreMathSinh
{
    // UGG override: UGG7001
    // Why: these are the interval ends and case bounds of CORE-MATH's sinh; with other values, the result is no longer correctly rounded.
    private const ulong
        SmallBits = 0x3fd0000000000000ul, // 0.25: below it a polynomial is used
        TinyBits = 0x3e57137449123ef7ul, // 2.15e-8: below it sinh x rounds like x (1 + 2^-55)
        OverflowBits = 0x408633ce8fb9f87dul, // 710.47586: above it the result overflows
        NotFiniteBits = 0x7ff0000000000000ul, // infinity: it and every NaN is at or above it
        MiddleBits = 0x4014000000000000ul, // 5: above it exp(-x) needs fewer digits
        NegligibleBits = 0x40425e4f7b2737faul, // 36.736801: above it exp(-x) is below the rounding of exp(x)
        SmallPartBits = 0x403f666666666666ul, // 31.4: above it exp(-x) only counts in double precision
        AmbiguousTailUlps = 16; // a low part this close to a rounding boundary needs the table of exceptions

    // UGG override: UGG7001
    // Why: these are the reduction constants and error bounds of CORE-MATH's sinh; with other values, the result is no longer correctly rounded.
    private const double
        InverseStep = 5909.278887481194, // 2^12/ln 2
        Ln2High = 0.00016922538588914904, // ln 2/2^12, high bits
        Ln2Low = 1.0256140314162804e-14, // the next bits of ln 2/2^12
        SmallError = 1.942890293094024e-16, // the error bound of the polynomial near zero, times x^3
        LargeError = 1.2001398071409368e-19, // the error bound above 36.7, times the result
        MiddleError = 1.2202568396382264e-19, // the error bound between 5 and 36.7, times the result
        ReducedError = 3.800001559619605e-19; // the error bound between 0.25 and 5, times the result

    /// <summary>The hyperbolic sine of x, correctly rounded.</summary>
    internal static double Sinh(double x)
    {
        double ax = Math.Abs(x);
        ulong aix = B64.Bits(ax);
        if (aix < SmallBits)
            return Small(x, aix);
        if (aix > OverflowBits)
        {
            if (aix >= NotFiniteBits)
                return x + x; // nan Inf
            return Math.CopySign(double.PositiveInfinity, x);
        }
        // 100663296.5 = 100663296.0 + 0.5: round integer part of ax*s to nearest
        double v0 = Math.FusedMultiplyAdd(ax, InverseStep, 100663296.5);
        ulong jt = B64.Bits(v0);
        double t = B64.Value(jt & ~((1UL << 26) - 1)) - 100663296.0;
        long il = (long)((jt << 14) >> 40), jl = -il;
        if (aix > NegligibleBits)
            return Large(x, ax, t, il);
        return aix > MiddleBits ? Middle(x, ax, aix, t, il, jl) : Reduced(x, ax, t, il, jl);
    }

    // |x| < 0.25
    private static double Small(double x, ulong aix)
    {
        if (aix < TinyBits)
            return Math.FusedMultiplyAdd(x, 2.7755575615628914e-17, x);
        double x2 = x * x, x3 = x2 * x, x4 = x2 * x2,
            p = x3 * ((SmallCoefficients[0] + x2 * SmallCoefficients[1]) + x4 * ((SmallCoefficients[2] + x2 * SmallCoefficients[3]) + x4 * SmallCoefficients[4]));
        double e = x3 * SmallError, lb = x + (p - e), ub = x + (p + e);
        return lb == ub ? lb : Zero(x);
    }

    // 2^(i/4096) as th+tl, and 2^ie, for the integer i nearest to 4096 |x| / ln 2
    private static double Power(long i, out double tl, out long ie)
    {
        int i1 = (int)(i & 0x3f), i0 = (int)((i >> 6) & 0x3f);
        ie = i >> 12;
        double t0h = T0[(2 * i0) + 1], t0l = T0[2 * i0];
        double t1h = T1[(2 * i1) + 1], t1l = T1[2 * i1];
        double th = t0h * t1h;
        tl = t0h * t1l + t1h * t0l + Math.FusedMultiplyAdd(t0h, t1h, -th);
        return th;
    }

    // (exp(d) - 1)/d * d for the reduced argument
    private static double Tail(double d, double d2) =>
        d * ((ReducedCoefficients[0] + d * ReducedCoefficients[1]) + d2 * (ReducedCoefficients[2] + d * ReducedCoefficients[3]));

    // |x| > 36.7: exp(-|x|) has no part in the result
    private static double Large(double x, double ax, double t, long il)
    {
        double th = Power(il, out double tl, out long ie);
        double dx = (ax - Ln2High * t) + Ln2Low * t;
        double pp = Tail(dx, dx * dx);
        double scale = B64.Value((ulong)(1021 + ie) << 52);
        double rh = th, rl = tl + th * pp;
        rh *= Math.CopySign(1, x);
        rl *= Math.CopySign(1, x);
        double e = LargeError * th, lb = rh + (rl - e), ub = rh + (rl + e);
        if (lb == ub)
            return (lb * scale) * 2;
        th = ExpAccurate(ax, t, th, tl, out tl);
        th = DoubleDouble.FastTwoSum(th, tl, out tl);
        th *= Math.CopySign(1, x);
        tl *= Math.CopySign(1, x);
        ulong ml = (B64.Bits(tl) + 8) & (~0UL >> 12);
        th += tl;
        th *= 2;
        th *= scale;
        return ml <= AmbiguousTailUlps ? Database(x, th) : th;
    }

    // 5 < |x| <= 36.7
    private static double Middle(double x, double ax, ulong aix, double t, long il, long jl)
    {
        double th = Power(il, out double tl, out long ie);
        double dx = (ax - Ln2High * t) + Ln2Low * t, dx2 = dx * dx, mx = -dx;
        double pp = Tail(dx, dx2);
        int j1 = (int)(jl & 0x3f), j0 = (int)((jl >> 6) & 0x3f);
        long je = jl >> 12;
        double sp = B64.Value((ulong)(1022 + ie) << 52), sm = B64.Value((ulong)(1022 + je) << 52);
        double q0h = T0[(2 * j0) + 1], q1h = T1[(2 * j1) + 1], qh = q0h * q1h;
        th *= sp;
        tl *= sp;
        qh *= sm;
        double pm = mx * ((ReducedCoefficients[0] + mx * ReducedCoefficients[1]) + dx2 * (ReducedCoefficients[2] + mx * ReducedCoefficients[3]));
        double em = qh + qh * pm;
        double rh = th, rl = (tl - em) + th * pp;
        rh *= Math.CopySign(1, x);
        rl *= Math.CopySign(1, x);
        double e = MiddleError * rh, lb = rh + (rl - e), ub = rh + (rl + e);
        if (lb == ub)
            return lb;
        th = ExpAccurate(ax, t, th, tl, out tl);
        if (aix > SmallPartBits)
        {
            rh = th - qh;
            rl = ((th - rh) - qh) + tl;
        }
        else
        {
            qh = q0h * q1h;
            double q0l = T0[2 * j0], q1l = T1[2 * j1];
            double ql = q0h * q1l + q1h * q0l + Math.FusedMultiplyAdd(q0h, q1h, -qh);
            qh *= sm;
            ql *= sm;
            qh = ExpAccurate(-ax, -t, qh, ql, out ql);
            rh = th - qh;
            rl = (((th - rh) - qh) - ql) + tl;
        }
        return Round(x, rh, rl);
    }

    // 0.25 <= |x| <= 5
    private static double Reduced(double x, double ax, double t, long il, long jl)
    {
        double th = Power(il, out double tl, out long ie);
        double qh = Power(jl, out double ql, out long je);
        double sp = B64.Value((ulong)(1022 + ie) << 52), sm = B64.Value((ulong)(1022 + je) << 52);
        double dx = (ax - Ln2High * t) + Ln2Low * t, dx2 = dx * dx, mx = -dx;
        double pp = Tail(dx, dx2);
        th *= sp;
        tl *= sp;
        qh *= sm;
        ql *= sm;
        double pm = mx * ((ReducedCoefficients[0] + mx * ReducedCoefficients[1]) + dx2 * (ReducedCoefficients[2] + mx * ReducedCoefficients[3]));
        double fph = th, fpl = tl + th * pp;
        double fmh = qh, fml = ql + qh * pm;
        double rh = fph - fmh, rl = ((fph - rh) - fmh) - fml + fpl;
        rh *= Math.CopySign(1, x);
        rl *= Math.CopySign(1, x);
        double e = ReducedError * rh, lb = rh + (rl - e), ub = rh + (rl + e);
        if (lb == ub)
            return lb;
        th = ExpAccurate(ax, t, th, tl, out tl);
        qh = ExpAccurate(-ax, -t, qh, ql, out ql);
        rh = th - qh;
        rl = ((th - rh) - qh) - ql + tl;
        return Round(x, rh, rl);
    }

    // The signed result from the accurate rh+rl of |x|.
    private static double Round(double x, double rh, double rl)
    {
        rh = DoubleDouble.FastTwoSum(rh, rl, out rl);
        ulong ml = (B64.Bits(rl) + 8) & (~0UL >> 12);
        rh *= Math.CopySign(1, x);
        rl *= Math.CopySign(1, x);
        rh += rl;
        return ml <= AmbiguousTailUlps ? Database(x, rh) : rh;
    }

    private static double Zero(double x)
    {
        double x2 = x * x, x2l = Math.FusedMultiplyAdd(x, x, -x2);
        double y2 = x2 * (1.6059043837926057e-10 + x2 * (7.647161643548583e-13 + x2 * 2.8135131492069468e-15));
        double y1 = Polynomial(x2, x2l, ZeroCoefficients, ref y2);
        y1 = DoubleDouble.MultiplyDouble(x, y1, y2, out y2);
        y1 = Multiply(y1, y2, x2, x2l, out y2);
        double y0 = DoubleDouble.FastTwoSum(x, y1, out y1);
        y1 = DoubleDouble.FastTwoSum(y1, y2, out y2);
        y1 = B64.NudgePowerOfTwo(y1, y2);
        return y0 + y1;
    }

    private static double Database(double x, double f) =>
        B64.TryFind(Exceptions, Math.Abs(x), out double high, out double low) ? Math.CopySign(1, x) * high + Math.CopySign(1, x) * low : f;
}
