/* Correctly rounded e^x-1 function for binary64 values.

Copyright (c) 2024 Alexei Sibidanov.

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
// ported to C# from src/binary64/expm1/expm1.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

internal static partial class CoreMathExpm1
{
    // UGG override: UGG7001
    // Why: these are the interval ends, case bounds and step counts of CORE-MATH's expm1; with other values, the result is no longer correctly rounded.
    private const ulong
        PolynomialRangeBits = 0x3fd0000000000000ul, // 0.25: below it a polynomial is used without reduction
        TinyInputBits = 0x3ca0000000000000ul, // 2^-53: below it e^x - 1 rounds like x + x*x/2
        OverflowBits = 0x40862e42fefa39f0ul, // 709.78: e^x is larger than the largest double
        NaNAboveBits = 0x7ff0000000000000ul, // infinity: larger magnitudes are NaN
        NearMinusOneBits = 0xc0425e4f7b2737faul, // -36.74: from here down the result is next to -1
        MinusOneBits = 0xc042b708872320e2ul, // -37.43: from here down the result rounds like -1 + 2^-55
        AmbiguousTailUlps = 8, // a low part this close to a rounding boundary needs the table of exceptions
        ExponentFieldMask = 0x7ff; // the eleven exponent bits

    // UGG override: UGG7001
    // Why: these are the interval ends, case bounds and step counts of CORE-MATH's expm1; with other values, the result is no longer correctly rounded.
    private const int
        LastNeighbour = 1, // the table result is one ulp below, at, or one above the computed one
        LastSplitExponent = 75, // from 2^75 on, the -1 has no effect
        LastAccurateSplitExponent = 104, // the same for the accurate path, from 2^104 on
        LargeExponent = 53; // from 2^53 on, the power of two is the larger term

    // UGG override: UGG7001
    // Why: these are the interval ends, case bounds and step counts of CORE-MATH's expm1; with other values, the result is no longer correctly rounded.
    private const double
        Ln2High = 0.00016922538588914904, // ln 2/2^12, high bits
        Ln2Low = 1.0256140314162804e-14, // the next bits of ln 2/2^12
        Ln2Lowest = 3.2042720746546034e-31, // the bits after those
        AccurateRangeSmall = 0.25; // the same bound for the accurate path

    /// <summary>e raised to x, minus 1, correctly rounded.</summary>
    internal static double Expm1(double x)
    {
        B64 ix = new() { f = x };
        ulong aix = ix.u & (~(ulong)0 >> 1);
        if (aix < PolynomialRangeBits)
        { // |x| < 0.25
          // |x| < 2^-LargeExponent
            if (aix < TinyInputBits)
                return aix == 0 ? x : Math.FusedMultiplyAdd(5.551115123125783e-17, Math.Abs(x), x);
            return Expm1Small(x);
        }
        // Above 709.78 (also NaN and infinity) the result needs no computation.
        if (aix >= OverflowBits && ((ix.u >> 63) == 0 || aix > NaNAboveBits))
            return B64.ExponentialOutOfRange(x);
        if (ix.u >= NearMinusOneBits)
        {
            // x <= -36.7368005696771
            if (ix.u >= MinusOneBits) // x <= -37.42994775023705
                return -1.0 + 2.7755575615628914e-17;
            return (36.7368005696771 + x + 6.739832990259606e-16) * 8.008566259537294e-17 - 0.9999999999999999;
        }
        return Expm1Large(x);
    }

    private static double Expm1Small(double x)
    {
        double sx = 128.0 * x, fx = B64.RoundEven(sx), z = sx - fx, z2 = z * z;
        int i = (int)fx;
        double th = Tz[(2 * (i + 32)) + 1], tl = Tz[2 * (i + 32)];

        double fh = z * SmallCoefficients[0], fl = z2 * ((SmallCoefficients[1] + z * SmallCoefficients[2]) + z2 * (SmallCoefficients[3] + z * (SmallCoefficients[4] + z * SmallCoefficients[5])));
        double e0 = 4.404571325722362e-20, eps = z2 * e0 + 4.930380657631324e-32;
        double rl, rh = DoubleDouble.FastTwoSum(th, fh, out rl); rl += tl + fl;
        fh = DoubleDouble.Multiply(th, tl, fh, fl, out fl);
        fh = DoubleDouble.FastSum(rh, rl, fh, fl, out fl);
        double ub = fh + (fl + eps), lb = fh + (fl - eps);
        if (ub != lb) return Expm1Accurate(x);
        return lb;
    }

    private static double Expm1Large(double x)
    {
        const double s = 5909.278887481194; // s approximates 2^12/log(2)
        double t = B64.RoundEven(x * s);
        long jt = (long)t; int i0 = (int)((jt >> 6) & 0x3f), i1 = (int)(jt & 0x3f); long ie = jt >> 12;
        double t0h = T0[(2 * i0) + 1], t0l = T0[2 * i0];
        double t1h = T1[(2 * i1) + 1], t1l = T1[2 * i1];
        double tl, th = DoubleDouble.Multiply(t0h, t0l, t1h, t1l, out tl);
        const double l2h = Ln2High, l2l = Ln2Low;
        double dx = (x - l2h * t) + l2l * t, dx2 = dx * dx;

        double p = (FastCoefficients[0] + dx * FastCoefficients[1]) + dx2 * (FastCoefficients[2] + dx * FastCoefficients[3]);
        double fh = th, tx = th * dx, fl = tl + tx * p;
        double eps = 1.64e-19 * th;
        B64 off = new() { u = (ulong)(2048 + 1023 - ie) << 52 };
        double e;
        if (ie < LargeExponent)
        {
            fh = DoubleDouble.FastTwoSum(off.f, fh, out e);
        }
        else
        {
            if (ie < LastSplitExponent)
            {
                fh = DoubleDouble.FastTwoSum(fh, off.f, out e);
            }
            else
                e = 0;
        }
        fl += e;
        double ub = fh + (fl + eps), lb = fh + (fl - eps);
        if (ub != lb) return Expm1Accurate(x);
        return B64.Ldexp(lb, ie);
    }

    private static double Expm1Accurate(double x)
    {
        B64 ix = new() { f = x };
        return Math.Abs(x) < AccurateRangeSmall ? Expm1AccurateSmall(x) : Expm1AccurateLarge(x);
    }

    private static double Expm1AccurateSmall(double x)
    {
        B64 ix = new() { f = x };



        double fl = x * (AccurateTail[0] + x * (AccurateTail[1] + x * (AccurateTail[2] + x * (AccurateTail[3] + x * (AccurateTail[4] + x * (AccurateTail[5]))))));
        double fh = DoubleDouble.PolynomialByDouble(x, AccurateSmall, ref fl);
        fh = DoubleDouble.MultiplyDouble(x, fh, fl, out fl);
        fh = DoubleDouble.MultiplyDouble(x, fh, fl, out fl);
        fh = DoubleDouble.MultiplyDouble(x, fh, fl, out fl);
        double hx = 0.5 * x, x2h = x * hx, x2l = Math.FusedMultiplyAdd(x, hx, -x2h);
        fh = DoubleDouble.FastSum(x2h, x2l, fh, fl, out fl);
        double v2, v0 = DoubleDouble.FastTwoSum(x, fh, out v2), v1 = DoubleDouble.FastTwoSum(v2, fl, out v2);
        v0 = DoubleDouble.FastTwoSum(v0, v1, out v1);
        v1 = DoubleDouble.FastTwoSum(v1, v2, out v2);
        ix.f = v1;
        if ((ix.u & (~(ulong)0 >> 12)) == 0)
        {
            if ((ix.u << 1) == 0) return Expm1Database(x, v0);
            B64 v = new() { f = v2 };
            ulong step = ((ulong)(((long)ix.u >> 63) ^ ((long)v.u >> 63)) << 1) + 1;
            ix.u += step;
            v1 = ix.f;
        }
        return v0 + v1;
    }

    private static double Expm1AccurateLarge(double x)
    {
        B64 ix = new() { f = x };
        const double s = 5909.278887481194;
        double t = B64.RoundEven(x * s);
        long jt = (long)t; int i0 = (int)((jt >> 6) & 0x3f), i1 = (int)(jt & 0x3f); long ie = jt >> 12;
        double t0h = T0[(2 * i0) + 1], t0l = T0[2 * i0];
        double t1h = T1[(2 * i1) + 1], t1l = T1[2 * i1];
        double tl, th = DoubleDouble.Multiply(t0h, t0l, t1h, t1l, out tl);

        const double l2h = Ln2High, l2l = Ln2Low, l2ll = Ln2Lowest;
        double dx = x - l2h * t, dxl = l2l * t, dxll = l2ll * t + Math.FusedMultiplyAdd(l2l, t, -dxl);
        double dxh = dx + dxl; dxl = (dx - dxh) + dxl + dxll;
        double fl, fh = Opolydd(dxh, dxl, AccurateLarge, out fl);
        fh = DoubleDouble.Multiply(dxh, dxl, fh, fl, out fl);
        fh = DoubleDouble.Multiply(fh, fl, th, tl, out fl);
        fh = DoubleDouble.FastSum(th, tl, fh, fl, out fl);
        B64 off = new() { u = (ulong)(2048 + 1023 - ie) << 52 };
        double e;
        if (ie < LargeExponent)
            fh = DoubleDouble.FastTwoSum(off.f, fh, out e);
        else
        {
            if (ie < LastAccurateSplitExponent)
                fh = DoubleDouble.FastTwoSum(fh, off.f, out e);
            else
                e = 0;
        }
        fl += e;
        fh = DoubleDouble.FastTwoSum(fh, fl, out fl);
        ix.f = fl;
        ulong d = (ix.u + 8) & (~(ulong)0 >> 12);
        if (d <= AmbiguousTailUlps) fh = Expm1Database(x, fh);
        fh = B64.Ldexp(fh, ie);
        return fh;
    }

    private static double Expm1Database(double x, double f)
    {
        B64 ix = new() { f = x };
        int a = 0, b = Exceptions.Length - 1, m = (a + b) / 2;
        while (a <= b)
        {
            if (BitConverter.DoubleToUInt64Bits(Exceptions[m]) < ix.u)
            {
                a = m + 1;
            }
            else if (BitConverter.DoubleToUInt64Bits(Exceptions[m]) == ix.u)
            {

                const ulong s = 0x300e81651cul;
                B64 jf = new() { f = f }, dr = new() { u = ((s >> m) << 63) | (((jf.u >> 52) & ExponentFieldMask) - 54) << 52 };
                ulong t = (ExceptionBits[m >> 5] >> ((m << 1) & 63)) & 3;
                for (int k = -1; k <= LastNeighbour; k++)
                {
                    B64 r = new() { u = jf.u + (ulong)k };
                    if ((r.u & 3) == t) return r.f + dr.f;
                }
                break;
            }
            else
            {
                b = m - 1;
            }
            m = (a + b) >> 1;
        }
        return f;
    }

    // The polynomial with double-double coefficients c, pairs of high and low part, at xh+xl.
    private static double Opolydd(double xh, double xl, ReadOnlySpan<double> c, out double l)
    {
        int i = (c.Length / 2) - 1;
        double ch = c[2 * i], cl = c[(2 * i) + 1];
        while (--i >= 0)
        {
            ch = DoubleDouble.Multiply(xh, xl, ch, cl, out cl);
            ch = DoubleDouble.FastSum(c[2 * i], c[(2 * i) + 1], ch, cl, out cl);
        }
        l = cl;
        return ch;
    }

}
