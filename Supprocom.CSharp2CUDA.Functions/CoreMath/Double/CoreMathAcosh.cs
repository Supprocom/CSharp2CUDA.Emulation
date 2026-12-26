/* Correctly-rounded inverse hyperbolic cosine function for the
   binary64 floating point format.

Copyright (c) 2023 Alexei Sibidanov.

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
SOFTWARE. */
// ported to C# from src/binary64/acosh/acosh.c at commit 441f0ee.

using static Supprocom.CSharp2CUDA.Functions.CoreMath.Double.CoreMathTableLog;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathAcosh
{
    // UGG override: UGG7001
    // Why: these are the interval ends and case bounds of CORE-MATH's acosh; with other values, the result is no longer correctly rounded.
    private const ulong
        NotFiniteBits = 0x7ff0000000000000ul, // infinity: NaN and every negative number are at or above it
        OneBits = 0x3ff0000000000000ul, // 1: the lower end of the domain
        NanAboveShifted = 0x7fful << 53, // infinity shifted left by one: larger values are NaN
        NearOneBits = 0x3ff1e83e425aee63ul, // 1.12: below it a series in x - 1 is used
        RootBits = 0x405bf00000000000ul, // 111.75: below it sqrt(x^2 - 1) is computed
        SeriesThreeBits = 0x4087100000000000ul, // 738: below it the series in 1/x^2 has four terms
        SeriesTwoBits = 0x40e0100000000000ul, // 32896: below it the series has three terms
        SeriesOneBits = 0x41ea000000000000ul, // 3.49e9: below it the series has two terms
        SquareBits = 0x4190000000000000ul, // 2^26: below it the accurate path computes x^2
        HugeBits = 0x4330000000000000ul, // 2^52: from here x + sqrt(x^2 - 1) is 2x
        ExponentFieldMask = 0x7ff, // the eleven exponent bits
        LargestExponentGap = 102, // a smaller low part this far below the result is looked up
        AmbiguousTailUlps = 15; // a low part this close to a rounding boundary needs the table of exceptions

    // UGG override: UGG7001
    // Why: these are the reduction constants and error bounds of CORE-MATH's acosh; with other values, the result is no longer correctly rounded.
    private const double
        RootError = 1.6305384234645282e-19, // the error bound where the root is computed
        SeriesThreeError = 1.9100592960584473e-19, // the error bound below 738
        SeriesTwoError = 1.7364175418713157e-19, // the error bound below 32896
        SeriesOneError = 1.7321823771350442e-19, // the error bound below 3.49e9
        LargeError = 1.8380614955418317e-19, // the error bound above
        Ln2High = 0.6931471805598903, // ln 2, high bits
        Ln2Low = 5.497923018708371e-14, // the next bits of ln 2
        InverseLn2 = 1.4426950408889634, // 1/ln 2
        HalfLn2High = 0.34657359027994517, // ln 2 / 2, high bits
        HalfLn2Middle = 2.7489615093542512e-14, // the next bits
        HalfLn2Low = -6.562349208892628e-28; // the bits after those

    /// <summary>The inverse hyperbolic cosine of x, correctly rounded.</summary>
    internal static double Acosh(double x)
    {
        ulong u = B64.Bits(x);
        if (u >= NotFiniteBits)
        {
            // +Inf, NaN or negative
            ulong aix = u << 1;
            return u == NotFiniteBits || aix > NanAboveShifted ? x + x : double.NaN;
        }
        if (u <= OneBits)
            return u == OneBits ? 0 : double.NaN;
        if (u < NearOneBits)
            return NearOne(x - 1);
        double g = Correction(x, u, out ulong bits, out int off, out double eps);
        int e = (int)(bits >> 52) - off;
        ulong fraction = bits & (~0UL >> 12);
        double ed = e;
        Index(fraction, out int i1, out int i2);
        double mantissa = B64.Value(fraction | (0x3fful << 52));
        double r = R1[i1] * R2[i2], dx = Math.FusedMultiplyAdd(r, mantissa, -1), dx2 = dx * dx;
        double f = dx2 * ((FastCoefficients[0] + dx * FastCoefficients[1]) + dx2 * ((FastCoefficients[2] + dx * FastCoefficients[3]) + dx2 * FastCoefficients[4]));
        double lh = (L1[(2 * i1) + 1] + L2[(2 * i2) + 1]) + Ln2High * ed;
        double t1 = (Ln2Low * ed) + (L1[2 * i1] + L2[2 * i2]);
        double t2 = f + t1;
        double t3 = g + t2;
        double ll = dx + t3;
        double lb = lh + (ll - eps), ub = lh + (ll + eps);
        return lb == ub ? lb : Refine(x, InverseLn2 * lb);
    }

    // acosh x = log(y) + g for the y with the returned bits and the exponent offset off; eps is the error bound.
    private static double Correction(double x, ulong u, out ulong bits, out int off, out double eps)
    {
        bits = u;
        off = 0x3fe;
        if (u < RootBits)
        {
            off = 0x3ff;
            double x2h = x * x, wh = x2h - 1, wl = Math.FusedMultiplyAdd(x, x, -x2h);
            double sh = Math.Sqrt(wh), ish = 0.5 / wh, sl = (wl - Math.FusedMultiplyAdd(sh, sh, -wh)) * (sh * ish);
            double th = DoubleDouble.FastTwoSum(x, sh, out double tl);
            tl += sl;
            bits = B64.Bits(th);
            eps = RootError;
            return tl / th;
        }
        double z = 1 / (x * x);
        if (u < SeriesThreeBits)
        {
            eps = SeriesThreeError;
            return 1.8438554824029686e-20 + z * (-0.2500000000000051 + z * (-0.09374999970827397 + z * -0.052088933292329824));
        }
        if (u < SeriesTwoBits)
        {
            eps = SeriesTwoError;
            return -1.0150310783512001e-20 + z * (-0.24999999999990108 + z * -0.09375014351472541);
        }
        if (u < SeriesOneBits)
        {
            eps = SeriesOneError;
            return 1.0007109452477697e-20 + z * -0.25000000008663337;
        }
        eps = LargeError;
        return 0;
    }

    // z = x - 1 below 0.12: sqrt(2z) times a series
    private static double NearOne(double z)
    {
        double iz = (-0.25) / z, zt = 2 * z;
        double sh = Math.Sqrt(zt), sl = Math.FusedMultiplyAdd(sh, sh, -zt) * (sh * iz);
        double z2 = z * z, z4 = z2 * z2;
        double p = NearCoefficients[0] + z * (((NearCoefficients[1] + z * NearCoefficients[2]) + z2 * (NearCoefficients[3] + z * NearCoefficients[4]))
            + z4 * ((NearCoefficients[5] + z * NearCoefficients[6]) + z2 * (NearCoefficients[7] + z * NearCoefficients[8])));
        double ds = Math.FusedMultiplyAdd(sh * z, p, sl);
        double eps = ds * 8.881784197001252e-16 - 4.930380657631324e-32 * sh;
        double lb = sh + (ds - eps), ub = sh + (ds + eps);
        return lb == ub ? lb : NearOneAccurately(z, sh, sl);
    }

    private static double NearOneAccurately(double z, double sh, double sl)
    {
        double y2 = z * (NearTail[0] + z * (NearTail[1] + z * (NearTail[2] + z * (NearTail[3] + z * (NearTail[4] + z * (NearTail[5]))))));
        double y1 = PolynomialBySums(z, 0, NearAccurateCoefficients, ref y2);
        y1 = DoubleDouble.MultiplyByDouble(y1, y2, z, out y2);
        double y0 = DoubleDouble.FastTwoSum(1, y1, out y1);
        y1 += y2;
        y0 = DoubleDouble.MultiplyNormalized(y0, y1, sh, sl, out y1);
        return y0 + y1;
    }

    // (xh + xl) + (ch + cl) with the error of xh + ch taken exactly whatever their sizes are.
    private static double AddTail(double xh, double xl, double ch, double cl, out double low)
    {
        double s = DoubleDouble.TwoSum(xh, ch, out low);
        low += xl + cl;
        return s;
    }

    // x + sqrt(x^2 - 1) as zh+zl; huge is 1 when the factor 2 of 2x goes into the exponent.
    private static double Argument(double x, out double zl, out int huge)
    {
        ulong u = B64.Bits(x);
        double zh;
        huge = 0;
        if (u < SquareBits)
        {
            double x2h = x * x, x2l = Math.FusedMultiplyAdd(x, x, -x2h);
            double wh = x2h - 1;
            wh = DoubleDouble.FastTwoSum(wh, x2l, out double wl);
            double root = Math.Sqrt(wh),
                rest = (wl - Math.FusedMultiplyAdd(root, root, -wh)) / (2.0 * root);
            zh = DoubleDouble.FastTwoSum(x, root, out zl);
            zl += rest;
            zh = DoubleDouble.FastTwoSum(zh, zl, out zl);
        }
        else if (u < HugeBits)
        {
            zh = 2 * x;
            zl = -0.5 / x;
        }
        else
        {
            zh = x;
            zl = 0;
            huge = 1;
        }
        return zh;
    }

    private static double Refine(double x, double a)
    {
        double zh = Argument(x, out double zl, out int huge);
        ulong bits = B64.Bits(zh);
        int e = (int)(bits >> 52) - 0x3ff + huge;
        double mantissa = B64.Value((bits & (~0UL >> 12)) | (0x3fful << 52));
        double ed = e;
        double el2 = HalfLn2Low * ed, el1 = HalfLn2Middle * ed, el0 = HalfLn2High * ed;
        Parts p = Split(Logarithms, a, ed, mantissa);
        double l0 = p.L0 + el0;
        double xh = p.Xh, xl = p.Xl;
        if (zl != 0.0)
            xl += p.Th * B64.Value(B64.Bits(zl) - (ulong)((long)e << 52));
        xh = AddTail(xh, xl, p.Sh, p.Sl, out xl);
        double sl = xh * (RefineTail[0] + xh * (RefineTail[1] + xh * RefineTail[2]));
        double sh = PolynomialBySums(xh, xl, RefineCoefficients, ref sl);
        sh = DoubleDouble.MultiplyNormalized(xh, xl, sh, sl, out sl);
        sh = AddTail(sh, sl, el1, el2, out sl);
        sh = AddTail(sh, sl, p.L1, p.L2, out sl);
        double v0 = DoubleDouble.FastTwoSum(l0, sh, out double v2);
        double v1 = DoubleDouble.FastTwoSum(v2, sl, out v2);
        v0 *= 2;
        v1 *= 2;
        v2 *= 2;
        v1 = B64.NudgePowerOfTwo(v1, v2);
        ulong t = B64.Bits(v1);
        ulong er = (t + 7) & (~0UL >> 12), de = ((B64.Bits(v0) >> 52) & ExponentFieldMask) - ((t >> 52) & ExponentFieldMask);
        double result = v0 + v1;
        return de > LargestExponentGap || er < AmbiguousTailUlps ? Database(x, result) : result;
    }

    private static double Database(double x, double f) =>
        B64.TryFind(Exceptions, x, out double high, out double low) ? high + low : f;
}
