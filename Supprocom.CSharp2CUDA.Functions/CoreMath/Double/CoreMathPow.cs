/* Correctly-rounded power function for two binary64 values.

Copyright (c) 2022-2025 CERN and Inria
Authors: Tom Hubrecht and Paul Zimmermann

Copyright (c) 2022, 2023 CERN and Inria
Authors: Tom Hubrecht and Paul Zimmermann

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
// ported to C# from src/binary64/pow/pow.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.
// ported to C# from src/binary64/pow/pow.h at commit 441f0ee.
// Changed from CORE-MATH: pow(x, 0) and pow(1, y) are 1 for a signaling NaN too, as CUDA lists them.

using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathPow
{
    // UGG override: UGG7001
    // Why: these are the case bounds and error bounds of CORE-MATH's pow; with other values, the result is no longer correctly rounded.
    private const ulong
        SqrtTwoMantissa = 0x16a09e667f3bcdul, // sqrt(2) with the leading bit: larger mantissas are halved
        NegativeZeroBits = 0x8000000000000000ul; // -0

    // UGG override: UGG7001
    // Why: these are the exponent bounds of CORE-MATH's pow and of SecondPass.Exp's range; with other values, the result is no longer correctly rounded.
    private const int
        ExponentFieldMask = 0x7ff, // the eleven exponent bits
        SmallestExponentOfY = 0x36, // below it |y| is too small for the first phase
        LargestExponentOfY = 0x7f5, // from it on |y| is too large for the first phase
        ExpRangeExponent = 11; // Exp takes arguments below 2^11

    // UGG override: UGG7001
    // Why: these are the bounds and constants of CORE-MATH's pow; with other values, the result is no longer correctly rounded.
    private const double
        Underflow = -745.1332670341407, // below this logarithm the result rounds to zero
        NearUnderflow = -656.4652340719966, // below this the first phase can't decide
        NearOverflow = 709.7826672320183, // above this the first phase can't decide
        Overflow = 709.7827585515907, // above this logarithm the result is infinite
        InverseStep = 5909.278887481194, // 2^12/ln 2
        StepHigh = 0.0001692253858788929, // ln 2/2^12, high bits
        StepLow = 5.661735385366942e-21, // the next bits of ln 2/2^12
        Ln2High = 0.6931471805598903, // ln 2, high bits
        Ln2Low = 5.497923018708371e-14, // the next bits of ln 2
        NearOneCancel = 5.960464477539063e-08, // a low part this large relative to the high part is renormalized
        ErrorBound = 6.246867986000465e-20, // the relative error bound of the first phase
        CancelledErrorBound = 4.6485168145316e-18, // the same near x = 1
        EvenFrom = 9007199254740992.0, // from here every double is an even integer
        UnitMagnitude = 1.0; // |x| = 1 raised to any power has the magnitude 1

    /// <summary>x raised to y, correctly rounded.</summary>
    internal static double Pow(double x, double y)
    {
        if (!double.IsFinite(x) || !double.IsFinite(y))
        {
            if (double.IsNaN(x) || double.IsNaN(y))
                return Nan(x, y);
            if (double.IsInfinity(x))
                return OfInfinity(x, y);
            return ToInfinity(x, y);
        }
        double s = 1.0;
        double ax = x;
        if (x <= 0.0)
        {
            if (y == 0.0)
                return 1.0;
            if (x == 0.0)
                return OfZero(x, y);
            if (!IsInteger(y))
                return double.NaN;
            if (Math.Abs(y) < EvenFrom && ((long)y & 0x1) != 0)
                s = -1.0;
            ax = -x;
        }
        double result = First(ax, y, s, out bool decided);
        if (decided)
            return result;
        if (y == 1.0)
            return s * ax;
        if (y == 2.0)
            return ax * ax;
        if (y == 0.5)
            return Math.Sqrt(ax);
        if (y == 0.0)
            return 1.0;
        return Undecided(x, ax, y, s);
    }

    private static bool IsInteger(double x) => x == B64.RoundEven(x);

    private static double Nan(double x, double y)
    {
        if (double.IsNaN(x))
            return y == 0.0 ? 1.0 : x + y;
        return x == 1.0 ? 1.0 : y + y;
    }

    // x is +inf or -inf, y is not a NaN
    private static double OfInfinity(double x, double y)
    {
        if (x < 0)
        {
            if (double.IsPositiveInfinity(y))
                return y;
            if (double.IsNegativeInfinity(y))
                return 0.0;
            if (IsInteger(y) && !IsInteger(y * 0.5))
                return y < 0.0 ? -0.0 : double.NegativeInfinity;
        }
        if (y == 0.0)
            return 1.0;
        return y < 0.0 ? 0.0 : double.PositiveInfinity;
    }

    // y is +inf or -inf, x is finite
    private static double ToInfinity(double x, double y)
    {
        double ax = Math.Abs(x);
        if (ax == UnitMagnitude)
            return 1.0;
        return (ax < 1.0) == (y > 0) ? 0.0 : double.PositiveInfinity;
    }

    // x is +0 or -0, y is finite and not zero
    private static double OfZero(double x, double y)
    {
        bool odd = IsInteger(y) && !IsInteger(y * 0.5);
        double magnitude = y > 0.0 ? 0.0 : double.PositiveInfinity;
        return odd && B64.Bits(x) == NegativeZeroBits ? -magnitude : magnitude;
    }

    // The first phase, in double precision: the result when its error bound doesn't cross a rounding boundary.
    private static double First(double x, double y, double s, out bool decided)
    {
        bool cancel = Logarithm(x, out double lh, out double ll);
        int ey = (int)((B64.Bits(y) >> 52) & ExponentFieldMask);
        if (ey < SmallestExponentOfY || ey >= LargestExponentOfY)
            lh = ll = double.NaN;
        // y times lh+ll
        double rh = y * lh, t = Math.FusedMultiplyAdd(y, lh, -rh), rl = Math.FusedMultiplyAdd(y, ll, t);
        double resultHigh = Exponential(rh, rl, s, out double resultLow);
        double error = cancel ? CancelledErrorBound : ErrorBound;
        double low = resultHigh + Math.FusedMultiplyAdd(error, -resultHigh, resultLow);
        double high = resultHigh + Math.FusedMultiplyAdd(error, resultHigh, resultLow);
        decided = low == high;
        return high;
    }

    // log x as h+l; true when x is so close to 1 that the error bound is the larger one.
    private static bool Logarithm(double x, out double h, out double l)
    {
        ulong u = B64.Bits(x);
        ulong m = u & (~0UL >> 12);
        long e = (long)((u >> 52) & ExponentFieldMask);
        ulong bits;
        if (e != 0)
        {
            bits = m | (0x3fful << 52);
            m += 1UL << 52;
            e -= 0x3ff;
        }
        else
        {
            int k = BitOperations.LeadingZeroCount(m) - 11;
            e = -0x3fe - k;
            m <<= k;
            bits = m | (0x3fful << 52);
        }
        int c = m >= SqrtTwoMantissa ? 1 : 0;
        e += c;
        double ed = e;
        int i = (int)(m >> (44 + c));
        double t = B64.Value(bits - ((ulong)c << 52)); // halved when c is set
        double r = Reciprocals[i - 181];
        double l1 = Logarithms[2 * (i - 181)];
        double l2 = Logarithms[(2 * (i - 181)) + 1];
        double z = Math.FusedMultiplyAdd(r, t, -1.0);
        double th = Math.FusedMultiplyAdd(ed, Ln2High, l1);
        double tl = Math.FusedMultiplyAdd(ed, Ln2Low, l2);
        h = DoubleDouble.FastTwoSum(th, z, out l);
        l += tl;
        // log(1+z) - z
        double wh = z * z, wl = Math.FusedMultiplyAdd(z, z, -wh);
        double p45 = Math.FusedMultiplyAdd(LogCoefficients[5], z, LogCoefficients[4]);
        double p23 = Math.FusedMultiplyAdd(LogCoefficients[3], z, LogCoefficients[2]);
        double p01 = Math.FusedMultiplyAdd(LogCoefficients[1], z, LogCoefficients[0]);
        p23 = Math.FusedMultiplyAdd(p45, wh, p23);
        p01 = Math.FusedMultiplyAdd(p23, wh, p01);
        double ph = -0.5 * wh;
        double pl = Math.FusedMultiplyAdd(p01 * wh, z, -0.5 * wl);
        double previous = l;
        h = DoubleDouble.FastTwoSum(h, ph, out l);
        l += previous + pl;
        if (e == 0 && Math.Abs(l) > Math.Abs(h) * NearOneCancel)
        {
            h = DoubleDouble.FastTwoSum(h, l, out l);
            return true;
        }
        return false;
    }

    // s times exp(rh+rl) as the returned value plus low.
    private static double Exponential(double rh, double rl, double s, out double low)
    {
        if (double.IsNaN(rh) || rh > NearOverflow)
        {
            double large = rh > Overflow ? double.MaxValue * s : double.NaN;
            low = large;
            return large;
        }
        if (rh < NearUnderflow)
        {
            if (rh < Underflow)
            {
                low = double.Epsilon * (0.5 * s);
                return 0.0 * s;
            }
            low = double.NaN;
            return double.NaN;
        }
        double k = B64.RoundEven(rh * InverseStep);
        double zh = Math.FusedMultiplyAdd(StepHigh, -k, rh), zl = Math.FusedMultiplyAdd(StepLow, -k, rl);
        long n = (long)k;
        long m = (n >> 12) + 0x3ff;
        int i2 = (int)((n >> 6) & 0x3f);
        int i1 = (int)(n & 0x3f);
        double t1h = Powers1[2 * i2], t1l = Powers1[(2 * i2) + 1], t2h = Powers2[2 * i1], t2l = Powers2[(2 * i1) + 1];
        double eh = Multiply(t2h, t2l, t1h, t1l, out double el);
        double z = zh + zl;
        double q = Math.FusedMultiplyAdd(ExpCoefficients[4], z, ExpCoefficients[3]);
        q = Math.FusedMultiplyAdd(q, z, ExpCoefficients[2]);
        double h0 = Math.FusedMultiplyAdd(q, z, ExpCoefficients[1]);
        double h1 = z * h0, l1 = Math.FusedMultiplyAdd(z, h0, -h1);
        double qh = DoubleDouble.FastTwoSum(ExpCoefficients[0], h1, out double ql);
        ql += l1;
        eh = Multiply(eh, el, qh, ql, out el);
        double scale = B64.Value((ulong)m << 52) * s;
        low = el * scale;
        return eh * scale;
    }

    private static double Multiply(double ah, double al, double bh, double bl, out double low)
    {
        double high = ah * bh;
        double s = Math.FusedMultiplyAdd(ah, bh, -high);
        double t = Math.FusedMultiplyAdd(al, bh, s);
        low = Math.FusedMultiplyAdd(ah, bl, t);
        return high;
    }

    // s times e^(y log ax), ax > 0.
    private static double Undecided(double x, double ax, double y, double s)
    {
        if (ax == UnitMagnitude)
            return s;
        var power = Dint64.Multiply(Dint64.FromDouble(y), SecondPass.Log(Dint64.FromDouble(ax)));
        // Beyond Exp's range the result is far above the largest double or far below the smallest.
        if (power.Exponent >= ExpRangeExponent)
            return s * (power.Sign == 0 ? double.PositiveInfinity : 0.0);
        var value = SecondPass.Exp(power) with { Sign = s < 0.0 ? 1UL : 0UL };
        return SecondPass.TryRound(value, out var result)
            ? result
            : ThirdPass.Of(Float128Transcendental.Pow, x, y);
    }
}
