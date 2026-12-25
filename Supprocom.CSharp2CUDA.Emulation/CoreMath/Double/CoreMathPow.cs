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
// ported to C# from src/binary64/pow/pow.c at commit 441f0ee.
// ported to C# from src/binary64/pow/pow.h at commit 441f0ee.
// ported to C# from src/binary64/pow/dint.h at commit 441f0ee.

using System.Diagnostics;
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

internal static partial class CoreMathPow
{
    // UGG override: UGG7001
    // Why: these are the case bounds and error bounds of CORE-MATH's pow; with other values, the result is no longer correctly rounded.
    private const ulong
        SqrtTwoMantissa = 0x16a09e667f3bcdul, // sqrt(2) with the leading bit: larger mantissas are halved
        NegativeZeroBits = 0x8000000000000000ul, // -0
        OneShifted = 0x7fe0000000000000ul, // 1 without the sign bit, shifted left by one
        MantissaTop = 1ul << 54, // an exact result fits below it
        SubnormalUlps = 14, // the error bound of the second phase for subnormal results, in units of its last place
        NormalUlps = 28, // the same for normal results
        SubnormalWindow = 2 * SubnormalUlps, // both sides of the subnormal bound
        NormalWindow = 2 * NormalUlps, // both sides of the normal bound
        OddUnit = 1, // the odd mantissa of a power of two
        ThirdPhaseUlps = 60; // the error bound of the third phase

    // UGG override: UGG7001
    // Why: these are the exponent and exactness bounds of CORE-MATH's pow; with other values, the result is no longer correctly rounded.
    private const int
        ExponentFieldMask = 0x7ff, // the eleven exponent bits
        SpareBits = 11, // the bits above a 53-bit mantissa in 64
        BitStep = 1, // the exponent is taken one bit at a time
        SmallestExponentOfY = 0x36, // below it |y| is too small for the first phase
        LargestExponentOfY = 0x7f5, // from it on |y| is too large for the first phase
        LargestExactPower = 34, // no larger integer power of an odd number above 1 is exact
        LargestExactOddPower = 33, // the same where the power must fit in a double
        SmallestExactShift = -5, // y with more fraction bits gives no exact result
        LowestResultExponent = -1074, // the exponent of the smallest double
        HighestResultExponent = 1024, // 2^1024 is too large
        LowestNormalExponent = -1022, // results with a smaller exponent are subnormal
        DeepUnderflowExponent = -1075, // results with a smaller exponent round to zero
        ShiftTooLarge = 12, // a larger shift of a power of two is out of range
        OverflowPhaseExponent = 10, // the third phase's logarithm from 2^10 on is an overflow or underflow
        NearOneExponent = -56; // the third phase's logarithm below 2^-56 gives a result next to 1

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
        UnitMagnitude = 1.0; // |x| = 1 raised to an infinity is 1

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
        return Second(x, ax, y, s);
    }

    private static bool IsInteger(double x) => x == B64.RoundEven(x);

    private static bool IsSignaling(double x) => (B64.Bits(x) & (1UL << 51)) == 0;

    private static double Nan(double x, double y)
    {
        if (double.IsNaN(x))
            return y == 0.0 && !IsSignaling(x) ? 1.0 : x + y;
        return x == 1.0 && !IsSignaling(y) ? 1.0 : y + y;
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

    // The second phase, in 128 bits, with the exact results found apart.
    private static double Second(double x, double ax, double y, double s)
    {
        PowDint r = CoreMathPowDint.Log(FromDouble(ax));
        r = PowDint.MultiplyByHigh(r, FromDouble(y));
        r = CoreMathPowDint.Exp(r);
        if (r.Exponent < DeepUnderflowExponent)
            return 0.5 * (s * double.Epsilon);
        bool decided;
        if (r.Exponent < LowestNormalExponent)
        {
            int ex = (int)-(1022 + r.Exponent);
            ulong m = (r.Low >> (10 + ex)) | (r.High << (54 - ex));
            decided = m + SubnormalUlps > SubnormalWindow;
        }
        else
        {
            ulong lo = (r.Low >> 10) | (r.High << 54);
            decided = lo + NormalUlps > NormalWindow;
        }
        r = r with { Sign = s < 0 ? 1UL : 0UL };
        if (decided)
            return CoreMathPowDint.ToDouble(r);
        if (TryExact(x, y, r, IsExact(ax, y), out double exact))
            return exact;
        return Third(x, ax, y, s);
    }

    // The exponent and mantissa of a finite double other than zero, with the mantissa's leading bit at the top.
    private static PowDint FromDouble(double b)
    {
        ulong u = B64.Bits(b);
        long e = (long)((u >> 52) & ExponentFieldMask);
        ulong m = (u & (~0UL >> 12)) + (e != 0 ? 1UL << 52 : 0);
        int t = BitOperations.LeadingZeroCount(m);
        return new PowDint(new UInt128(m << t, 0), e - 0x3ff - (t > SpareBits ? t - 12 : 0), b < 0.0 ? 1UL : 0UL);
    }

    private static double Third(double x, double ax, double y, double s)
    {
        PowDint dx = FromDouble(ax), dy = FromDouble(y);
        Qint r = CoreMathPowQint.Log(new Qint(dx.R, 0, dx.Exponent, 0));
        r = Qint.Multiply41(r, new Qint(dy.R, 0, dy.Exponent, dy.Sign));
        if (r.Exponent >= OverflowPhaseExponent)
            return r.Sign == 0 ? double.PositiveInfinity : 0.0;
        Qint z = CoreMathPowQint.Exp(r);
        ulong r1 = (z.Hh << 54) | (z.Hl >> 10);
        ulong r2 = (z.Hl << 54) | (z.Lh >> 10);
        ulong r3 = (z.Lh << 54) | (z.Ll >> 10);
        bool decided = !((r1 == 0 && r2 == 0 && r3 <= ThirdPhaseUlps) ||
                         (~r1 == 0 && ~r2 == 0 && r3 + (2 * ThirdPhaseUlps) <= ThirdPhaseUlps));
        if (decided)
            return CoreMathPowQint.ToDouble(z with { Sign = s < 0 ? 1UL : 0UL, Rl = new UInt128(z.Lh, z.Ll & (~0UL << 10)) });
        if (r.Exponent < NearOneExponent)
            return r.Sign == 0 ? 1.0 + 7.888609052210118e-31 : 1.0 - 7.888609052210118e-31;
        // CORE-MATH stops the program here: it knows of no such x and y.
        throw new UnreachableException($"A worst case of pow that CORE-MATH doesn't know of: x = {x:R}, y = {y:R}.");
    }

    // The odd mantissa and the exponent of x other than zero: |x| = m * 2^e.
    private static void Extract(double x, out long e, out ulong m)
    {
        ulong u = B64.Bits(x);
        e = (long)((u >> 52) & ExponentFieldMask);
        m = (u & (~0UL >> 12)) + (e != 0 ? 1UL << 52 : 0);
        int t = BitOperations.TrailingZeroCount(m);
        m >>= t;
        e = e + t - (0x433 - (e == 0 ? 1 : 0));
    }

    // value times 2^e, in two steps so that neither factor is out of range.
    private static double TimesPowerOfTwo(double value, long e)
    {
        if ((e & 0x1) != 0)
            value *= 2.0;
        double factor = B64.Value(((ulong)((e >> 1) + 0x3ff) & ExponentFieldMask) << 52);
        return value * factor * factor;
    }

    // Results that are exactly representable or exactly between two doubles; z is the second phase's approximation.
    private static bool TryExact(double x, double y, in PowDint z, bool known, out double r)
    {
        r = 0;
        long sign = z.Sign != 0 ? -1 : 1;
        Extract(x, out long e, out ulong m);
        if (m == OddUnit)
            return TryPowerOfTwo((double)e * y, z.Sign != 0, out r);
        if (y < 0.0 || y > LargestExactPower)
            return false;
        Extract(y, out long f, out ulong n);
        if (n > LargestExactPower || f < SmallestExactShift)
            return false;
        if (f < 0)
            return TryRoot(e, n, (int)f, z, known, out r);
        ulong t = n << (int)f;
        long k = 1;
        while (t != 0)
        {
            if ((t & 0x1) != 0)
            {
                Int128 product = (Int128)m * k;
                if (product > long.MaxValue)
                    return false;
                k = (long)product;
            }
            t >>= BitStep;
            if (t != 0)
            {
                UInt128 square = (UInt128)m * m;
                if (square > ulong.MaxValue)
                    return false;
                m = (ulong)square;
            }
        }
        if ((ulong)k >= MantissaTop)
            return false;
        r = TimesPowerOfTwo(k * sign, (long)((ulong)e * (n << (int)f)));
        return true;
    }

    // (2^e)^y = 2^(e*y) when e*y is an integer
    private static bool TryPowerOfTwo(double g, bool negative, out double r)
    {
        r = 0;
        if (!IsInteger(g))
            return false;
        if (g <= DeepUnderflowExponent)
            r = negative ? -0.0 : 0.0;
        else if (HighestResultExponent <= g)
            r = negative ? double.NegativeInfinity : double.PositiveInfinity;
        else
            r = TimesPowerOfTwo(negative ? -1.0 : 1.0, (long)g);
        return true;
    }

    // y = n / 2^-f: the second phase's result rounded to 54 bits, when it can be exact.
    private static bool TryRoot(long e, ulong n, int f, in PowDint z, bool known, out double r)
    {
        r = 0;
        if ((e & (long)(~0UL >> (64 + f))) != 0)
            return false;
        long g = (long)((ulong)(e >> -f) * n);
        long high = z.Exponent - 53;
        long k = (long)((z.High >> 10) + ((z.High >> 9) & 0x1));
        if (!known)
        {
            int count = BitOperations.LeadingZeroCount((ulong)k);
            var d = new PowDint(new UInt128((ulong)k << count, 0), high + 63 - count, 1 - z.Sign);
            d = PowDint.Add(z, d);
            d = d with { Exponent = d.Exponent + 116 };
            if (PowDint.CompareMagnitude(d, z) >= 0)
                return false;
        }
        if (high > g)
            return false;
        int shift = (int)(g - high);
        if ((k & ~(~1L << shift)) != 1L << shift)
            return false;
        r = TimesPowerOfTwo((k >> shift) * (z.Sign != 0 ? -1L : 1L), g);
        return true;
    }

    // Whether x^y, x > 0, is exactly a double or the middle between two.
    private static bool IsExact(double x, double y)
    {
        ulong v = B64.Bits(x), w = B64.Bits(y);
        if ((v << 1) != OneShifted && (w << 22) != 0)
            return false;
        if ((v << 1) == OneShifted)
            return true;
        Extract(x, out long e, out ulong m);
        if (y >= 0 && IsInteger(y))
            return IsExactPower(e, m, y);
        Extract(y, out long f, out ulong n);
        return y < 0 ? IsExactReciprocal(e, m, f, n) : IsExactRoot(e, m, f, n);
    }

    private static bool IsExactPower(long e, ulong m, double y)
    {
        if (m == OddUnit)
            return y <= -LowestResultExponent && LowestResultExponent <= y * e && y * e < HighestResultExponent;
        if (LargestExactOddPower < y)
            return false;
        int n = (int)y;
        if (m > LargestBase[n])
            return false;
        ulong my = m * m;
        for (int i = 2; i < n; i++)
            my = my * m;
        long bits = 64 - BitOperations.LeadingZeroCount(my);
        long ez = e * n + bits;
        if (ez <= LowestResultExponent || HighestResultExponent < ez)
            return false;
        return e * n >= LowestResultExponent;
    }

    // y < 0: only a power of two has an exact reciprocal power
    private static bool IsExactReciprocal(long e, ulong m, long f, ulong n)
    {
        if (m != OddUnit)
            return false;
        long ez;
        if (f >= 0)
        {
            ez = f < ShiftTooLarge ? (long)(((ulong)-(long)n * (ulong)e) << (int)f) : HighestResultExponent;
        }
        else
        {
            int t = BitOperations.TrailingZeroCount(e);
            if (-f > t)
                return false;
            ez = (long)((ulong)(-e >> (int)-f) * n);
        }
        return LowestResultExponent <= ez && ez < HighestResultExponent;
    }

    // y > 0 not an integer: x must be a 2^-f-th power
    private static bool IsExactRoot(long e, ulong m, long f, ulong n)
    {
        while (f++ != 0)
        {
            if ((e & 1) != 0)
                return false;
            e = e / 2;
            double dm = m;
            double s = B64.RoundEven(Math.Sqrt(dm));
            if (s * s != dm)
                return false;
            m = (ulong)s;
        }
        if (m > OddUnit)
        {
            if (LargestExactOddPower < n)
                return false;
            if (m > LargestBase[(int)n])
                return false;
        }
        ulong my = m, left = n;
        while (left-- > 1)
            my = my * m;
        int bits = 64 - BitOperations.LeadingZeroCount(my);
        return LowestResultExponent <= e * (int)n && e * (int)n + bits <= HighestResultExponent;
    }
}
