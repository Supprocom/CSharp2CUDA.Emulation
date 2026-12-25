/* Correctly-rounded Euclidean distance function (hypot) for binary64 values.

Copyright (c) 2022-2026 Alexei Sibidanov <sibid@uvic.ca>.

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
// ported to C# from src/binary64/hypot/hypot.c at commit 441f0ee.

using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

internal static partial class CoreMathHypot
{
    // UGG override: UGG7001
    // Why: these are the exponent cases, rounding bounds and step counts of CORE-MATH's hypot; with other values, the result is no longer correctly rounded.
    private const ulong
        ExponentMask = 0x7fful << 52, // the exponent field, all ones for infinity and NaN
        LargestExponentGap = 27ul << 52, // beyond 2^27 the smaller argument only decides the rounding
        HiddenBit = 1ul << 52, // the leading bit of a normal mantissa
        NextBinade = 1ul << 53, // the first mantissa of the next binade
        MidpointWindow = 0, // the reduced low part is this when it's next to a midpoint
        LowestSafeTail = 0x39b0000000000000ul, // a smaller low part is too close to zero for the fast path
        QuietNanTop = 0xfff, // the sign-less top twelve bits of a quiet NaN after the shift
        HighestSafeTail = 0x3c9fffffffffff80ul; // a larger low part is too close to half an ulp

    // UGG override: UGG7001
    // Why: these are the step count and guard bits of CORE-MATH's hypot; with other values, the result is no longer correctly rounded.
    private const int
        StepsBack = 3, // how far below the first estimate the search starts
        GuardBits = 2; // the extra low bits of the mantissas in the integer square

    /// <summary>The square root of x*x + y*y, correctly rounded, without overflow or underflow on the way.</summary>
    internal static double Hypot(double x, double y)
    {
        ulong xi = BitConverter.DoubleToUInt64Bits(x), yi = BitConverter.DoubleToUInt64Bits(y);
        ulong ex = xi & ExponentMask, ey = yi & ExponentMask;
        x = Math.Abs(x);
        y = Math.Abs(y);
        if (ex == ExponentMask || ey == ExponentMask)
            return NotFinite(xi, yi, x, y);
        double u = x > y ? x : y, v = x > y ? y : x;
        ulong xd = BitConverter.DoubleToUInt64Bits(u), yd = BitConverter.DoubleToUInt64Bits(v);
        ey = yd;
        if (ey >> 52 == 0)
        {
            // y is subnormal
            if (ey == 0)
                return u;
            if (xd >> 52 == 0) // x is subnormal too
                return Subnormal(xd, ey);
            int nz = BitOperations.LeadingZeroCount(ey);
            ey <<= nz - 11;
            ey &= ~0UL >> 12;
            ey -= (ulong)(nz - 12L) << 52;
            yd = ey;
        }
        if (xd - yd > LargestExponentGap)
            return Math.FusedMultiplyAdd(7.450580596923828e-09, v, u);
        return Scaled(xd, yd);
    }

    private static double NotFinite(ulong xi, ulong yi, double x, double y)
    {
        ulong wx = xi << 1, wy = yi << 1, wm = ExponentMask << 1;
        bool ninf = (wx == wm) ^ (wy == wm);
        bool nqnn = ((wx >> 52) == QuietNanTop) ^ ((wy >> 52) == QuietNanTop);
        // ninf is true when only one of x and y is infinite; nqnn is false only when the other one is a quiet NaN
        if (ninf && nqnn)
            return wx == wm ? x * x : y * y;
        return x + y; // inf, nan
    }

    private static double Scaled(ulong xd, ulong yd)
    {
        ulong off = (0x3fful << 52) - (xd & ExponentMask);
        xd += off;
        yd += off;
        double x = BitConverter.UInt64BitsToDouble(xd), y = BitConverter.UInt64BitsToDouble(yd);
        double x2 = x * x, dx2 = Math.FusedMultiplyAdd(x, x, -x2);
        double y2 = y * y, dy2 = Math.FusedMultiplyAdd(y, y, -y2);
        double r2 = x2 + y2, ir2 = 0.5 / r2, dr2 = ((x2 - r2) + y2) + (dx2 + dy2);
        double th = Math.Sqrt(r2), rsqrt = th * ir2;
        double dz = dr2 - Math.FusedMultiplyAdd(th, th, -r2), tl = rsqrt * dz;
        th = DoubleDouble.FastTwoSum(th, tl, out tl);
        ulong thd = BitConverter.DoubleToUInt64Bits(th);
        ulong ex = thd & ExponentMask;
        ulong ey = BitConverter.DoubleToUInt64Bits(Math.Abs(tl));
        ulong aidr = ey + (0x3feul << 52) - ex;
        ulong mid = (aidr - 0x3c90000000000000ul + 16) >> 5;
        ulong midm = (aidr - 0x3c80000000000000ul + 16) >> 5;
        if (mid == MidpointWindow || midm == MidpointWindow || aidr < LowestSafeTail || aidr > HighestSafeTail)
            thd = BitConverter.DoubleToUInt64Bits(Hard(x, y));
        thd -= off;
        if (thd >= ExponentMask)
            return double.PositiveInfinity;
        return BitConverter.UInt64BitsToDouble(thd);
    }

    // Exact rounding in integer arithmetic for two subnormal arguments.
    private static double Subnormal(ulong a, ulong b)
    {
        double af = (long)a, bf = (long)b;
        a <<= 1;
        b <<= 1;
        ulong rm = (ulong)Math.Sqrt(af * af + bf * bf);
        long tm = (long)(rm << 1);
        long d = (long)(a * a + b * b - (ulong)tm * (ulong)tm);
        while (d > tm + tm) // tm too small
        {
            d -= tm; // (tm+1)^2 = tm^2 + tm + (tm+1)
            tm++;
            d -= tm;
        }
        while (d < 0) // tm too large
        {
            d += tm; // (tm-1)^2 = tm^2 - tm - (tm-1)
            tm--;
            d += tm;
        }
        long rb = tm & 1; // round bit for rm
        rm = (ulong)(tm >> 1); // truncate the low bit
        if (d != 0)
            rm += (ulong)rb;
        return BitConverter.UInt64BitsToDouble(rm);
    }

    private static double Hard(double x, double y)
    {
        ulong xi = BitConverter.DoubleToUInt64Bits(x), yi = BitConverter.DoubleToUInt64Bits(y);
        ulong bm = (xi & (~0UL >> 12)) | HiddenBit;
        ulong lm = (yi & (~0UL >> 12)) | HiddenBit;
        int be = (int)(xi >> 52);
        int le = (int)(yi >> 52);
        ulong ri = BitConverter.DoubleToUInt64Bits(Math.Sqrt(x * x + y * y));
        ulong rm = ri & (~0UL >> 12);
        int re = (int)(ri >> 52) - 0x3ff;
        rm |= HiddenBit;
        for (int i = 0; i < StepsBack; i++)
        {
            if (rm == HiddenBit)
            {
                rm = ~0UL >> 11;
                re--;
            }
            else
            {
                rm--;
            }
        }
        bm <<= GuardBits;
        ulong m2 = bm * bm;
        int ls = GuardBits - (be - le);
        if (ls >= 0)
        {
            lm <<= ls;
            m2 += lm * lm;
        }
        else
        {
            UInt128 lm2 = (UInt128)lm * lm;
            ls *= 2;
            m2 += (ulong)(lm2 >> -ls);
            m2 |= (lm2 << (128 + ls)) != 0 ? 1UL : 0UL;
        }
        rm = Nearest(m2, rm, GuardBits + re);
        if (rm >= NextBinade)
        {
            rm >>= 1;
            re++;
        }
        long e = be - 1 + re;
        return BitConverter.UInt64BitsToDouble((ulong)(e << 52) + rm);
    }

    // The mantissa whose square, at scale k, is next to m2, rounded to nearest even.
    private static ulong Nearest(ulong m2, ulong rm, int k)
    {
        long d;
        do
        {
            rm += rm >= NextBinade ? 2UL : 1UL;
            ulong candidate = rm << k;
            d = (long)(m2 - candidate * candidate);
        } while (d > 0);
        if (d == 0)
            return rm;
        int upper = rm <= NextBinade ? 1 : 0;
        ulong tm = (rm << k) - (ulong)(1 << (k - upper));
        d = (long)(m2 - tm * tm);
        if (d != 0)
            return rm + (ulong)(d >> 63);
        return rm - (rm & (ulong)(1 << (1 - upper)));
    }
}
