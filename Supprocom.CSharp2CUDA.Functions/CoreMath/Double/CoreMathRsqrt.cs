/* Correctly-rounded reciprocal square root of binary64 value.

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
// ported to C# from src/binary64/rsqrt/rsqrt.c at commit 441f0ee.

using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathRsqrt
{
    // UGG override: UGG7001
    // Why: these are the exponent cases and error bounds of CORE-MATH's rsqrt; with other values, the result is no longer correctly rounded.
    private const ulong
        SmallestNormalBits = 1ul << 52, // 2^-1022: smaller arguments are subnormal
        NanAboveShifted = 0x7fful << 53, // infinity shifted left by one: larger values are NaN
        HardToRoundWindow = 23, // this close to a midpoint the result is refined
        LargestExponentGap = 100, // a correction this far below the result is refined as well
        LargeExponent = 0x7fd, // from this exponent field on, 1/x would be subnormal
        ExponentFieldMask = 0x7ff, // the eleven exponent bits
        NotFiniteExponent = 0x7ff; // the exponent field of infinity and NaN, and every negative one is above

    /// <summary>One divided by the square root of x, correctly rounded.</summary>
    internal static double Rsqrt(double x)
    {
        ulong u = BitConverter.DoubleToUInt64Bits(x);
        double r;
        int e = (int)(u >> 52);
        if (e == 0)
        {
            // +0.0 or a positive subnormal
            if (u == 0)
                return double.PositiveInfinity;
            r = Math.Sqrt(x) / x;
        }
        else if ((ulong)e < LargeExponent)
        {
            r = (1.0 / x) * Math.Sqrt(x);
        }
        else if ((ulong)e < NotFiniteExponent)
        {
            r = (4.0 / x) * (0.25 * Math.Sqrt(x));
        }
        else
        {
            return Special(x);
        }
        double rx = r * x, drx = Math.FusedMultiplyAdd(r, x, -rx);
        double h = Math.FusedMultiplyAdd(r, rx, -1.0) + r * drx, dr = (r * 0.5) * h;
        double rf = r - dr;
        int de = (int)(BitConverter.DoubleToUInt64Bits(r) >> 52) - (int)((BitConverter.DoubleToUInt64Bits(dr) >> 52) & ExponentFieldMask);
        ulong d = (BitConverter.DoubleToUInt64Bits(dr) + 18) & (~0UL >> 13);
        if (d <= HardToRoundWindow || de > (int)LargestExponentGap)
            rf = Refine(rf, x);
        return rf;
    }

    // -0.0, negative arguments, infinities and NaN
    private static double Special(double x)
    {
        ulong u = BitConverter.DoubleToUInt64Bits(x);
        ulong ax = u << 1;
        if (ax == 0)
            return double.NegativeInfinity; // x=-0
        if (ax > NanAboveShifted)
            return x + x; // nan
        return (u >> 63) != 0 ? double.NaN : 0.0; // x < 0, or +inf
    }

    private static double Refine(double rf, double a)
    {
        ulong ir = BitConverter.DoubleToUInt64Bits(rf), ia = BitConverter.DoubleToUInt64Bits(a);
        if (ia < SmallestNormalBits)
        {
            int nz = BitOperations.LeadingZeroCount(ia);
            ia <<= nz - 11;
            ia &= ~0UL >> 12;
            ia |= (ulong)(nz - 12) << 52;
        }
        // 1/sqrt of this one mantissa is exact
        if (ia << 11 == 1UL << 63)
            return rf;
        int e = (int)((ia >> 52) & 1);
        ulong am = ((ia & (~0UL >> 12)) | (1UL << 52)) << (5 - e);
        ir = Settle(ir, am, out UInt128 rrt);
        ulong rm = (ir << 11 | 1UL << 63) >> 11;
        // round to nearest
        rrt += am >> 2;
        rrt += (UInt128)rm * am;
        ir += (ulong)(rrt >> 127);
        return BitConverter.UInt64BitsToDouble(ir);
    }

    // Moves ir by one unit at a time until the residual am * ir^2 changes its sign; returns the last ir below the root.
    private static ulong Settle(ulong ir, ulong am, out UInt128 residual)
    {
        ulong rm = (ir << 11 | 1UL << 63) >> 11;
        UInt128 rt = (UInt128)rm * am;
        ulong rth = (ulong)(rt >> 64), rtl = (ulong)rt;
        UInt128 rrt = (UInt128)rtl * rm;
        ulong t0 = (ulong)rrt, t1 = (ulong)(rrt >> 64) + rth * rm;
        rrt = (UInt128)t1 << 64 | t0;
        int s = (int)(rrt >> 127), dd = 1 - 2 * s;
        UInt128 rts = ((rt << 1) ^ (s == 0 ? UInt128.Zero : UInt128.MaxValue)) + (ulong)s;
        UInt128 prrt;
        ulong am2 = am << 1, am20 = 0 - am;
        do
        {
            ir -= (ulong)dd;
            prrt = rrt;
            am20 += am2;
            UInt128 tt = rts - am20;
            rrt -= tt;
        } while (((prrt ^ rrt) >> 127) == 0);
        ir += (rrt >> 127) != 0 ? 0 : (ulong)dd;
        residual = (rrt >> 127) != 0 ? rrt : prrt;
        return ir;
    }
}
