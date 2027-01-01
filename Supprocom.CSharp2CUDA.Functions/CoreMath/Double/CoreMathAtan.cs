/* Correctly-rounded arctangent of binary64 value.

Copyright (c) 2023-2026 Alexei Sibidanov <sibid@uvic.ca>.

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
// Ported to C# from src/binary64/atan/atan.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathAtan
{
    // UGG override: UGG7001
    // Why: these are the interval ends of CORE-MATH's atan, as bits of |x|.
    private const ulong
        PolynomialBits = 0x3f7b21c475e6362aUL, // 0x1.b21c475e6362ap-8
        LinearBits = 0x3e40000000000000UL, // 2^-27
        ReciprocalBits = 0x4062ded8e34a9035UL, // 0x1.2ded8e34a9035p+7
        HalfPiBits = 0x434d02967c31cdb5UL, // 0x1.d02967c31cdb5p+53
        InfinityBits = 0x7ffUL << 52; // infinity

    // UGG override: UGG7001
    // Why: these are the table steps of CORE-MATH's atan.
    private const int
        Terms = 3; // numbers in a row of Intervals

    internal static double Atan(double x)
    {
        var bits = BitConverter.DoubleToUInt64Bits(x);
        var at = bits & (~0UL >> 1);
        if (at < PolynomialBits)
        {
            return Small(x, at);
        }

        double h, ah, al;
        if (at > ReciprocalBits)
        {
            // pi/2 - atan(1/x)
            ah = Math.CopySign(1.5707963267948966, x);
            al = Math.CopySign(6.123233995736766e-17, x);
            if (at >= HalfPiBits)
            {
                return at > InfinityBits ? x + x : ah + al;
            }

            h = -1.0 / x;
        }
        else
        {
            var interval = (int)((long)(at >> 51) - 2030);
            var ut = (bits & (~0UL >> 13)) >> (51 - 16);
            var ut2 = ut * ut >> 16;
            var c = Intervals.Slice(interval * Terms, Terms);
            var i = (long)((((ulong)c[0] << 16) + ut * c[1] - ut2 * c[2]) >> (16 + 9));
            var ta = Math.CopySign(1.0, x) * A[2 * (int)i];
            var id = Math.CopySign(1.0, x) * i;
            al = Math.CopySign(1.0, x) * A[2 * (int)i + 1] + 4.2111741079360304e-17 * id;
            h = (x - ta) / (1 + x * ta);
            ah = 0.012271846303085088 * id;
        }

        var h2 = h * h;
        var h4 = h2 * h2;
        var p = Head;
        var f = (p[0] + h2 * p[1]) + h4 * (p[2] + h2 * p[3]);
        al = Math.FusedMultiplyAdd(h, f, al);
        var e = h * 8.743006318923108e-16;
        var ub = (al + e) + ah;
        var lb = (al - e) + ah;
        return ub == lb ? ub : Undecided(x);
    }

    // |x| < 0x1.b21c475e6362ap-8
    private static double Small(double x, ulong at)
    {
        if (at == 0)
        {
            return x;
        }

        if (at < LinearBits)
        {
            return Math.FusedMultiplyAdd(-5.551115123125783e-17, x, x);
        }

        var x2 = x * x;
        var x3 = x * x2;
        var x4 = x2 * x2;
        var p = SmallPoly;
        var f = x3 * ((p[0] + x2 * p[1]) + x4 * (p[2] + x2 * p[3]));
        var epsPlus = f * 1.2212453270876722e-15;
        var epsMinus = f * 6.106226635438361e-16;
        var ub = (f + epsPlus) + x;
        var lb = (f - epsMinus) + x;
        return ub == lb ? ub : Undecided(x);
    }

    private static double Undecided(double x) =>
        SecondPass.TryRound(SecondPass.Atan(Dint64.FromDouble(x)), out var result)
            ? result
            : ThirdPass.Of(Float128Transcendental.Atan, x);
}
