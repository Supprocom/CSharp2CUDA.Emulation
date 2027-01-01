/* Correctly-rounded cosine of binary64 value for angles in half-revolutions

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
// ported to C# from src/binary64/cospi/cospi.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathCosPi
{
    // UGG override: UGG7001
    // Why: these are the range ends and table steps of CORE-MATH's cospi.
    private const int
        SpecialExponent = 0x7ff, // biased exponent of infinity and NaN
        TurnMask = 8191, // two turns in steps of pi/2^12
        WholeShift = 11; // above this shift, the argument is an even number of half turns

    // UGG override: UGG7001
    // Why: below these magnitudes, CORE-MATH's cospi takes its values near zero.
    private const ulong
        SmallBits = 0x3f30000000000000UL, // bits of 2^-12
        OneBits = 0x3e2ccf6429be6621UL; // bits of the largest argument that gives 1 - 2^-55

    internal static double CosPi(double x)
    {
        var ix = BitConverter.DoubleToUInt64Bits(x);
        var ax = ix & (~0UL >> 1);
        if (ax == 0)
        {
            return 1.0;
        }

        var e = (int)(ax >> 52);
        var m = (ix & (~0UL >> 12)) | (1UL << 52);
        var s = 1063 - e;
        if (s < 0)
        {
            if (e == SpecialExponent)
            {
                return double.NaN;
            }

            return Large(m, -s - 1);
        }

        if (ax <= SmallBits)
        {
            return Small(x, ax);
        }

        var si = e - 1011;
        if (m << (si + 1) == 0)
        {
            // x is a multiple of 1/2
            if ((m << si) != 0)
            {
                return 0.0;
            }

            return (int)((m << (si - 1)) >> 63) != 0 ? -1.0 : 1.0;
        }

        var iq = (int)(((((m >> s) + 2048) & TurnMask) + 1) >> 1);
        var k = (long)(m << (e - 1000));
        double z = k;
        return CoreMathSinCosPi.TryFast(iq, z, out var result)
            ? result
            : Undecided(x);
    }

    // x is a multiple of 2^-11 of a half turn.
    private static double Large(ulong m, int s)
    {
        if (s > WholeShift)
        {
            return 1.0;
        }

        var iq = (m << s) + 1024;
        if ((iq & 2047) == 0)
        {
            return 0.0;
        }

        CoreMathSinCosPi.Table(unchecked((int)iq), out var sh, out var sl, out _, out _);
        return sh + sl;
    }

    // |x| <= 2^-12
    private static double Small(double x, ulong ax)
    {
        if (ax <= OneBits)
        {
            return 1.0 - 2.7755575615628914e-17;
        }

        var x2 = x * x;
        var x4 = x2 * x2;
        var eps = x2 * 5.773159728050814e-15;
        var c = SmallPoly;
        var p = x2 * ((c[0] + x2 * c[1]) + x4 * (c[2] + x2 * c[3]));
        var lb = (p - eps) + 1;
        var ub = (p + eps) + 1;
        return lb == ub ? lb : Undecided(x);
    }

    private static double Undecided(double x) =>
        SecondPass.TryRound(SecondPass.SinCosOfHalfTurns(x).Cosine, out var result)
            ? result
            : ThirdPass.Of(Float128Transcendental.CosPi, x);
}
