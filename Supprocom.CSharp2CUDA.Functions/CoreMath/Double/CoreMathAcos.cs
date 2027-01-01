/* Correctly-rounded arc cosine of binary64 value.

Copyright (c) 2024-2025 Alexei Sibidanov.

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
// Ported to C# from src/binary64/acos/acos.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathAcos
{
    // UGG override: UGG7001
    // Why: these are the interval ends of CORE-MATH's acos, as bits of |x| without the sign.
    private const ulong
        HalfBits = 0x7fc0000000000000UL, // 0.5
        OneBits = 0x7fe0000000000000UL, // 1
        InfinityBits = 0xffe0000000000000UL, // infinity
        SmallBits = 0x7e00000000000000UL, // 2^-15
        NoCubeBits = 0x791967670d2e8fe8UL; // below it the cubic term is dropped

    internal static double Acos(double x)
    {
        var bits = BitConverter.DoubleToUInt64Bits(x);
        var ax = bits << 1;
        double t, z, zl, jd, f0h, f0l, eps;
        if (ax > HalfBits)
        {
            var k = (int)(bits >> 63);
            f0h = Offsets[2 * k];
            f0l = Offsets[2 * k + 1];
            if (ax >= OneBits)
            {
                if (ax == OneBits)
                {
                    return f0h + f0l; // |x| = 1
                }

                return ax > InfinityBits ? x + x : double.NaN;
            }

            // for 0.5 < |x| < 1, the series around 1
            t = 2 - 2 * Math.Abs(x);
            jd = Math.Round(t * 32.0, MidpointRounding.ToEven);
            z = Math.CopySign(Math.Sqrt(t), x);
            zl = Math.FusedMultiplyAdd(z, z, -t) * ((-0.5 / t) * z);
            t = 0.25 * t - jd * 0.0078125;
            eps = Math.Abs(z * t) * 3.434752482434078e-16 + 2.465190328815662e-32;
        }
        else
        {
            // pi/2
            f0h = 1.5707963267948966;
            f0l = 6.123233995736766e-17;
            if (ax <= SmallBits)
            {
                return Small(x, ax, f0h, f0l);
            }

            t = x * x;
            jd = Math.Round(t * 128.0, MidpointRounding.ToEven);
            t = Math.FusedMultiplyAdd(x, x, -0.0078125 * jd);
            z = -x;
            zl = 0;
            eps = (z * t) * 3.3393426912553537e-16;
        }

        CoreMathArcsine.Interval((long)jd, t, out var fh, out var fl);
        fh = DoubleDouble.Multiply(z, zl, fh, fl, out fl);
        fh = DoubleDouble.FastSum(f0h, f0l, fh, fl, out fl);
        var lb = fh + (fl - eps);
        var ub = fh + (fl + eps);
        return lb == ub ? lb : Undecided(x);
    }

    // pi/2 - x - x^3/6 for small |x|
    private static double Small(double x, ulong ax, double f0h, double f0l)
    {
        var v = (ax <= NoCubeBits) ? 0 : (x * x) * (-0.16666666666666666 * x);
        var h = DoubleDouble.FastTwoSum(f0h, -x, out var w);
        var l = v + (w + f0l);
        const double eps = 1.990403348955723e-24;
        var lb = h + (l - eps);
        var ub = h + (l + eps);
        return lb == ub ? lb : Undecided(x);
    }

    private static double Undecided(double x) =>
        SecondPass.TryRound(SecondPass.Acos(Dint64.FromDouble(x)), out var result)
            ? result
            : ThirdPass.Of(Float128Transcendental.Acos, x);
}
