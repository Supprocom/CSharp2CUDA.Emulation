/* Correctly-rounded binary64 arcsine function.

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
// Ported to C# from src/binary64/asin/asin.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathAsin
{
    // UGG override: UGG7001
    // Why: these are the interval ends of CORE-MATH's asin, as bits of |x| without the sign.
    private const ulong
        HalfBits = 0x7fc0000000000000UL, // 0.5
        OneBits = 0x7fe0000000000000UL, // 1
        InfinityBits = 0xffe0000000000000UL, // infinity
        TinyBits = 0x7cae26e892247decUL; // below it asin(x) rounds like x

    // UGG override: UGG7001
    // Why: these are the exception row width and the rounding-boundary window of CORE-MATH's asin.
    private const int
        Row = 3, // argument, result, correction
        NearBits = 2, // bit patterns this near to half an ulp count as too close
        FarExponents = 47; // exponents below half an ulp beyond which the tail counts as too close

    internal static double Asin(double x)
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
            z = Math.CopySign(Math.Sqrt(t), -x);
            zl = Math.FusedMultiplyAdd(z, z, -t) * ((-0.5 / t) * z);
            t = 0.25 * t - jd * 0.0078125;
            eps = Math.Abs(z * t) * 3.5475095083725705e-16;
        }
        else
        {
            if (ax < TinyBits)
            {
                return Math.FusedMultiplyAdd(2.7755575615628914e-17, x, x);
            }

            f0h = 0;
            f0l = 0;
            t = x * x;
            jd = Math.Round(t * 128.0, MidpointRounding.ToEven);
            t = Math.FusedMultiplyAdd(x, x, -0.0078125 * jd);
            z = x;
            zl = 0;
            eps = Math.Abs(z * t) * 3.2526065174565133e-16;
        }

        CoreMathArcsine.Interval((long)jd, t, out var fh, out var fl);
        fh = DoubleDouble.Multiply(z, zl, fh, fl, out fl);
        fh = DoubleDouble.FastSum(f0h, f0l, fh, fl, out fl);
        var lb = fh + (fl - eps);
        var ub = fh + (fl + eps);
        return lb == ub ? lb : Refine(x, lb);
    }

    private static double Refine(double x, double phi)
    {
        var jf = Math.Round(Math.Abs(phi) * 20.371832715762604, MidpointRounding.ToEven);
        var v = CoreMathArcsine.Residual(x, (int)jf, out var dv);
        var sgn = Math.CopySign(1.0, x);
        var jt = jf * sgn;
        var v2 = DoubleDouble.Multiply(v, dv, v, dv, out var dv2);
        v *= sgn;
        dv *= sgn;
        var fh = CoreMathArcsine.Series(v, dv, v2, dv2, out var fl);
        // pi/64 in three parts
        var ph = jt * 0.04908738521234035;
        var pl = jt * 1.684469643174416e-16;
        var ps = jt * -3.917809439666406e-31;
        pl = DoubleDouble.FastSum(fh, fl, pl, ps, out ps);
        ph = DoubleDouble.FastTwoSum(ph, pl, out pl);
        pl = DoubleDouble.FastTwoSum(pl, ps, out ps);
        ph = DoubleDouble.FastTwoSum(ph, pl, out pl);
        pl = DoubleDouble.FastTwoSum(pl, ps, out _);
        var th = BitConverter.DoubleToUInt64Bits(ph);
        var tl = BitConverter.DoubleToUInt64Bits(pl);
        var tn = (th & (0x7ffUL << 52)) - (53UL << 52);
        tl &= ~0UL >> 1;
        var gap = unchecked(tn - tl);
        var hard = gap <= NearBits || (gap >> 52) > FarExponents;
        var result = ph + pl;
        return hard ? Database(x, result) : result;
    }

    // Arguments too close to a rounding boundary for the accurate phase, sorted by |x|:
    // (|x|, result, correction) per row.
    private static double Database(double x, double fallback)
    {
        var ax = Math.Abs(x);
        var a = 0;
        var b = Exceptions.Length / Row;
        while (a + 1 < b)
        {
            var m = (a + b) / 2;
            if (Exceptions[Row * m] <= ax)
            {
                a = m;
            }
            else
            {
                b = m;
            }
        }

        if (Exceptions[Row * a] != ax)
        {
            return fallback;
        }

        var high = Exceptions[Row * a + 1];
        var low = Exceptions[Row * a + 2];
        return x > 0 ? high + low : -high - low;
    }
}
