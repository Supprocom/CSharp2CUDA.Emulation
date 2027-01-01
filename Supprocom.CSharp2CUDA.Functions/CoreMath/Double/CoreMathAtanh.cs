/* Correctly-rounded inverse hyperbolic tangent function for binary64.

Copyright (c) 2023-2025 Alexei Sibidanov <sibid@uvic.ca>.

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
// ported to C# from src/binary64/atanh/atanh.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

using static Supprocom.CSharp2CUDA.Functions.CoreMath.Double.CoreMathTableLog;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathAtanh
{
    // UGG override: UGG7001
    // Why: these are the interval ends and case bounds of CORE-MATH's atanh; with other values, the result is no longer correctly rounded.
    private const ulong
        OneBits = 0x3ff0000000000000ul, // 1: the upper end of the domain
        NotFiniteBits = 0x7ff0000000000000ul, // infinity: larger magnitudes are NaN
        SmallBits = 0x3fd0000000000000ul, // 0.25: below it a series is used
        TinyBits = 0x3e4d12ed0af1a27ful; // 1.35e-8: below it atanh x rounds like x (1 + 2^-55)

    // UGG override: UGG7001
    // Why: these are the reduction constants and error bounds of CORE-MATH's atanh; with other values, the result is no longer correctly rounded.
    private const double
        LogError = 38e-24, // the constant part of the fast logarithm's error bound
        HalfLn2High = 0.3465735902799736, // ln 2 / 2, high bits
        HalfLn2Middle = -9.320943368621517e-16; // the next bits

    /// <summary>The inverse hyperbolic tangent of x, correctly rounded.</summary>
    internal static double Atanh(double x)
    {
        double ax = Math.Abs(x);
        ulong aix = B64.Bits(ax);
        if (aix >= OneBits)
        {
            if (aix == OneBits)
                return Math.CopySign(double.PositiveInfinity, x);
            return aix > NotFiniteBits ? x + x : double.NaN;
        }
        if (aix < SmallBits)
            return Small(x, aix);

        // atanh x = log((1 + |x|) / (1 - |x|)) / 2
        double ph = DoubleDouble.FastTwoSum(1, ax, out double pl);
        double qh = DoubleDouble.FastTwoSubtract(1, ax, out double ql), iqh = 1 / qh, th = ph * iqh,
            tl = Math.FusedMultiplyAdd(ph, iqh, -th) + (pl + ph * (Math.FusedMultiplyAdd(-qh, iqh, 1) - ql * iqh)) * iqh;

        ulong bits = B64.Bits(th);
        int e = (int)(bits >> 52) - 0x3ff;
        ulong fraction = bits & (~0UL >> 12);
        double ed = e;
        Index(fraction, out int i1, out int i2);
        double mantissa = B64.Value(fraction | (0x3fful << 52));
        double r = (0.5 * R1[i1]) * R2[i2], dx = Math.FusedMultiplyAdd(r, mantissa, -0.5), dx2 = dx * dx, rx = r * mantissa,
            dxl = Math.FusedMultiplyAdd(r, mantissa, -rx);
        double f = dx2 * ((FastCoefficients[0] + dx * FastCoefficients[1]) + dx2 * (FastCoefficients[2] + dx * FastCoefficients[3] + dx2 * FastCoefficients[4]));
        double lh = (L1[(2 * i1) + 1] + L2[(2 * i2) + 1]) + HalfLn2High * ed;
        lh = DoubleDouble.FastTwoSum(lh, rx - 0.5, out double ll);
        ll += HalfLn2Middle * ed + (L1[2 * i1] + L2[2 * i2]) + dxl + 0.5 * tl / th;
        ll += f;
        lh *= Math.CopySign(1, x);
        ll *= Math.CopySign(1, x);
        double eps = LogError + dx2 * 1.7763568394002505e-15;
        double lb = lh + (ll - eps), ub = lh + (ll + eps);
        return lb == ub ? lb : Undecided(x);
    }

    // |x| < 0.25: x + x^3 times a series
    private static double Small(double x, ulong aix)
    {
        if (aix < TinyBits)
            return Math.FusedMultiplyAdd(x, 2.7755575615628914e-17, x);
        double x2 = x * x;
        double dx2 = Math.FusedMultiplyAdd(x, x, -x2);
        double x4 = x2 * x2, x3 = x2 * x, x8 = x4 * x4;
        double dx3 = Math.FusedMultiplyAdd(x2, x, -x3) + dx2 * x;
        double p = (SmallCoefficients[0] + x2 * SmallCoefficients[1]) + x4 * (SmallCoefficients[2] + x2 * SmallCoefficients[3])
            + x8 * ((SmallCoefficients[4] + x2 * SmallCoefficients[5]) + x4 * (SmallCoefficients[6] + x2 * SmallCoefficients[7]) + x8 * SmallCoefficients[8]);
        double t = Math.FusedMultiplyAdd(x2, p, 1.850371707708594e-17);
        double ph = DoubleDouble.FastTwoSum(0.3333333333333333, t, out double pl);
        // (ph + pl) * (x3 + dx3), not renormalized
        double ahlh = x3 * pl, alhh = dx3 * ph, ahhh = x3 * ph, ahhl = Math.FusedMultiplyAdd(x3, ph, -ahhh);
        pl = ahhl + (alhh + ahlh);
        ph = DoubleDouble.FastTwoSum(x, ahhh, out double tl);
        pl += tl;
        double eps = x * (x4 * 2.0122792321330962e-16 + 9.860761315262648e-32);
        double lb = ph + (pl - eps), ub = ph + (pl + eps);
        return lb == ub ? lb : Undecided(x);
    }

    private static double Undecided(double x) =>
        SecondPass.TryRound(SecondPass.Atanh(Dint64.FromDouble(Math.Abs(x))), out var result)
            ? Math.CopySign(result, x)
            : ThirdPass.Of(Float128Transcendental.Atanh, x);
}
