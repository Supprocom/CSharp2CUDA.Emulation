/* Correctly-rounded atan2 function for two binary64 values.

Copyright (c) 2024-2026 Paul Zimmermann and Alexei Sibidanov
Copyright (c) 2026 eth100tx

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
// Ported to C# from src/binary64/atan2/atan2.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathAtan2
{
    // UGG override: UGG7001
    // Why: these separate the special and far-apart arguments of CORE-MATH's atan2, as bits without the sign.
    private const ulong
        MagnitudeMask = 0x7fffffffffffffffUL, // all bits but the sign
        InfinityBits = 0x7ffUL << 52, // infinity
        FarApartBits = 53UL << 52; // exponents 53 apart

    // UGG override: UGG7001
    // Why: these are the scaling and shortcut bounds of CORE-MATH's atan2.
    private const double
        ScaleUpBound = 9.025971879324148e-277, // 2^-917
        HalveBound = 4.49423283715579e+307; // 2^1022

    internal static double Atan2(double y0, double x0)
    {
        var iy = BitConverter.DoubleToUInt64Bits(y0);
        var ix = BitConverter.DoubleToUInt64Bits(x0);
        var aiy = iy & MagnitudeMask;
        var aix = ix & MagnitudeMask;
        if (aiy == 0 || aiy >= InfinityBits || aix == 0 || aix >= InfinityBits)
        {
            return Special(y0, x0);
        }

        var ax = Math.Abs(x0);
        var ay = Math.Abs(y0);
        var x = Math.Max(ax, ay);
        var y = Math.Min(ax, ay);
        var sy = iy >> 63;
        var sx = ix >> 63;
        var gt = aix < aiy ? 1UL : 0;
        var dxy = unchecked((aix - aiy) ^ (0 - gt));
        if (dxy >= FarApartBits)
        {
            return Undecided(y0, x0);
        }

        var sign = (gt ^ sx ^ sy) == 0 ? 1.0 : -1.0;
        var kw = (int)(sx << 2 | sy << 1 | gt);
        return Octant(y0, x0, x, y, sign, kw);
    }

    // The first phase: y <= x are the magnitudes, kw the octant.
    private static double Octant(double y0, double x0, double x, double y, double sign, int kw)
    {
        var jj = BitConverter.DoubleToUInt64Bits(y / x + (2 + 0.0078125));
        var jt = (int)((jj >> (52 - 7)) & 127);
        var fh = Angles[2 * jt + 1] * sign;
        var fl = Angles[2 * jt] * sign;
        fh += Offsets[2 * kw];
        fl += Offsets[2 * kw + 1];
        if (x < ScaleUpBound)
        {
            x *= 1.1079139325602226e+276;
            y *= 1.1079139325602226e+276;
        }

        if (x > HalveBound && jt != 0)
        {
            x *= 0.5;
            y *= 0.5;
        }

        var t0 = Tangents[jt];
        var zn = Math.FusedMultiplyAdd(-t0, x, y);
        var zd = Math.FusedMultiplyAdd(t0, y, x);
        var z = zn / zd;
        var z2 = z * z;
        z *= sign;
        var b = Fast;
        var dz = (z * z2) * (b[0] + z2 * (b[1] + z2 * b[2]));
        var eps = Math.Abs(z) * 4.528712474471952e-16 + 8.077935669463161e-28;
        var rh = DoubleDouble.FastTwoSum(fh, z, out z);
        var rl = (fl + dz) + z;
        var lb = rh + (rl - eps);
        var ub = rh + (rl + eps);
        return lb == ub ? ub : Second(y0, x0, x, y, t0, sign, fh, fl);
    }

    // The same quotient with the error of the division kept.
    private static double Second(
        double y0, double x0, double x, double y, double t0, double sign, double fh, double fl)
    {
        var dh = y * t0;
        var dl = Math.FusedMultiplyAdd(y, t0, -dh);
        dh = DoubleDouble.FastTwoSum(x, dh, out var e);
        var rdh = 1 / dh;
        dl += e;
        var nh = x * t0;
        var nl = Math.FusedMultiplyAdd(x, t0, -nh);
        var dt = y - nh;
        var y1 = dt + nh;
        nh = y1 == y
            ? DoubleDouble.FastTwoSum(dt, -nl, out nl)
            : DoubleDouble.FastTwoSum(dt, (y - y1) - nl, out nl);
        var zh = nh * rdh;
        var z2 = zh * zh;
        var zl = rdh * (Math.FusedMultiplyAdd(dh, -zh, nh) + (nl - (nh * rdh) * dl));
        var b = Precise;
        zl += zh * z2 * ((b[0] + z2 * b[1]) + (z2 * z2) * (b[2] + z2 * b[3]));
        zh *= sign;
        zl *= sign;
        var eps = 1.1102230246251565e-15 * (Math.Abs(zh) * z2 + 4.440892098500626e-16);
        fh = DoubleDouble.FastSum(fh, fl, zh, zl, out fl);
        var lb = fh + (fl - eps);
        var ub = fh + (fl + eps);
        return lb == ub ? ub : Undecided(y0, x0);
    }

    // Zero, infinite and NaN arguments.
    private static double Special(double y0, double x0)
    {
        var iy = BitConverter.DoubleToUInt64Bits(y0);
        var ix = BitConverter.DoubleToUInt64Bits(x0);
        var aiy = iy & MagnitudeMask;
        var aix = ix & MagnitudeMask;
        if (aiy >= InfinityBits || aix >= InfinityBits)
        {
            return NotFinite(y0, x0);
        }

        if (aiy == 0 && aix == 0)
        {
            if (ix == 0)
            {
                return y0;
            }

            return iy == 0 ? 3.141592653589793 + 1.2246467991473532e-16 : -3.141592653589793 - 1.2246467991473532e-16;
        }

        if (aiy == 0)
        {
            if (x0 > 0)
            {
                return y0 / x0;
            }

            return (iy >> 63) == 0
                ? 3.141592653589793 + 1.2246467991473532e-16
                : -3.141592653589793 - 1.2246467991473532e-16;
        }

        // x0 is zero, or both are finite and non-zero and the caller doesn't come here
        return (y0 > 0)
            ? 1.5707963267948966 + 6.123233995736766e-17
            : -1.5707963267948966 - 6.123233995736766e-17;
    }

    private static double NotFinite(double y0, double x0)
    {
        var ix = BitConverter.DoubleToUInt64Bits(x0);
        var aiy = BitConverter.DoubleToUInt64Bits(y0) & MagnitudeMask;
        var aix = ix & MagnitudeMask;
        if (aiy > InfinityBits || aix > InfinityBits)
        {
            return y0 + x0;
        }

        if (aiy == InfinityBits && aix == InfinityBits)
        {
            var k = (int)(ix >> 63);
            return Math.CopySign(Diagonals[2 * k + 1], y0) + Math.CopySign(Diagonals[2 * k], y0);
        }

        if (aix == InfinityBits)
        {
            return x0 < 0
                ? Math.CopySign(3.141592653589793, y0) + Math.CopySign(1.2246467991473532e-16, y0)
                : Math.CopySign(0, y0);
        }

        return Math.CopySign(1.5707963267948966, y0) + Math.CopySign(6.123233995736766e-17, y0);
    }

    private static double Undecided(double y, double x) =>
        SecondPass.TryRound(SecondPass.QuadrantAtan2(Dint64.FromDouble(y), Dint64.FromDouble(x)), out var result)
            ? result
            : ThirdPass.Of(Float128Transcendental.Atan2, y, x);
}
