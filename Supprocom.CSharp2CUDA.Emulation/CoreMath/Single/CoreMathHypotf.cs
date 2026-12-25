/* Correctly-rounded Euclidean distance function (hypot) for binary32 values.

Copyright (c) 2022-2025 Alexei Sibidanov.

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
// ported to C# from src/binary32/hypot/hypotf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathHypotf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's hypot; with other values, its result is no longer correctly rounded.
    private const ulong
        RoundingTestMask = 0xfffffff, // the low 28 bits of the double result
        RoundingTestWidth = 2, // double results this close to a float midpoint are corrected
        OverflowBits = 0x47efffffe0000000UL; // the double above which the result is infinite

    internal static float Hypot(float x, float y)
    {
        float ax = MathF.Abs(x), ay = MathF.Abs(y);
        Bits32 tx = new() { Value = ax }, ty = new() { Value = ay };
        if (!float.IsFinite(x) || !float.IsFinite(y))
        {
            if (float.IsInfinity(x)) return ax;
            if (float.IsInfinity(y)) return ay;
            return ax + ay;
        }
        float at = MathF.Max(ax, ay), c;
        ay = MathF.Min(ax, ay);
        double xd = at, yd = ay, x2 = xd * xd, y2 = yd * yd, r2 = x2 + y2;
        if (yd < xd * 0.00024414061044808477)
        {
            c = MathF.FusedMultiplyAdd(0.00012207031f, ay, at);
            return c;
        }
        double r = Math.Sqrt(r2);
        Bits64 t = new() { Value = r };
        c = (float)(r);
        if (t.Bits > (ulong)OverflowBits)
        {
            return c;
        }
        if (((t.Bits + 1) & RoundingTestMask) > RoundingTestWidth)
        {
            return c;
        }
        double cd = c;
        if ((cd * cd - x2) - y2 == 0.0) return c;
        double ir2 = 0.5 / r2, dr2 = (x2 - r2) + y2;
        double rs = r * ir2, dz = dr2 - Math.FusedMultiplyAdd(r, r, -r2), dr = rs * dz;
        double rh = r + dr, rl = dr + (r - rh);
        t.Value = rh;
        if ((t.Bits & 0xfffffff) == 0)
        {
            if (rl > 0.0) t.Bits += 1;
            if (rl < 0.0) t.Bits -= 1;
        }
        return (float)(t.Value);
    }
}
