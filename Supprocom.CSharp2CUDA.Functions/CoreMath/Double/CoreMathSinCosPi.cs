/* Correctly-rounded sine of binary64 value for angles in half-revolutions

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
// ported to C# from src/binary64/sinpi/sinpi.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// What sinpi and cospi share: sine and cosine of s*pi/2^11 from tables, and the first pass.
internal static partial class CoreMathSinCosPi
{
    // UGG override: UGG7001
    // Why: these are the table steps of CORE-MATH's sinpi and cospi.
    private const int
        HalfTurn = 2048, // pi in steps of pi/2^11
        QuadrantShift = 10, // bits of a quarter turn
        QuadrantMask = 0x3ff, // the steps inside a quarter turn
        FineBits = 5, // bits of the fine tables
        FineMask = 0x1f, // index into the fine tables
        CoarseSteps = 0x20; // coarse steps in a quarter turn

    // Sine and cosine of s*pi/2^11, each as a high and a low part.
    internal static void Table(int s, out double sh, out double sl, out double ch, out double cl)
    {
        Entries(s, Sn, Sm, Cm, out var sbh, out var sbl, out var cbh, out var cbl, out var slh, out var sll, out var clh, out var cll);
        var sb = sbh + sbl;
        var cb = cbh + cbl;
        var cosh = cbh * clh - sbh * slh;
        var cosl = clh * cbl - slh * sbl + cb * cll - sb * sll;
        var sinh = sbh * clh + cbh * slh;
        var sinl = slh * cbl + clh * sbl + cb * sll + sb * cll;
        var tch = cosh + cosl;
        var tcl = (cosh - tch) + cosl;
        var tsh = sinh + sinl;
        var tsl = (sinh - tsh) + sinl;
        ApplySigns(s, ref tsh, ref tsl, ref tch, ref tcl);
        sh = tsh;
        sl = tsl;
        ch = tch;
        cl = tcl;
    }

    // The coarse and fine entries for s, folded into the first quadrant.
    private static void Entries(
        int s, ReadOnlySpan<double> coarseSines, ReadOnlySpan<double> fineSines, ReadOnlySpan<double> fineCosines,
        out double sbh, out double sbl, out double cbh, out double cbl,
        out double slh, out double sll, out double clh, out double cll)
    {
        var j = s & QuadrantMask;
        var it = -((s >> QuadrantShift) & 1);
        j = unchecked((int)((uint)(~it & j) - ((uint)it << QuadrantShift) - (uint)(it & j)));
        var coarse = j >> FineBits;
        var complement = CoarseSteps - coarse;
        var fine = j & FineMask;
        sbh = coarseSines[2 * coarse];
        sbl = coarseSines[2 * coarse + 1];
        cbh = coarseSines[2 * complement];
        cbl = coarseSines[2 * complement + 1];
        slh = fineSines[2 * fine];
        sll = fineSines[2 * fine + 1];
        clh = fineCosines[2 * fine];
        cll = fineCosines[2 * fine + 1];
    }

    private static void ApplySigns(int s, ref double sh, ref double sl, ref double ch, ref double cl)
    {
        var sineSign = ((s >> (QuadrantShift + 1)) & 1) == 0 ? 1.0 : -1.0;
        var cosineSign = ((((uint)s + HalfTurn / 2) >> (QuadrantShift + 1)) & 1) == 0 ? 1.0 : -1.0;
        ch = cosineSign * ch;
        cl = cosineSign * cl;
        sh = sineSign * sh;
        sl = sineSign * sl;
    }

    // The first phase of the general case: iq is the multiple of pi/2^11 nearest to the argument
    // and z what is left, scaled.
    internal static bool TryFast(int iq, double z, out double result)
    {
        var z2 = z * z;
        var fs = FastSin[0] + z2 * (FastSin[1] + z2 * FastSin[2]);
        var fc = FastCos[0] + z2 * FastCos[1];
        Table(iq, out var sh, out var sl, out var ch, out var cl);
        var error = Math.Abs(z) * 9.4039548065783e-38 + 3.308722450212111e-24;
        var r = sl + sh * (z2 * fc) + ch * (z * fs);
        var lb = (r - error) + sh;
        var ub = (r + error) + sh;
        result = lb;
        return lb == ub;
    }
}
