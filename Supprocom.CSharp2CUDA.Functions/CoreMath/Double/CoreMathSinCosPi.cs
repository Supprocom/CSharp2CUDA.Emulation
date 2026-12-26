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
// Ported to C# from src/binary64/sinpi/sinpi.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// What sinpi and cospi share: sine and cosine of s*pi/2^11 from tables and the accurate phase.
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
        CoarseSteps = 0x20, // coarse steps in a quarter turn
        ExceptionRow = 4; // numbers in a row of the exception list

    // Sine and cosine of s*pi/2^11, each as a high and a low part, for the first phase.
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

    // The same values for the accurate phase.
    private static void TableAccurate(int s, out double sh, out double sl, out double ch, out double cl)
    {
        Entries(s, SnAccurate, SmAccurate, CmAccurate, out var sbh, out var sbl, out var cbh, out var cbl, out var slh, out var sll, out var clh, out var cll);
        var cch = DoubleDouble.MultiplyNormalized(clh, cll, cbh, cbl, out var ccl);
        var ssh = DoubleDouble.MultiplyNormalized(slh, sll, sbh, sbl, out var ssl);
        var csh = DoubleDouble.MultiplyNormalized(clh, cll, sbh, sbl, out var csl);
        var sch = DoubleDouble.MultiplyNormalized(slh, sll, cbh, cbl, out var scl);
        var tch = DoubleDouble.FastTwoSum(ssh, cch, out var tcl);
        tcl += ccl + ssl;
        var tsh = DoubleDouble.FastTwoSum(-sch, csh, out var tsl);
        tsl += csl - scl;
        tch = DoubleDouble.FastTwoSum(cbh, -tch, out var tcl2);
        tcl = cbl - tcl + tcl2;
        tsh = DoubleDouble.FastTwoSum(sbh, -tsh, out var tsl2);
        tsl = sbl - tsl + tsl2;
        ApplySigns(s, ref tsh, ref tsl, ref tch, ref tcl);
        sh = tsh;
        sl = tsl;
        ch = tch;
        cl = tcl;
    }

    // The coarse and fine entries for s from one of the two sets of tables, folded into the first quadrant.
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

    // sin(pi*(iq + z*2^-63*2^-...)/2^11) in double-double; exceptions holds (iq, x, result, correction)
    // for the arguments too close to a rounding boundary.
    internal static double Refine(int iq, double z, ReadOnlySpan<double> exceptions)
    {
        var x = z * 1.0842021724855044e-19;
        var x2 = x * x;
        var dx2 = Math.FusedMultiplyAdd(x, x, -x2);
        var sll = -1.268991980402342e-22 * x2;
        var slh = DoubleDouble.Polynomial(x2, dx2, RefineSin, ref sll);
        slh = DoubleDouble.MultiplyByDouble(slh, sll, x * 0.000244140625, out sll);
        var cll = x2 * (-2.827528896154601e-22 + 2.9702900969209974e-30 * x2);
        var clh = DoubleDouble.Polynomial(x2, dx2, RefineCos, ref cll);
        clh = DoubleDouble.MultiplyNormalized(clh, cll, x2, dx2, out cll);
        TableAccurate(iq, out var sbh, out var sbl, out var cbh, out var cbl);
        var csh = DoubleDouble.MultiplyNormalized(clh, cll, sbh, sbl, out var csl);
        var sch = DoubleDouble.MultiplyNormalized(slh, sll, cbh, cbl, out var scl);
        var tsh = DoubleDouble.FastTwoSum(sch, csh, out var tsl);
        tsl += csl + scl;
        tsh = DoubleDouble.FastTwoSum(sbh, tsh, out var tsl2);
        tsl = sbl + tsl + tsl2;
        var t = BitConverter.DoubleToUInt64Bits(tsl);
        if ((t | (0xfffUL << 52)) == ~0UL || (t << 12) == 0)
        {
            var sign = iq > HalfTurn ? -1 : 1;
            iq &= HalfTurn - 1;
            for (var i = 0; i < exceptions.Length; i += ExceptionRow)
            {
                if ((x == exceptions[i + 1] && iq == exceptions[i])
                    || (x == -exceptions[i + 1] && iq == HalfTurn - exceptions[i]))
                {
                    return sign * exceptions[i + 2] + sign * exceptions[i + 3];
                }
            }
        }

        return tsh + tsl;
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
