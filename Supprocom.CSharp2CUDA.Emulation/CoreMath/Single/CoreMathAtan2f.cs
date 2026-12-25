/* Correctly-rounded arctangent function of two binary32 values.

Copyright (c) 2022-2026 Alexei Sibidanov <sibid@uvic.ca> and Paul Zimmermann.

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
// ported to C# from src/binary32/atan2/atan2f.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathAtan2f
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's atan2; with other values, its result is no longer correctly rounded.
    private const int
        FarApartExponents = 27 << 23, // exponents of |y| and |x| this far apart: the quotient polynomial is 1
        NegligibleQuotientExponent = 25; // exponents this far apart: the result comes from y / x

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's atan2; with other values, its result is no longer correctly rounded.
    private const ulong
        RoundingTestOffset = 8, // added before the test for a result near a midpoint
        RoundingTestMask = 0xfffffff, // the low 28 bits of the double result
        RoundingTestWidth = 16; // double results this close to a float midpoint are redone

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's atan2; with other values, its result is no longer correctly rounded.
    private const double
        TinySlope = -0.3333333333333333; // the second coefficient of atan

    private const double PiOver2Low = 6.123233995736766e-17, PiOver2 = 1.5707963267948966, Pi = 3.141592653589793;
    private static ReadOnlySpan<double> CnTable =>
    [
        1.0, 2.506848521335565, 2.2855336234350774, 0.9227540611112051,
        0.15965700667756133, 0.0093982071883745, 8.116266383809054e-05,
    ];

    private static ReadOnlySpan<double> CdTable =>
    [
        1.0, 2.840181854668896, 3.03226090832491, 1.5083284691366383,
        0.35061013533424623, 0.03311601651598859, 0.0008307046818566012,
    ];

    private static ReadOnlySpan<double> MTable =>
    [
        0, 1,
    ];

    private static ReadOnlySpan<double> OffTable =>
    [
        0.0f, PiOver2, Pi, PiOver2,
        -0.0f, -PiOver2, -Pi, -PiOver2,
    ];

    private static ReadOnlySpan<double> OfflTable =>
    [
        0.0f, PiOver2Low, 2*PiOver2Low, PiOver2Low,
        -0.0f, -PiOver2Low, -2*PiOver2Low, -PiOver2Low,
    ];

    private static ReadOnlySpan<double> SgnTable =>
    [
        1, -1,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        1.0, -6.034105113719654e-33, -0.3333333333333333, -1.8503717077066238e-17,
        0.2, -1.1102230256966699e-17, -0.14285714285714285, -7.930162134830633e-18,
        0.1111111111111111, 6.1676357935771626e-18, -0.09090909090909091, 2.5426360925238994e-18,
        0.07692307692307693, -5.216116260152732e-18, -0.06666666666666664, 4.56205480513682e-18,
        0.058823529411763824, 2.90158017430828e-18, -0.05263157894735034, -2.515669733109093e-18,
        0.04761904761875132, -3.2786459871661074e-18, -0.0434782608656151, -3.3951136899150602e-18,
        0.039999999956475886, -1.262645125488602e-19, -0.03703703663538395, 1.5469136887193305e-18,
        0.034482755481925906, 2.812183241422658e-18, -0.03225804355224317, -9.98166885927735e-19,
        0.030302909690048875, -1.322111133135553e-19, -0.028570826805415214, -1.6374575570609296e-18,
        0.02702440845884492, 1.2528338898997392e-18, -0.02563103813441657, 1.3347580130427276e-18,
        0.02435670966750016, 8.028578337621395e-19, -0.02315631359312585, -6.774007900908042e-19,
        0.021960417734285635, 4.369420730175486e-19, -0.02066372948753367, -1.599688981356234e-18,
        0.01912761634951928, 1.3408108738621395e-18, -0.017211481720974232, -7.658066883545631e-19,
        0.014835857423477596, 6.115549692174211e-20, -0.012052934394111673, 1.0126931117519799e-19,
        0.009076576244808383, 5.89946975978571e-19, -0.006232756105050901, 2.6629260927335934e-19,
        0.0038407035643938823, -9.065570834328326e-20, -0.002089999922772731, 4.969114300998653e-20,
        0.0009875331386838958, -1.927907395045121e-21, -0.00039754961813911674, 4.1635057550085634e-22,
        0.0001332722208907158, -1.2579347687804957e-20, -3.6117280107055734e-05, 4.651957202860685e-22,
        7.588987332169887e-06, -2.613447837563105e-22, -1.1584880164363746e-06, 5.1661868830718057e-23,
        1.1418043936102905e-07, -2.4811320361098673e-24, -5.449391793783651e-09, 6.492957501809486e-26,
    ];

    private static double Fasttwosum(double x, double y, out double e)
    {
        double s = x + y, z = s - x;
        e = y - z;
        return s;
    }
    private static double Fastsum(double xh, double xl, double yh, double yl, out double e)
    {
        double sl, sh = Fasttwosum(xh, yh, out sl);
        e = (xl + yl) + sl;
        return sh;
    }
    private static double Muldd(double xh, double xl, double ch, double cl, out double l)
    {
        double ahhh = ch * xh;
        l = (ch * xl + cl * xh) + Math.FusedMultiplyAdd(ch, xh, -ahhh);
        return ahhh;
    }
    private static double Polydd(double xh, double xl, int n, ReadOnlySpan<double> c, out double l)
    {
        int i = n - 1;
        double ch = c[2 * i], cl = c[2 * i + 1];
        while (--i >= 0)
        {
            ch = Muldd(xh, xl, ch, cl, out cl);
            ch = Fastsum(c[2 * i], c[2 * i + 1], ch, cl, out cl);
        }
        l = cl;
        return ch;
    }
    private static float Atan2fTiny(float y, float x)
    {
        double dy = y, dx = x;
        double z = dy / dx;
        double e = Math.FusedMultiplyAdd(-z, x, y);

        double zz = z * z;
        double cz = TinySlope * z;
        e = e / dx + cz * zz;
        Bits64 t = new() { Value = z };
        if ((t.Bits & 0xfffffffUL) == 0)
        {
            if (z * e > 0)
                t.Bits += 1;
            else
                t.Bits -= 1;
        }
        float res = (float)(t.Value);
        return res;
    }
    internal static float Atan2(float y, float x)
    {
        ReadOnlySpan<double> m = MTable;
        ReadOnlySpan<double> off = OffTable;
        ReadOnlySpan<double> sgn = SgnTable;
        Bits32 tx = new() { Value = x }, ty = new() { Value = y };
        uint ux = tx.Bits, uy = ty.Bits, ax = ux & (~0u >> 1), ay = uy & (~0u >> 1);
        if (!float.IsFinite(y) || !float.IsFinite(x))
        {
            if (float.IsNaN(y) || float.IsNaN(x)) return x + y;
            return Atan2OfInfinity(y, x, ux, uy);
        }
        if (ay == 0 && (ax == 0 || (ux >> 31) == 0)) return Atan2OfZero(ux, uy);
        uint gt = ay > ax ? 1u : 0u, i = (uy >> 31) * 4 + (ux >> 31) * 2 + gt;
        double zx = x, zy = y;
        double z = (m[(int)(gt)] * zx + m[(int)(1 - gt)] * zy) / (m[(int)(gt)] * zy + m[(int)(1 - gt)] * zx);
        double r;
        int d = (int)ax - (int)ay;
        if (d < (FarApartExponents) && d > (-(FarApartExponents)))
        {
            r = Quotient(z);
        }
        else
        {
            r = 1;
        }
        z *= sgn[(int)(gt)];
        r = z * r + off[(int)(i)];
        Bits64 res = new() { Value = r };
        if (((res.Bits + RoundingTestOffset) & RoundingTestMask) <= RoundingTestWidth)
        {
            if (ay < ax && ((ax - ay) >> 23 >= NegligibleQuotientExponent))
                return Atan2fTiny(y, x);
            r = Atan2Accurate(y, x, gt, (int)i);
        }
        float rf = (float)(r);
        return rf;
    }

    private static float Atan2OfInfinity(float y, float x, uint ux, uint uy)
    {
        bool yinf = float.IsInfinity(y), xinf = float.IsInfinity(x);
        if (yinf && xinf)
        {
            if ((ux >> 31) != 0)
                return (float)(2.356194490192345 * SgnTable[(int)(uy >> 31)]);
            else
                return (float)(0.7853981633974483 * SgnTable[(int)(uy >> 31)]);
        }
        if (xinf)
        {
            if ((ux >> 31) != 0)
                return (float)(Pi * SgnTable[(int)(uy >> 31)]);
            else
                return (float)(0.0 * SgnTable[(int)(uy >> 31)]);
        }
        return (float)(PiOver2 * SgnTable[(int)(uy >> 31)]);
    }

    private static float Atan2OfZero(uint ux, uint uy)
    {
        // y is a zero; x is a zero or positive
        if ((ux << 1) == 0)
        {
            uint j = (uy >> 31) * 4 + (ux >> 31) * 2;
            if ((ux >> 31) != 0)
                return (float)(OffTable[(int)j] + OfflTable[(int)j]);
            else
                return (float)(OffTable[(int)j]);
        }
        return (float)(0.0 * SgnTable[(int)(uy >> 31)]);
    }

    private static double Quotient(double z)
    {
        double z2 = z * z, z4 = z2 * z2, z8 = z4 * z4;
        double cn0 = CnTable[0] + z2 * CnTable[1];
        double cn2 = CnTable[2] + z2 * CnTable[3];
        double cn4 = CnTable[4] + z2 * CnTable[5];
        double cn6 = CnTable[6];
        cn0 += z4 * cn2;
        cn4 += z4 * cn6;
        cn0 += z8 * cn4;
        double cd0 = CdTable[0] + z2 * CdTable[1];
        double cd2 = CdTable[2] + z2 * CdTable[3];
        double cd4 = CdTable[4] + z2 * CdTable[5];
        double cd6 = CdTable[6];
        cd0 += z4 * cd2;
        cd4 += z4 * cd6;
        cd0 += z8 * cd4;
        return cn0 / cd0;
    }

    private static double Atan2Accurate(float y, float x, uint gt, int i)
    {
        double zx = x, zy = y;
        double zh, zl;
        if (gt == 0)
        {
            zh = zy / zx;
            zl = Math.FusedMultiplyAdd(zh, -zx, zy) / zx;
        }
        else
        {
            zh = zx / zy;
            zl = Math.FusedMultiplyAdd(zh, -zy, zx) / zy;
        }
        double z2l, z2h = Muldd(zh, zl, zh, zl, out z2l);

        double pl, ph = Polydd(z2h, z2l, 40, CTable, out pl);
        zh *= SgnTable[(int)(gt)];
        zl *= SgnTable[(int)(gt)];
        ph = Muldd(zh, zl, ph, pl, out pl);
        double sh = ph + OffTable[i], sl = ((OffTable[i] - sh) + ph) + pl + OfflTable[i];
        sh = Fasttwosum(sh, sl, out sl);
        Bits64 th = new() { Value = sh };
        if (sh + sh * 8.673617379884035e-19 == sh - sh * 8.673617379884035e-19)
        {
            if (sh * sl < 0) th.Bits -= (th.Bits & 0xfffffff) == 0 ? 1UL : 0UL;
            if (sh * sl > 0) th.Bits |= 1;
        }
        return th.Value;
    }
}
