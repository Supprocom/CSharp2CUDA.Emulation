/* Correctly-rounded biased argument natural logarithm function for binary32 value.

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
// ported to C# from src/binary32/log1p/log1pf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathLog1pf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's log1p; with other values, its result is no longer correctly rounded.
    private const uint
        MinusOneBits = 0xbf800000u, // x = -1, the end of the domain
        InfinityBits = 0x7f800000u, // positive infinity
        PolynomialBits = 0x3c880000u, // |x| below 0.0166016 takes the polynomial
        TinyBits = 0x33000000u; // |x| below 2.98023e-08: the result is x - x^2 rounded

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's log1p; with other values, its result is no longer correctly rounded.
    private const double
        Ln2 = 0.6931471805599453, // ln 2
        Ln2Low = 1.4286068203094173e-06, // what Ln2High leaves of ln 2
        Ln2High = 0.693145751953125; // the upper part of ln 2

    private static ReadOnlySpan<double> X0Table =>
    [
        0.9846153259277344, 0.9552239179611206, 0.9275362491607666, 0.9014084339141846,
        0.8767123222351074, 0.8533333539962769, 0.8311688899993896, 0.810126543045044,
        0.790123462677002, 0.7710843086242676, 0.7529411315917969, 0.7356321811676025,
        0.719101071357727, 0.7032966613769531, 0.6881721019744873, 0.6736842393875122,
        0.6597938537597656, 0.6464647054672241, 0.6336634159088135, 0.6213592290878296,
        0.6095237731933594, 0.5981308221817017, 0.5871559381484985, 0.5765765905380249,
        0.5663716793060303, 0.5565217733383179, 0.5470085144042969, 0.5378150939941406,
        0.5289256572723389, 0.5203251838684082, 0.5119999647140503, 0.5039370059967041,
    ];

    private static ReadOnlySpan<double> LixTable =>
    [
        0.015504246151250851, 0.04580949692638588, 0.07522340262177525, 0.10379681231873428,
        0.13157636524993893, 0.15860500597289098, 0.18492226772413786, 0.21056481754676373,
        0.2355660638728254, 0.2599575617004688, 0.2837682327459302, 0.3070250390308412,
        0.3297533590262705, 0.3519764827724638, 0.37371632412254996, 0.3949937654106705,
        0.41582783554970704, 0.43623667551594897, 0.45623735526113346, 0.4758458955673773,
        0.4950773264131371, 0.5139457827778414, 0.5324648417209502, 0.5506470937489146,
        0.5685047390885981, 0.5860489835469292, 0.6032909110533698, 0.6202404693671432,
        0.6369073914671951, 0.6533013092762884, 0.6694307228711411, 0.6853040068348488,
    ];

    private static ReadOnlySpan<double> BTable =>
    [
        1.0, -0.5, 0.333333333333704, -0.2500000000005929,
        0.1999999921853749, -0.16666665744658113, 0.1429098594542405, -0.125052714602758,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        0.9999999964978914, -0.49999999241150506, 0.33339251544971726, -0.2500690494115668,
    ];

    private static float Special(float x)
    {
        Bits32 t = new() { Value = x };
        if (x == -1.0f)
        {
            return float.NegativeInfinity;
        }
        if (float.IsPositiveInfinity(x)) return x;
        uint ax = t.Bits << 1;
        if (float.IsNaN(x)) return x + x;
        return float.NaN;
    }
    internal static float Log1p(float x)
    {
        Bits32 t = new() { Value = x };
        uint ux = t.Bits;
        if (ux >= MinusOneBits) return Special(x);
        uint ax = ux & (~0u >> 1);
        if (ax >= InfinityBits) return Special(x);
        return ax < PolynomialBits ? Log1pNearZero(x, ax) : Log1pFar(x);
    }

    private static float Log1pNearZero(float x, uint ax)
    {
        double z = x;
        if (ax < TinyBits)
        {
            if (ax == 0) return x;
            float res = MathF.FusedMultiplyAdd(x, -x, x);
            return res;
        }
        double z2 = z * z, z4 = z2 * z2;
        double f = z2 * ((BTable[1] + z * BTable[2]) + z2 * (BTable[3] + z * BTable[4]) + z4 * (BTable[5] + z * (BTable[6] + z * BTable[7])));
        Bits64 r = new() { Value = z + f };
        if ((r.Bits & 0xfffffffL) == 0) r.Value += 16384.0 * (f + (z - r.Value));
        return (float)(r.Value);
    }

    private static float Log1pFar(double x)
    {
        double z;
        Bits64 tp = new() { Value = x + 1.0 };
        int e = (int)((tp.Bits >> 52) - 0x3ff);
        ulong m52 = tp.Bits & (~0UL >> 12);
        uint j = (uint)((tp.Bits >> (52 - 5)) & 31);
        Bits64 xd = new() { Bits = m52 | ((ulong)0x3ff << 52) };
        z = xd.Value * X0Table[(int)(j)] - 1;

        double z2 = z * z, r = (Ln2 * e + LixTable[(int)(j)]) + z * ((CTable[0] + z * CTable[1]) + z2 * (CTable[2] + z * CTable[3]));
        const double eps = 2.1555e-11;
        float ub = (float)(r), lb = (float)(r - eps);
        if (ub != lb)
        {
            ub = Log1pAccurate(z, z2, e, (int)j);
        }
        return ub;
    }

    private static float Log1pAccurate(double z, double z2, int e, int j)
    {
        double z4 = z2 * z2, f = z2 * ((BTable[1] + z * BTable[2]) + z2 * (BTable[3] + z * BTable[4]) + z4 * (BTable[5] + z * (BTable[6] + z * BTable[7])));
        double lj = LixTable[(int)(j)] - 1.063904520037795e-11;

        double Lh = Ln2High * e, Ll = Ln2Low * e;
        Ll += z;
        double rh = Lh + lj, rl = ((Lh - rh) + lj) + (Ll + f);
        float fh = (float)(rh + rl);
        double Fl = (rh - (double)fh) + rl;
        float fl = (float)(Fl), tfl = fl * 2.0f;
        if ((fh + tfl) - fh == tfl)
            fl += MathF.CopySign(0.5f, (float)(Fl - (double)fl)) * MathF.Abs(fl);
        return fh + fl;
    }
}
