/* Correctly-rounded inverse hyperbolic sine function for binary32 format.

Copyright (c) 2023 Alexei Sibidanov.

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
// ported to C# from src/binary32/asinh/asinhf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

internal static class CoreMathAsinhf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's asinh; with other values, its result is no longer correctly rounded.
    private const uint
        CentralPathBits = 0x3e815667u, // |x| up to 0.252612 takes the odd polynomial
        TinyBits = 0x39ddb3d7u; // |x| up to 0.000422864: the result is x rounded toward zero

    private const long
        RoundingTestMask = 0xfffffffL; // the low 28 bits of the double result

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's asinh; with other values, its result is no longer correctly rounded.
    private const int
        RoundingTestOffset = 259000, // added before the test for a result near a midpoint
        RoundingTestWidth = 260000; // double results this close to a float midpoint are redone

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's asinh; with other values, its result is no longer correctly rounded.
    private const double
        Ln2Low = 1.4286068203094173e-06, // what Ln2High leaves of ln 2
        Ln2High = 0.693145751953125; // the upper part of ln 2

    private static ReadOnlySpan<double> CTable =>
    [
        0.1666666666666666, -0.07499999999987002, 0.04464285709978007, -0.03038193899998537,
        0.022371820451468214, -0.017341279402218638, 0.013747204759994313, -0.009357447726757803,
    ];

    internal static float Asinh(float x)
    {
        ReadOnlySpan<double> ix = CoreMathAcoshf.IxTable;
        ReadOnlySpan<double> lix = CoreMathAcoshf.LixTable;
        Bits32 t = new() { Value = x };
        t.Bits &= ~0u >> 1;
        double xs = x;
        if (t.Bits <= CentralPathBits)
        {
            if (t.Bits <= TinyBits)
            {
                if (t.Bits == 0) return x;
                float res = MathF.FusedMultiplyAdd(x, -2.9802322e-08f, x);
                return res;
            }
            ReadOnlySpan<double> c = CTable;
            double x2 = xs * xs, x4 = x2 * x2, x8 = x4 * x4;
            double f = x2 * (((c[0] + x2 * c[1]) + x4 * (c[2] + x2 * c[3])) + x8 * ((c[4] + x2 * c[5]) + x4 * (c[6] + x2 * c[7])));
            double r = xs - xs * f;
            return (float)r;
        }
        else
        {
            if (!float.IsFinite(x)) return x + x;
            double xd = Math.Abs(xs), x2 = xd * xd;
            Bits64 tp = new() { Value = xd + Math.Sqrt(x2 + 1) };
            ulong m = tp.Bits & (~(ulong)0 >> 12);
            int j = (int)((m + ((long)1 << (52 - 8))) >> (52 - 7));
            int e = (int)((tp.Bits >> 52) - 0x3ff);
            Bits64 w = new() { Bits = m | (ulong)0x3ff << 52 };
            double z = w.Value * ix[j] - 1.0;
            ReadOnlySpan<double> c = CoreMathAcoshf.CTable2;
            double z2 = z * z;
            Bits64 r = new() { Value = ((lix[128] * e + lix[j]) + z * c[0]) + z2 * (c[1] + z * c[2]) };
            if (((r.Bits + RoundingTestOffset) & RoundingTestMask) < RoundingTestWidth)
            {
                r.Value = AsinhAccurate(z, e, j);
            }
            return (float)(Math.CopySign(r.Value, xs));
        }
    }

    private static double AsinhAccurate(double z, int e, int j)
    {
        ReadOnlySpan<double> cp = CoreMathAcoshf.CpTable;
        double z2 = z * z;
        double c0 = cp[0] + z * cp[1];
        double c2 = cp[2] + z * cp[3];
        double c4 = cp[4] + z * cp[5];
        c0 += z2 * (c2 + z2 * c4);

        double Lh = Ln2High * e, Ll = Ln2Low * e;
        Bits64 r = new() { Value = (z * c0 + (Ll + CoreMathAcoshf.LixTable[j])) + Lh };
        if ((r.Bits & RoundingTestMask) == 0)
        {
            double h = (z * c0 + (Ll + CoreMathAcoshf.LixTable[j])) + (Lh - r.Value);
            r.Value = r.Value + 64 * h;
        }
        return r.Value;
    }
}
