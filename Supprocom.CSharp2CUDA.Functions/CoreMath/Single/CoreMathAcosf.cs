/* Correctly-rounded arc-cosine function for binary32 value.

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
// ported to C# from src/binary32/acos/acosf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

internal static class CoreMathAcosf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's acos; with other values, its result is no longer correctly rounded.
    private const uint
        OneShiftedBits = 0x7f << 24, // |x| = 1 (bits shifted left by one)
        CentralPathShiftedBits = 0x7ec2a1dcu, // |x| below 0.880141 takes the single polynomial
        NegligibleShiftedBits = 0x40000000u, // |x| below 1.0842e-19: the result is pi/2 rounded
        HalfShiftedBits = 0x7eu << 24, // |x| = 0.5
        FirstHardCaseBits = 0x328885a3u, // x = 1.58933e-08, an input the polynomial misrounds
        SecondHardCaseBits = 0x39826222u; // x = 0.000248686, an input the polynomial misrounds

    // UGG override: UGG7001
    // Why: these are the tails CORE-MATH's acos adds to pi and pi/2; with other values, its result is no longer correctly rounded.
    private const float
        PiTail = -5.9604645e-08f, // -2^-24, added to the float pi for acos(-1)
        HalfPiTail = -4.371139e-08f; // pi/2 less its nearest float

    private static ReadOnlySpan<double> OTable =>
    [
        0, 3.141592653589793,
    ];

    private static ReadOnlySpan<double> BTable =>
    [
        0.9999999997220561, 0.1666675305523315, 0.07491953938381704, 0.047534405138862854,
        -0.024905344107261872, 0.6698889818036169, -5.003757071019054, 27.02642690834356,
        -103.66551324982036, 288.04495822181497, -580.9121849063603, 842.6925540871983,
        -857.2868238883075, 581.0567760763246, -235.92908248702702, 43.51567221246845,
    ];

    // asinf.c has the same two tables.
    internal static ReadOnlySpan<double> CTable =>
    [
        0.1666666666666473, 0.07500000000425495, 0.044642856775806136, 0.030381960865898193,
        0.022371723076598973, 0.01736016508415668, 0.01388117521087077, 0.012193412697105537,
        0.0064317722535114155, 0.019772599269663224, -0.016582844751635805, 0.03214361520381252,
    ];

    internal static ReadOnlySpan<double> CTable2 =>
    [
        1.4142135623730947, 0.11785113019794026, 0.026516504277464867, 0.007891817376506467,
        0.0026853981502991025, 0.000988848836905083, 0.00038253952347123667, 0.00015842231966484147,
        5.141249514992934e-05, 5.100236375743145e-05, -1.66352623873716e-05, 2.1931983490736225e-05,
    ];

    private static float Special(float x)
    {
        Bits32 t = new() { Value = x };
        if (t.Bits == (0x7fu << 23)) return 0.0f;
        if (t.Bits == (0x17fu << 23)) return float.Pi + PiTail;
        uint ax = t.Bits << 1;
        if (float.IsNaN(x)) return x + x;
        return float.NaN;
    }
    private static double Poly12(double z, ReadOnlySpan<double> c)
    {
        double z2 = z * z, z4 = z2 * z2;
        double c0 = c[0] + z * c[1];
        double c2 = c[2] + z * c[3];
        double c4 = c[4] + z * c[5];
        double c6 = c[6] + z * c[7];
        double c8 = c[8] + z * c[9];
        double c10 = c[10] + z * c[11];
        c0 += c2 * z2;
        c4 += c6 * z2;
        c8 += z2 * c10;
        c0 += z4 * (c4 + z4 * c8);
        return c0;
    }
    internal static float Acos(float x)
    {
        ReadOnlySpan<double> o = OTable;
        double xs = x, r;
        Bits32 t = new() { Value = x };
        uint ax = t.Bits << 1;
        if (ax >= OneShiftedBits) return Special(x);
        if (ax < CentralPathShiftedBits)
        {
            ReadOnlySpan<double> b = BTable;
            if (ax < NegligibleShiftedBits)
            {
                return (float.Pi / 2) + HalfPiTail;
            }
            double z = xs, z2 = z * z, z4 = z2 * z2, z8 = z4 * z4, z16 = z8 * z8;
            r = z * ((((b[0] + z2 * b[1]) + z4 * (b[2] + z2 * b[3])) + z8 * ((b[4] + z2 * b[5]) + z4 * (b[6] + z2 * b[7]))) +
                  z16 * (((b[8] + z2 * b[9]) + z4 * (b[10] + z2 * b[11])) + z8 * ((b[12] + z2 * b[13]) + z4 * (b[14] + z2 * b[15]))));
            float ub = (float)(1.5707963270725467 - r), lb = (float)(1.5707963265172467 - r);
            if (ub == lb) return ub;
        }
        if (ax < (HalfShiftedBits))
        {
            ReadOnlySpan<double> c = CTable;
            if (t.Bits == FirstHardCaseBits) return 1.5707964f + 2.9802322e-08f;
            if (t.Bits == SecondHardCaseBits) return 1.5705477f + 2.9802322e-08f;
            double x2 = xs * xs;
            r = ((double.Pi / 2) - xs) - (xs * x2) * Poly12(x2, c);
        }
        else
        {
            ReadOnlySpan<double> c = CTable2;
            double bx = Math.Abs(xs);
            double z = 1.0 - bx;
            double s = Math.CopySign(Math.Sqrt(z), xs);
            r = o[(int)(t.Bits >> 31)] + s * Poly12(z, c);
        }
        return (float)r;
    }
}
