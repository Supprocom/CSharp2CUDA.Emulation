/* Correctly-rounded arc-sine function for binary32 value.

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
// ported to C# from src/binary32/asin/asinf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathAsinf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's asin; with other values, its result is no longer correctly rounded.
    private const uint
        OneShiftedBits = 0x7f << 24, // |x| = 1 (bits shifted left by one)
        CentralPathShiftedBits = 0x7ec29000u, // |x| below 0.880005 takes the single polynomial
        TinyShiftedBits = 115 << 24, // |x| below 2^-12
        HalfShiftedBits = 0x7eu << 24, // |x| = 0.5
        FirstHardCaseShiftedBits = 0x7e55688au, // |x| = 0.666813, an input the polynomial misrounds
        SecondHardCaseShiftedBits = 0x7e107434u; // |x| = 0.532137, an input the polynomial misrounds

    private static ReadOnlySpan<double> BTable =>
    [
        1.000000000000001, 0.16666694674143204, 0.07497112542795417, 0.0458179575336707,
        0.005331008900413985, 0.34410258152367046, -2.680930042099564, 15.541270760972983,
        -63.17329833405016, 184.79515144873312, -390.0198166803775, 589.2790780950768,
        -621.89777643639, 435.8403729646551, -182.48552714860514, 34.63705332873756,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        0.1666666666666473, 0.07500000000425495, 0.044642856775806136, 0.030381960865898193,
        0.022371723076598973, 0.01736016508415668, 0.01388117521087077, 0.012193412697105537,
        0.0064317722535114155, 0.019772599269663224, -0.016582844751635805, 0.03214361520381252,
    ];

    private static ReadOnlySpan<double> CTable2 =>
    [
        1.4142135623730947, 0.11785113019794026, 0.026516504277464867, 0.007891817376506467,
        0.0026853981502991025, 0.000988848836905083, 0.00038253952347123667, 0.00015842231966484147,
        5.141249514992934e-05, 5.100236375743145e-05, -1.66352623873716e-05, 2.1931983490736225e-05,
    ];

    private static float Special(float x)
    {
        Bits32 t = new() { Value = x };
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
    internal static float Asin(float x)
    {
        const double pi2 = 1.5707963267948966;
        double xs = x, r;
        Bits32 t = new() { Value = x };
        uint ax = t.Bits << 1;
        if (ax > OneShiftedBits) return Special(x);
        if (ax < CentralPathShiftedBits)
        {
            if (ax < TinyShiftedBits)
            {
                return MathF.FusedMultiplyAdd(x, 2.9802322387695312e-08f, x);
            }
            ReadOnlySpan<double> b = BTable;
            double z = xs, z2 = z * z, z4 = z2 * z2, z8 = z4 * z4, z16 = z8 * z8;
            r = z * ((((b[0] + z2 * b[1]) + z4 * (b[2] + z2 * b[3])) + z8 * ((b[4] + z2 * b[5]) + z4 * (b[6] + z2 * b[7]))) +
                  z16 * (((b[8] + z2 * b[9]) + z4 * (b[10] + z2 * b[11])) + z8 * ((b[12] + z2 * b[13]) + z4 * (b[14] + z2 * b[15]))));
            float ub = (float)(r), lb = (float)(r - z * 9.015999891115456e-10);
            if (ub == lb) return ub;
        }
        if (ax < (HalfShiftedBits))
        {
            ReadOnlySpan<double> c = CTable;
            double z = xs, z2 = z * z, c0 = Poly12(z2, c);
            r = z + (z * z2) * c0;
        }
        else
        {
            if (ax == FirstHardCaseShiftedBits) return MathF.CopySign(0.72992426f, x) + MathF.CopySign(1.4901161e-08f, x);
            if (ax == SecondHardCaseShiftedBits) return MathF.CopySign(0.56112206f, x) + MathF.CopySign(1.4901161e-08f, x);
            double bx = Math.Abs(xs);
            double z = 1.0 - bx;
            double s = Math.Sqrt(z);
            ReadOnlySpan<double> c = CTable2;
            r = pi2 - s * Poly12(z, c);
            r = Math.CopySign(r, xs);
        }
        return (float)(r);
    }
}
