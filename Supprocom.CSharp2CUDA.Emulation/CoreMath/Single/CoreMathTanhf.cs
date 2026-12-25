/* Correctly-rounded hyperbolic tangent function for binary32 value.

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
// ported to C# from src/binary32/tanh/tanhf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathTanhf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's tanh; with other values, its result is no longer correctly rounded.
    private const int
        SmallExponent = 115, // |x| below 2^-12: a short polynomial
        TinyExponent = 102; // |x| below 2^-25: the result is x rounded toward zero

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's tanh; with other values, its result is no longer correctly rounded.
    private const uint
        SaturationShiftedBits = 0x41102cb3u << 1; // |x| above 9.01091: the result is 1 rounded toward zero (bits shifted left by one)

    private static ReadOnlySpan<float> IrTable =>
    [
        1.0f, -1.0f,
    ];

    private static ReadOnlySpan<double> CnTable =>
    [
        1.0, 0.14869591254532963, 0.00551287098907202, 7.653349704714027e-05,
        4.4724281332217524e-07, 1.0666590627970085e-09, 8.352093632538344e-13, 9.376645859884988e-17,
    ];

    private static ReadOnlySpan<double> CdTable =>
    [
        1.0, 0.4820292458786627, 0.03285595294862704, 0.0007262056643542124,
        6.510296665448557e-06, 2.4619801106746077e-08, 3.5204157099784045e-11, 1.2726168760182741e-14,
    ];

    internal static float Tanh(float x)
    {
        double z = x;
        Bits32 t = new() { Value = x };
        uint ux = t.Bits;
        int e = (int)((ux >> 23) & 0xff);
        if (!float.IsFinite(x))
        {
            if (float.IsNaN(x)) return x + x;
            ReadOnlySpan<float> ir = IrTable;
            return ir[(int)(ux >> 31)];
        }
        if (e < SmallExponent)
        {
            if (e < TinyExponent)
            {
                if ((ux << 1) == 0) return x;
                float res = MathF.FusedMultiplyAdd(-x, MathF.Abs(x), x);
                return res;
            }
            float x2 = x * x;
            return MathF.FusedMultiplyAdd(x, -0.33333334f * x2, x);
        }
        if ((ux << 1) > (SaturationShiftedBits))
            return MathF.CopySign(1.0f, x) - MathF.CopySign(2.9802322e-08f, x);
        double z2 = z * z, z4 = z2 * z2, z8 = z4 * z4;
        ReadOnlySpan<double> cn = CnTable;
        ReadOnlySpan<double> cd = CdTable;
        double n0 = cn[0] + z2 * cn[1], n2 = cn[2] + z2 * cn[3], n4 = cn[4] + z2 * cn[5], n6 = cn[6] + z2 * cn[7];
        n0 += z4 * n2;
        n4 += z4 * n6;
        n0 += z8 * n4;
        double d0 = cd[0] + z2 * cd[1], d2 = cd[2] + z2 * cd[3], d4 = cd[4] + z2 * cd[5], d6 = cd[6] + z2 * cd[7];
        d0 += z4 * d2;
        d4 += z4 * d6;
        d0 += z8 * d4;
        double r = z * n0 / d0;
        return (float)(r);
    }
}
