/* Correctly-rounded 10^x function for binary32 value.

Copyright (c) 2023-2025 Alexei Sibidanov.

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
// ported to C# from src/binary32/exp10/exp10f.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathExp10f
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's exp10; with other values, its result is no longer correctly rounded.
    private const uint
        NonFiniteOrHugeShiftedBits = 0x84344134u, // |x| above 38.5318, or x is not finite (bits shifted left by one)
        TinyShiftedBits = 0x72adf1c6u, // |x| below 0.000205013
        UnderflowBits = 0xc23369f4u, // x below -44.8535: 10^x is below the smallest float
        NegativeBits = 0x80000000u, // the sign bit
        LastPowerOfTenExponent = 26; // exponent offsets above this belong to no integer up to 10

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's exp10; with other values, its result is no longer correctly rounded.
    private const double
        Log10Of2Inverse = 106.30169903639559, // 32 log2 10
        Log10Of2InverseHigh = 3.3219280913472176, // the upper part of log2 10
        Log10Of2InverseLow = 3.5401447880558664e-09, // what Log10Of2InverseHigh leaves of log2 10
        UnderflowFloor = 3.503246160812043e-46; // 2^-151, a quarter of the smallest float

    private static ReadOnlySpan<double> CTable =>
    [
        0.6931471805599453, 0.24022650695910072, 0.05550410866402609, 0.009618129107500536,
        0.001333362331326638, 0.00015403602972146417,
    ];

    private static ReadOnlySpan<double> BTable =>
    [
        1, 0.021660849391257477, 0.0002345984913513542, 1.6938658699950235e-06,
    ];

    private static ReadOnlySpan<ulong> TbTable =>
    [
        0x3ff0000000000000, 0x3ff059b0d3158574, 0x3ff0b5586cf9890f, 0x3ff11301d0125b51,
        0x3ff172b83c7d517b, 0x3ff1d4873168b9aa, 0x3ff2387a6e756238, 0x3ff29e9df51fdee1,
        0x3ff306fe0a31b715, 0x3ff371a7373aa9cb, 0x3ff3dea64c123422, 0x3ff44e086061892d,
        0x3ff4bfdad5362a27, 0x3ff5342b569d4f82, 0x3ff5ab07dd485429, 0x3ff6247eb03a5585,
        0x3ff6a09e667f3bcd, 0x3ff71f75e8ec5f74, 0x3ff7a11473eb0187, 0x3ff82589994cce13,
        0x3ff8ace5422aa0db, 0x3ff93737b0cdc5e5, 0x3ff9c49182a3f090, 0x3ffa5503b23e255d,
        0x3ffae89f995ad3ad, 0x3ffb7f76f2fb5e47, 0x3ffc199bdd85529c, 0x3ffcb720dcef9069,
        0x3ffd5818dcfba487, 0x3ffdfc97337b9b5f, 0x3ffea4afa2a490da, 0x3fff50765b6e4540,
    ];

    private static ReadOnlySpan<float> ExTable =>
    [
        10, 100, 1000, 10000,
        100000, 1000000, 10000000, 100000000,
        1000000000, 10000000000,
    ];

    private static ReadOnlySpan<float> IrTable =>
    [
        float.PositiveInfinity, 0.0f,
    ];

    internal static float Exp10(float x)
    {
        ReadOnlySpan<double> c = CTable;
        ReadOnlySpan<double> b = BTable;
        ReadOnlySpan<ulong> tb = TbTable;
        ReadOnlySpan<float> ex = ExTable;

        Bits32 t = new() { Value = x };
        double z = x;
        uint ux = t.Bits << 1;
        if (ux > NonFiniteOrHugeShiftedBits || ux < TinyShiftedBits)
        {
            if (ux < TinyShiftedBits)
                return (float)(1.0 + z * (2.302585092994046 + z * (2.650949055239199 + z * 2.034678592293476)));
            if (!float.IsFinite(x))
            {
                if (float.IsNaN(x)) return x + x;
                ReadOnlySpan<float> ir = IrTable;
                return ir[(int)(t.Bits >> 31)];
            }
            if (t.Bits > UnderflowBits)
            {
                double y = 1.401298464324817e-45 + (z + 44.8534693539332) * 2.3275063689815626e-45;
                y = Math.Max(y, UnderflowFloor);
                return (float)y;
            }
            if (t.Bits < NegativeBits)
            {
                return float.PositiveInfinity;
            }
        }
        if ((t.Bits << 12) == 0)
        {
            uint k = (t.Bits >> 20) - 1016;
            if (k <= LastPowerOfTenExponent)
            {
                uint bt = 1u << (int)k, msk = 0x7551101;
                if ((bt & msk) != 0) return ex[BitOperations.PopCount(msk & (bt - 1))];
            }
        }
        double a = Log10Of2Inverse * z, ia = Math.Round(a), h = a - ia;
        long ja = (long)(ia);
        Bits64 sv = new() { Bits = tb[(int)(ja & 0x1f)] + ((ulong)(ja >> 5) << 52) };
        double h2 = h * h, r = ((b[0] + h * b[1]) + h2 * (b[2] + h * (b[3]))) * (sv.Value);
        float ub = (float)(r), lb = (float)(r - r * 1.45e-10);
        if (ub != lb)
        {
            h = (Log10Of2InverseHigh * z - ia * 0.03125) + Log10Of2InverseLow * z;
            double s = sv.Value;
            h2 = h * h;
            double w = s * h;
            r = s + w * ((c[0] + h * c[1]) + h2 * ((c[2] + h * c[3]) + h2 * (c[4] + h * c[5])));
            ub = (float)(r);
        }
        return ub;
    }
}
