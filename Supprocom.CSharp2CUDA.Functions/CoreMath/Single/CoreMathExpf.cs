/* Correctly-rounded natural exponential function for binary32 value.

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
// ported to C# from src/binary32/exp/expf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

internal static class CoreMathExpf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's exp; with other values, its result is no longer correctly rounded.
    private const uint
        NonFiniteOrHugeShiftedBits = 0x8562e42eu, // |x| above 88.72, or x is not finite (bits shifted left by one)
        TinyShiftedBits = 0x6f93813eu, // |x| below 2.4e-05 (bits shifted left by one)
        UnderflowBits = 0xc2ce8ec0u, // x below -103.28: e^x is below the smallest float
        OverflowBits = 0x42b17217u; // x above 88.72: e^x is above the largest float

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's exp; with other values, its result is no longer correctly rounded.
    private const double
        Log2Inverse = 1.4426950408889634, // 1 / ln 2
        IntegerRounder = 105553116266496.0, // 1.5 * 2^46: adding it rounds to a multiple of 1/64
        Log2InverseHigh = 1.442695040255785, // the upper part of 1 / ln 2
        Log2InverseLow = 6.331784189566044e-10, // what Log2InverseHigh leaves of 1 / ln 2
        UnderflowFloor = 3.503246160812043e-46; // 2^-151, a quarter of the smallest float

    // exp2f.c and exp10f.c have the same table.
    internal static ReadOnlySpan<double> CTable =>
    [
        0.6931471805599453, 0.24022650695910072, 0.05550410866402609, 0.009618129107500536,
        0.001333362331326638, 0.00015403602972146417,
    ];

    private static ReadOnlySpan<double> BTable =>
    [
        1, 0.6931471805202393, 0.2402288551437867, 0.05550459682799693,
    ];

    private static ReadOnlySpan<ulong> TbTable =>
    [
        0x3ff0000000000000, 0x3ff02c9a3e778061, 0x3ff059b0d3158574, 0x3ff0874518759bc8,
        0x3ff0b5586cf9890f, 0x3ff0e3ec32d3d1a2, 0x3ff11301d0125b51, 0x3ff1429aaea92de0,
        0x3ff172b83c7d517b, 0x3ff1a35beb6fcb75, 0x3ff1d4873168b9aa, 0x3ff2063b88628cd6,
        0x3ff2387a6e756238, 0x3ff26b4565e27cdd, 0x3ff29e9df51fdee1, 0x3ff2d285a6e4030b,
        0x3ff306fe0a31b715, 0x3ff33c08b26416ff, 0x3ff371a7373aa9cb, 0x3ff3a7db34e59ff7,
        0x3ff3dea64c123422, 0x3ff4160a21f72e2a, 0x3ff44e086061892d, 0x3ff486a2b5c13cd0,
        0x3ff4bfdad5362a27, 0x3ff4f9b2769d2ca7, 0x3ff5342b569d4f82, 0x3ff56f4736b527da,
        0x3ff5ab07dd485429, 0x3ff5e76f15ad2148, 0x3ff6247eb03a5585, 0x3ff6623882552225,
        0x3ff6a09e667f3bcd, 0x3ff6dfb23c651a2f, 0x3ff71f75e8ec5f74, 0x3ff75feb564267c9,
        0x3ff7a11473eb0187, 0x3ff7e2f336cf4e62, 0x3ff82589994cce13, 0x3ff868d99b4492ed,
        0x3ff8ace5422aa0db, 0x3ff8f1ae99157736, 0x3ff93737b0cdc5e5, 0x3ff97d829fde4e50,
        0x3ff9c49182a3f090, 0x3ffa0c667b5de565, 0x3ffa5503b23e255d, 0x3ffa9e6b5579fdbf,
        0x3ffae89f995ad3ad, 0x3ffb33a2b84f15fb, 0x3ffb7f76f2fb5e47, 0x3ffbcc1e904bc1d2,
        0x3ffc199bdd85529c, 0x3ffc67f12e57d14b, 0x3ffcb720dcef9069, 0x3ffd072d4a07897c,
        0x3ffd5818dcfba487, 0x3ffda9e603db3285, 0x3ffdfc97337b9b5f, 0x3ffe502ee78b3ff6,
        0x3ffea4afa2a490da, 0x3ffefa1bee615a27, 0x3fff50765b6e4540, 0x3fffa7c1819e90d8,
    ];

    private static ReadOnlySpan<float> IrTable =>
    [
        float.PositiveInfinity, 0.0f,
    ];

    internal static float Exp(float x)
    {
        Bits32 t = new() { Value = x };
        double z = x, a = Log2Inverse * z;
        Bits64 u = new() { Value = a + IntegerRounder };
        uint ux = t.Bits << 1;
        if (ux > NonFiniteOrHugeShiftedBits || ux < TinyShiftedBits)
        {
            if (ux < TinyShiftedBits)
                return (float)(1.0 + z * (1 + z * 0.5));
            if (float.IsNaN(x)) return x + x;
            if (float.IsInfinity(x)) return IrTable[(int)(t.Bits >> 31)];
            if (t.Bits > UnderflowBits)
            {
                double y = 1.401298464324817e-45 + (z + 103.27892990343184) * 1.0108231726433641e-45;
                y = Math.Max(y, UnderflowFloor);
                return (float)y;
            }
            if (t.Bits >> 31 == 0 && t.Bits > OverflowBits) return float.PositiveInfinity;
        }
        double ia = IntegerRounder - u.Value, h = a + ia;
        Bits64 sv = new() { Bits = TbTable[(int)(u.Bits & 0x3f)] + ((u.Bits >> 6) << 52) };
        double h2 = h * h, r = ((BTable[0] + h * BTable[1]) + h2 * (BTable[2] + h * (BTable[3]))) * sv.Value;
        float ub = (float)r, lb = (float)(r - r * 1.45e-10);
        if (ub != lb)
        {
            h = (Log2InverseHigh * z + ia) + Log2InverseLow * z;
            double s = sv.Value;
            h2 = h * h;
            double w = s * h;
            r = s + w * ((CTable[0] + h * CTable[1]) + h2 * ((CTable[2] + h * CTable[3]) + h2 * (CTable[4] + h * CTable[5])));
            ub = (float)r;
        }
        return ub;
    }
}
