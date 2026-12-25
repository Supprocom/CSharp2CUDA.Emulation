/* Correctly-rounded exponential function biased by 1 for binary32 value.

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
// ported to C# from src/binary32/expm1/expm1f.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathExpm1f
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's expm1; with other values, its result is no longer correctly rounded.
    private const uint
        PolynomialShiftedBits = 0x7c400000u, // |x| below 0.15625 takes the polynomial (bits shifted left by one)
        TinyShiftedBits = 0x676a09e8u, // |x| below 8.42937e-08: the result is x rounded up
        HugeShiftedBits = 0x8562e430u, // |x| from 88.7228: the result is -1, infinite or not finite
        MinusOneBits = 0xc18aa123u; // x below -17.3287: the result is -1 rounded toward zero

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's expm1; with other values, its result is no longer correctly rounded.
    private const double
        Log2Inverse = 46.16624130844683, // 32 / ln 2
        IntegerRounder = 6755399441055744.0, // 1.5 * 2^52: adding it leaves an integer in the low bits
        Log2InverseHigh = 46.16624128818512, // the upper part of 32 / ln 2
        Log2InverseLow = 2.026170940661134e-08; // what Log2InverseHigh leaves of 32 / ln 2

    private static ReadOnlySpan<double> CTable =>
    [
        1, 0.021660849391257477, 0.0002345984913513542, 1.6938658699950235e-06,
    ];

    private static ReadOnlySpan<double> ChTable =>
    [
        0.02166084939249829, 0.0002345961982022468, 1.6938509724129055e-06, 9.172562701702629e-09,
        3.973729405780548e-11, 1.4345723178374038e-13,
    ];

    private static ReadOnlySpan<double> TdTable =>
    [
        1.0, 1.0218971486541166, 1.0442737824274138, 1.0671404006768237,
        1.0905077326652577, 1.1143867425958924, 1.1387886347566916, 1.1637248587775775,
        1.189207115002721, 1.215247359980469, 1.241857812073484, 1.2690509571917332,
        1.2968395546510096, 1.3252366431597413, 1.3542555469368927, 1.383909881963832,
        1.4142135623730951, 1.4451808069770467, 1.4768261459394993, 1.5091644275934228,
        1.5422108254079407, 1.5759808451078865, 1.6104903319492543, 1.645755478153965,
        1.681792830507429, 1.718619298122478, 1.7562521603732995, 1.7947090750031072,
        1.8340080864093424, 1.8741676341103, 1.9152065613971474, 1.9571441241754002,
    ];

    private static ReadOnlySpan<double> BTable =>
    [
        0.49999999999999656, 0.16666666666667135, 0.041666666668544565, 0.008333333332479211,
        0.0013888886118215516, 0.00019841274040338812, 2.4816724201894197e-05, 2.755731951095977e-06,
    ];

    internal static float Expm1(float x)
    {
        ReadOnlySpan<double> c = CTable;
        ReadOnlySpan<double> ch = ChTable;
        ReadOnlySpan<double> td = TdTable;

        Bits32 t = new() { Value = x };
        double z = x;
        uint ux = t.Bits, ax = ux << 1;
        if (ax < PolynomialShiftedBits)
        {
            if (ax < TinyShiftedBits)
            {
                if (ax == 0x0u) return x;
                float res = MathF.FusedMultiplyAdd(MathF.Abs(x), 2.9802322e-08f, x);
                return res;
            }
            ReadOnlySpan<double> b = BTable;
            double z2 = z * z, z4 = z2 * z2;
            double p = z + z2 * ((b[0] + z * b[1]) + z2 * (b[2] + z * b[3]) + z4 * ((b[4] + z * b[5]) + z2 * (b[6] + z * b[7])));
            return (float)p;
        }
        if (ax >= HugeShiftedBits)
        {
            if (float.IsNaN(x)) return x + x;
            if ((ux >> 31) != 0)
            {
                return -1.0f + 1.4901161e-08f;
            }
            if (ax == (0xffu << 24)) return x * x;
            return 3.4028235e+38f * x;
        }
        double a = Log2Inverse * z, ia = Math.Round(a), h = a - ia, h2 = h * h;
        Bits64 u = new() { Value = ia + IntegerRounder };
        double c2 = c[2] + h * c[3], c0 = c[0] + h * c[1];
        Bits64 sv = new() { Bits = BitConverter.DoubleToUInt64Bits(td[(int)(u.Bits & 0x1f)]) + ((u.Bits >> 5) << 52) };
        double r = (c0 + h2 * c2) * sv.Value - 1.0;
        float ub = (float)(r), lb = (float)(r - sv.Value * 1.433306806575274e-10);
        if (ub != lb)
        {
            if (ux > MinusOneBits)
                return -1.0f + 1.4901161e-08f;

            double s = sv.Value;
            h = (Log2InverseHigh * z - ia) + Log2InverseLow * z;
            h2 = h * h;
            double w = s * h;
            r = (s - 1) + w * ((ch[0] + h * ch[1]) + h2 * ((ch[2] + h * ch[3]) + h2 * (ch[4] + h * ch[5])));
            ub = (float)(r);
        }
        return ub;
    }
}
