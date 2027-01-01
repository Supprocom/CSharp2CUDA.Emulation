/* Correctly-rounded hyperbolic sine function for binary32 value.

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
// ported to C# from src/binary32/sinh/sinhf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

internal static class CoreMathSinhf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's sinh; with other values, its result is no longer correctly rounded.
    private const uint
        OverflowShiftedBits = 0x8565a9f8u, // |x| above 89.416: the result is infinite (bits shifted left by one)
        PolynomialShiftedBits = 0x7c000000u, // |x| below 0.125 takes the odd polynomial
        CubeShiftedBits = 0x74250bfeu, // |x| up to 0.000558942: the result is x + x^3/6
        TinyShiftedBits = 0x66000000u; // |x| below 2.98023e-08: the result is x rounded away from zero

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's sinh; with other values, its result is no longer correctly rounded.
    private const double
        Log2Inverse = 46.16624130844683, // 32 / ln 2
        Log2InverseHigh = 46.16624128818512, // the upper part of 32 / ln 2
        Log2InverseLow = 2.026170940661134e-08; // what Log2InverseHigh leaves of 32 / ln 2

    private static ReadOnlySpan<uint> StArgument =>
    [
        CubeShiftedBits,
    ];

    private static ReadOnlySpan<float> StHigh =>
    [
        0.0005589425f,
    ];

    private static ReadOnlySpan<float> StLow =>
    [
        1.4551915e-11f,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        1, 0.021660849391257477, 0.0002345984913513542, 1.6938658699950235e-06,
    ];

    private static ReadOnlySpan<double> CpTable =>
    [
        0.16666666666666666, 0.00833333333335723, 0.00019841269076590929, 2.756514913511476e-06,
    ];

    internal static float Sinh(float x)
    {
        ReadOnlySpan<double> c = CTable;
        ReadOnlySpan<double> ch = CoreMathCoshf.ChTable;
        ReadOnlySpan<ulong> tb = CoreMathCoshf.TbTable;

        Bits32 t = new() { Value = x };
        double z = x;
        uint ux = t.Bits << 1;
        if (ux > OverflowShiftedBits)
        {
            float sgn = MathF.CopySign(2.0f, x);
            if (!float.IsFinite(x))
            {
                if (float.IsNaN(x)) return x + x;
                return x;
            }
            return sgn * 3.4028235e+38f;
        }
        if (ux < PolynomialShiftedBits)
        {
            if (ux <= CubeShiftedBits)
            {
                if (ux < TinyShiftedBits)
                {
                    return MathF.FusedMultiplyAdd(x, MathF.Abs(x), x);
                }
                if (StArgument[0] == ux)
                {
                    float sgn = MathF.CopySign(1.0f, x);
                    return sgn * StHigh[0] + sgn * StLow[0];
                }
                return (x * 0.16666667f) * (x * x) + x;
            }
            ReadOnlySpan<double> cp = CpTable;
            double z2 = z * z, z4 = z2 * z2;
            return (float)(z + (z2 * z) * ((cp[0] + z2 * cp[1]) + z4 * (cp[2] + z2 * (cp[3]))));
        }
        double a = Log2Inverse * z, ia = Math.Round(a), h = a - ia, h2 = h * h;
        Bits64 ja = new() { Value = ia + 6755399441055744.0 };
        long jp = (long)(ja.Bits), jm = -jp;
        Bits64 sp = new() { Bits = tb[(int)(jp & 31)] + ((ulong)(jp >> 5) << 52) }, sm = new() { Bits = tb[(int)(jm & 31)] + ((ulong)(jm >> 5) << 52) };
        double te = c[0] + h2 * c[2], to = (c[1] + h2 * c[3]);
        double rp = sp.Value * (te + h * to), rm = sm.Value * (te - h * to), r = rp - rm;
        float ub = (float)r, lb = (float)(r - 1.52e-10 * r);
        if (ub != lb)
        {
            h = (Log2InverseHigh * z - ia) + Log2InverseLow * z;
            h2 = h * h;
            te = ch[0] + h2 * ch[2] + (h2 * h2) * (ch[4] + h2 * ch[6]);
            to = ch[1] + h2 * (ch[3] + h2 * ch[5]);
            r = sp.Value * (te + h * to) - sm.Value * (te - h * to);
            ub = (float)r;
        }
        return ub;
    }
}
