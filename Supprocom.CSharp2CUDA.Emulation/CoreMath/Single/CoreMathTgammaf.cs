/* Correctly-rounded true gamma function for binary32 value.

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
// ported to C# from src/binary32/tgamma/tgammaf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathTgammaf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's tgamma; with other values, its result is no longer correctly rounded.
    private const ulong
        RoundingTestOffset = 2, // added before the test for a result near a midpoint
        RoundingTestMask = 0xfffffff, // the low 28 bits of the double result
        TinyRoundingTestWidth = 4, // near zero, double results this close to a float midpoint are looked up
        RoundingTestWidth = 8; // elsewhere, double results this close to a float midpoint are looked up

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's tgamma; with other values, its result is no longer correctly rounded.
    private const uint
        TinyShiftedBits = 0x6d000000u; // |x| below 3.8147e-06 is computed from 1/x (bits shifted left by one)

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's tgamma; with other values, its result is no longer correctly rounded.
    private const float
        OverflowLimit = 35.0401f, // x from this: the result is infinite
        IntLimit = -2.1474836e+09f, // x from here down does not fit an int
        UnderflowLimit = -42.0f; // x below this: the result is a zero

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's tgamma; with other values, its result is no longer correctly rounded.
    private const double
        FactorStep = 1.0, // the step between the factors of a factorial
        ReciprocalLimit = -0.5; // steps at or below this divide instead of multiply

    private static ReadOnlySpan<uint> TbArgument =>
    [
        0x27de86a9u, 0x27e05475u, 0xb63befb3u, 0x3c7bb570u,
        0x41e886d1u, 0xc067d177u, 0xbd99da31u, 0xbf54c45au,
        0x41ee77feu, 0x3f843a64u,
    ];

    private static ReadOnlySpan<float> TbHigh =>
    [
        1.6190824e+14f, 1.606063e+14f, -357083.56f, 64.52887f,
        3.8014147e+29f, 0.24537095f, -13.9685545f, -6.6047926f,
        4.628778e+30f, 0.98198104f,
    ];

    private static ReadOnlySpan<float> TbLow =>
    [
        4194304.0f, 4194304.0f, 0.0078125f, 1.9073486e-06f,
        9.444733e+21f, 3.7252903e-09f, -2.3841858e-07f, 1.1920929e-07f,
        -1.323489e-23f, 1.4901161e-08f,
    ];

    private static ReadOnlySpan<float> SgnTable =>
    [
        5.877472e-39f, -5.877472e-39f,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        1.7877108988969403, 1.5591939012079508, 1.0510493266811867, 0.47065801829337245,
        0.18881863831977497, 0.058831548411746724, 0.017825943652294146, 0.004228758148929772,
        0.001097917853717287, 0.00019456568933897892, 5.197131759674315e-05, 4.914144140610218e-06,
        2.437173471710669e-06, -1.4461519623063317e-07, 1.8260131876052383e-07, -4.919948895618967e-08,
    ];

    internal static float Tgamma(float x)
    {
        Bits32 t = new() { Value = x };
        uint ax = t.Bits << 1;
        if (!float.IsFinite(x))
        {
            if (float.IsInfinity(x))
            {
                return (t.Bits >> 31) != 0 ? float.NaN : x;
            }
            return x + x;
        }
        double z = x;
        if (ax < TinyShiftedBits)
        {
            return TgammaNearZero(x);
        }
        float fx = MathF.Floor(x);
        if (x >= OverflowLimit)
        {
            return float.PositiveInfinity;
        }
        int k;
        if (x <= IntLimit)
        {
            k = int.MinValue;
        }
        else
        {
            k = (int)(fx);
        }
        if (fx == x)
        {
            return TgammaOfInteger(x, k);
        }
        if (x < UnderflowLimit)
        {
            ReadOnlySpan<float> sgn = SgnTable;
            return 5.877472e-39f * sgn[k & 1];
        }
        ReadOnlySpan<double> c = CTable;
        double m = z - 2.875, i = Math.Round(m), step = Math.CopySign(1.0, i);
        double d = m - i, d2 = d * d, d4 = d2 * d2, d8 = d4 * d4;
        double f = (c[0] + d * c[1]) + d2 * (c[2] + d * c[3]) + d4 * ((c[4] + d * c[5]) + d2 * (c[6] + d * c[7]))
          + d8 * ((c[8] + d * c[9]) + d2 * (c[10] + d * c[11]) + d4 * ((c[12] + d * c[13]) + d2 * (c[14] + d * c[15])));
        double w = Product(z, i, step);
        if (i <= ReciprocalLimit) w = 1 / w;
        f *= w;
        Bits64 rt = new() { Value = f };
        float r = (float)(f);
        if (((rt.Bits + RoundingTestOffset) & RoundingTestMask) < RoundingTestWidth)
        {
            for (int j = 0; j < TbArgument.Length; j++)
            {
                if (t.Bits == TbArgument[j]) return TbHigh[j] + TbLow[j];
            }
        }
        return r;
    }

    private static float TgammaNearZero(float x)
    {
        double z = x;
        uint bits = BitConverter.SingleToUInt32Bits(x);
        double d0 = (0.9890559953279725 - 0.9074790760808863 * z) * z - 0.5772156649015329;
        double f0 = 1.0 / z + d0;
        float r0 = (float)(f0);
        Bits64 rt0 = new() { Value = f0 };
        if (((rt0.Bits + RoundingTestOffset) & RoundingTestMask) < TinyRoundingTestWidth)
        {
            for (int n0 = 0; n0 < TbArgument.Length; n0++)
                if (bits == TbArgument[n0]) return TbHigh[n0] + TbLow[n0];
        }
        return r0;
    }

    private static float TgammaOfInteger(float x, int k)
    {
        if (x == 0.0f)
        {
            return 1.0f / x;
        }
        if (x < 0.0f)
        {
            return float.NaN;
        }
        double t0 = 1, x0 = 1;
        for (int n = 1; n < k; n++, x0 += FactorStep) t0 *= x0;
        return (float)(t0);
    }

    private static double Product(double z, double i, double step)
    {
        int jm = (int)(Math.Abs(i));
        double w = 1;
        if (jm != 0)
        {
            z -= 0.5 + step * 0.5;
            w = z;
            for (int j = jm - 1; j != 0; j--) { z -= step; w *= z; }
        }
        return w;
    }
}
