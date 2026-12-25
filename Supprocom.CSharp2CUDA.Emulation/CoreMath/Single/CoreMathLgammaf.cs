/* Correctly-rounded logarithm of the absolute value of the gamma function for binary32 value.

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
// ported to C# from src/binary32/lgamma/lgammaf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathLgammaf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's lgamma; with other values, its result is no longer correctly rounded.
    private const ulong
        RoundingTestOffset = 5, // added before the test for a result near a midpoint
        RoundingTestMask = 0xfffffff, // the low 28 bits of the double result
        RoundingTestWidth = 31u; // double results this close to a float midpoint are looked up

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's lgamma; with other values, its result is no longer correctly rounded.
    private const float
        RationalNearZeroLimit = 0.66015625f, // |x| below this takes the first rational function
        AsymptoticLimit = 3.3730965f, // |x| above this takes Stirling's series
        LinearLimit = 4.0850034e+36f, // x from this is computed by one fused multiply-add
        CorrectionLimit = 1048576.0f, // |x| from 2^20 needs no correction term
        OneTermLimit = 1198.0f, // |x| above this: one correction term
        TwoTermLimit = 73.90082f, // |x| above this: two correction terms
        FourTermLimit = 10.666667f; // |x| above this: four correction terms

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's lgamma; with other values, its result is no longer correctly rounded.
    private const uint
        FirstZeroLowerBits = 0x402f95c2u, // the start of the interval around the zero near -2.75
        FirstZeroUpperBits = 0x40301b93u, // its end
        SecondZeroLowerBits = 0x401ceccbu, // the start of the interval around the zero near -2.46
        SecondZeroUpperBits = 0x401d95cau, // its end
        ThirdZeroLowerBits = 0x40492009u, // the start of the interval around the zero near -3.14
        ThirdZeroUpperBits = 0x404940efu; // its end

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's lgamma; with other values, its result is no longer correctly rounded.
    private const double
        NearZeroScale = 4.246153550603663, // the scale of the first rational function
        MiddleScale = 4.949273735344536; // the scale of the second rational function

    private static ReadOnlySpan<uint> TbArgument =>
    [
        0x1b7679ffu, 0x1e88452du, 0x2ad345deu, 0x39eefe83u,
        0x3b7c53aau, 0x42468b59u, 0x449acf07u, 0x46541516u,
        0x46b16323u, 0x4f3f94c0u, 0x50522f52u, 0x65fca09fu,
        0x716e5dd5u, 0x77ac5674u, 0x7943def8u, 0x8212e5b3u,
        0x9b7679ffu, 0x9e88452du, 0xa77a8e47u, 0xaa6c2dffu,
        0xaba1bf3au, 0xb0d6f2cau, 0xb0e17820u, 0xc02c060fu,
        0xc134eb14u, 0xc33139a3u, 0xc6f7e151u,
    ];

    private static ReadOnlySpan<float> TbHigh =>
    [
        49.944508f, 45.685104f, 28.611061f, 7.6930943f,
        5.5574193f, 143.14708f, 7578.813f, 115584.21f,
        205035.48f, 6.714728e+10f, 3.1553218e+11f, 7.808042e+24f,
        8.054994e+31f, 5.3780532e+35f, 5.030268e+36f, 85.1194f,
        49.944508f, 45.685104f, 33.29256f, 29.192766f,
        27.491884f, 20.276049f, 20.228262f, -0.08386972f,
        -16.917032f, -742.2763f, -297142.94f,
    ];

    private static ReadOnlySpan<float> TbLow =>
    [
        -9.536743e-07f, -9.536743e-07f, 4.7683716e-07f, -1.1920929e-07f,
        1.1920929e-07f, 3.8146973e-06f, -0.00012207031f, 0.001953125f,
        -0.00390625f, -1024.0f, -8192.0f, -1.4411519e+17f,
        1.2089258e+24f, -9.9035203e+27f, 7.9228163e+28f, -1.9073486e-06f,
        -9.536743e-07f, -9.536743e-07f, -9.536743e-07f, -4.7683716e-07f,
        -4.7683716e-07f, -4.7683716e-07f, 4.7683716e-07f, 1.8626451e-09f,
        -4.7683716e-07f, -1.5258789e-05f, -0.0078125f,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        4.0, -3.7392088021786822, 1.2780132969493234, -0.22899788751887007,
        0.025330969591019943, -0.0019036696909283705, 0.00010351520901665411, -4.131827870010798e-06,
    ];

    private static ReadOnlySpan<double> CTable2 =>
    [
        0.9999999999999756, -0.4999999999895039, 0.33333333159684553, -0.2499998558809608,
        0.19999326364239384, -0.16648082067582767, 0.13983949497072432, -0.09792103500684109,
    ];

    private static ReadOnlySpan<double> IlTable =>
    [
        9.372730068330667e-18, 0.06062462181643487, 0.11778303565638353, 0.17185025692665928,
        0.2231435513142097, 0.2719337154836418, 0.3184537311185346, 0.3629054936893685,
        0.40546510810816444, 0.4462871026284195, 0.48550781578170077, 0.5232481437645479,
        0.5596157879354228, 0.5947071077466928, 0.6286086594223742, 0.661398482245365,
    ];

    private static ReadOnlySpan<double> IxTable =>
    [
        1.0, 0.9411764705882353, 0.8888888888888888, 0.8421052631578947,
        0.8, 0.7619047619047619, 0.7272727272727273, 0.6956521739130435,
        0.6666666666666666, 0.64, 0.6153846153846154, 0.5925925925925926,
        0.5714285714285714, 0.5517241379310345, 0.5333333333333333, 0.5161290322580645,
    ];

    private static ReadOnlySpan<double> RnTable =>
    [
        -21.02242974712385, -5.2778355372066486, 1.0000000000070894, -2.5841418677193797,
        -1.6593264187887429, -1.291958597504499, -1.1075438471412518, -1.0223486918257203,
    ];

    private static ReadOnlySpan<double> RdTable =>
    [
        -41.71231062445876, -8.19318858118602, -3.5633472115484848, -2.1293437187570254,
        -1.491491016168074, -1.2138533890414456, -1.0760801136819742, -1.0134457501866234,
    ];

    private static ReadOnlySpan<double> CTable3 =>
    [
        0.08333333332119137, -0.002777571142708969,
    ];

    private static ReadOnlySpan<double> CTable4 =>
    [
        0.08333333333290953, -0.0027777773522524095, 0.0007935128869641844, -0.0005771890268644819,
    ];

    private static ReadOnlySpan<double> CTable5 =>
    [
        0.08333333333309598, -0.002777777717605562, 0.0007936447627791816, -0.0005949176485969618,
        0.0008316045241367893, -0.0017144163881980096, 0.003738059988828462, -0.00511695529630956,
    ];

    private static ReadOnlySpan<double> RnTable2 =>
    [
        -44.80915068895768, -9.412835290371454, -3.443662014713007, -1.4777007076373339,
        -0.6141091163391442, -0.23157674609865453, -0.048874810545154704,
    ];

    private static ReadOnlySpan<double> RdTable2 =>
    [
        -82.27591560063709, -14.56281571764002, -5.201990312146981, -2.293271883973741,
        -1.0742628098109357, -0.44083977020065385, -0.15523770855500355, -0.027342864372157546,
    ];

    private static ReadOnlySpan<double> CTable6 =>
    [
        -1.9143501856115988, 9.57518947570967, -20.095134916873302, 62.627282710722085,
        -194.766146075866, 646.9063894581668, -2194.0017863504936, 7596.5102418865035,
    ];

    private static ReadOnlySpan<double> CTable7 =>
    [
        1.5156034480216574, 4.858320951634164, 1.411291143065722, 8.721782533183026,
        5.8004160810161975, 24.828757532203195, 23.995763760665245,
    ];

    private static ReadOnlySpan<double> CTable8 =>
    [
        7.781884658131351, 25.831338372388036, 112.26898629717154, 588.8907416229549,
        3277.1937988413574, 19024.282530470795, 113553.17206745526,
    ];

    private static double R7(double x, ReadOnlySpan<double> c)
    {
        return (((x - c[0]) * (x - c[1])) * ((x - c[2]) * (x - c[3]))) * (((x - c[4]) * (x - c[5])) * ((x - c[6])));
    }
    private static double R8(double x, ReadOnlySpan<double> c)
    {
        return (((x - c[0]) * (x - c[1])) * ((x - c[2]) * (x - c[3]))) * (((x - c[4]) * (x - c[5])) * ((x - c[6]) * (x - c[7])));
    }
    private static double Sinpi(double x)
    {
        ReadOnlySpan<double> c = CTable;
        x -= 0.5;
        double x2 = x * x, x4 = x2 * x2, x8 = x4 * x4;
        return (0.25 - x2) * ((c[0] + x2 * c[1]) + x4 * (c[2] + x2 * c[3]) + x8 * ((c[4] + x2 * c[5]) + x4 * (c[6] + x2 * c[7])));
    }
    private static double Ln(double x)
    {
        Bits64 t = new() { Value = x };
        int e = (int)((t.Bits >> 52) - 0x3ff);
        ReadOnlySpan<double> c = CTable2;
        ReadOnlySpan<double> il = IlTable;
        ReadOnlySpan<double> ix = IxTable;
        int i = (int)((t.Bits >> 48) & 0xf);
        t.Bits = (t.Bits & (~(ulong)0 >> 12)) | ((long)0x3ff << 52);
        double z = ix[i] * t.Value - 1, z2 = z * z, z4 = z2 * z2;
        return e * 0.6931471805599453 + il[i] + z * ((c[0] + z * c[1]) + z2 * (c[2] + z * c[3]) + z4 * ((c[4] + z * c[5]) + z2 * (c[6] + z * c[7])));
    }
    internal static float Lgamma(float x)
    {
        float fx = (float)(Math.Floor(x)), ax = MathF.Abs(x);
        Bits32 t = new() { Value = ax };
        if (!float.IsFinite(x))
        {
            if (float.IsInfinity(x))
            {
                return x * x;
            }
            return x + x;
        }
        if (fx == x)
        {
            if (x <= 0.0f)
            {
                return float.PositiveInfinity;
            }
            if (x == 1.0f || x == 2.0f)
            {
                return 0.0f;
            }
        }
        double z = ax, f;
        if (ax < RationalNearZeroLimit)
        {
            ReadOnlySpan<double> rn = RnTable;
            ReadOnlySpan<double> rd = RdTable;
            f = (NearZeroScale * (double)x) * R8(x, rn) / R8(x, rd) - Ln(z);
        }
        else
        {
            if (ax > AsymptoticLimit)
            {
                if (x >= LinearLimit)
                {
                    return MathF.FusedMultiplyAdd(x, 83.300385f, 1.0812689e+31f);
                }
                f = Stirling(x, z, fx);
            }
            else
            {
                ReadOnlySpan<double> rn = RnTable2;
                ReadOnlySpan<double> rd = RdTable2;
                f = (z - 1) * (z - 2) * MiddleScale * R7(z, rn) / R8(z, rd);
                if (x < 0.0f)
                {
                    f = Reflect(x, t.Bits, z, fx, f);
                }
            }
        }
        Bits64 rt = new() { Value = f };
        ulong tl = (rt.Bits + RoundingTestOffset) & RoundingTestMask;
        float r = (float)(f);
        if (tl <= RoundingTestWidth)
        {
            int a = FindHardCase(x);
            if (a >= 0) return TbHigh[a] + TbLow[a];
        }
        return r;
    }

    private static double Stirling(float x, double z, float fx)
    {
        double lz = Ln(z);
        double f = (z - 0.5) * (lz - 1) + 0.4189385332046727;
        float ax = MathF.Abs(x);
        if (ax < CorrectionLimit) f += Correction(ax, z);
        if (x < 0.0f)
        {
            f = 1.1447298858494002 - f - lz;
            double lp = Ln(Sinpi(x - fx));
            f -= lp;
        }
        return f;
    }

    private static double Correction(float ax, double z)
    {
        double iz = 1.0 / z, iz2 = iz * iz;
        if (ax > OneTermLimit) return iz * (1.0 / 12.0);
        if (ax > TwoTermLimit) return iz * (CTable3[0] + iz2 * CTable3[1]);
        double iz4 = iz2 * iz2;
        if (ax > FourTermLimit) return iz * ((CTable4[0] + iz2 * CTable4[1]) + iz4 * (CTable4[2] + iz2 * CTable4[3]));
        double iz8 = iz4 * iz4;
        double p = ((CTable5[0] + iz2 * CTable5[1]) + iz4 * (CTable5[2] + iz2 * CTable5[3])) + iz8 * ((CTable5[4] + iz2 * CTable5[5]) + iz4 * (CTable5[6] + iz2 * CTable5[7]));
        return iz * p;
    }

    private static double Reflect(float x, uint magnitude, double z, float fx, double f)
    {
        if (magnitude < FirstZeroUpperBits && magnitude > FirstZeroLowerBits)
        {
            double h = ((double)x + 2.7476826467274127) - 9.055340329338315e-17, h2 = h * h, h4 = h2 * h2;
            ReadOnlySpan<double> c = CTable6;
            return h * ((c[0] + h * c[1]) + h2 * (c[2] + h * c[3]) + h4 * ((c[4] + h * c[5]) + h2 * (c[6] + h * c[7])));
        }
        else if (magnitude > SecondZeroLowerBits && magnitude < SecondZeroUpperBits)
        {
            double h = ((double)x + 2.4570247382208006) + 3.7075610815513266e-17, h2 = h * h, h4 = h2 * h2;
            ReadOnlySpan<double> c = CTable7;
            return h * ((c[0] + h * c[1]) + h2 * (c[2] + h * c[3]) + h4 * ((c[4] + h * c[5]) + h2 * (c[6])));
        }
        else if (magnitude > ThirdZeroLowerBits && magnitude < ThirdZeroUpperBits)
        {
            double h = ((double)x + 3.14358088834998) + 2.1818179852331714e-16, h2 = h * h, h4 = h2 * h2;
            ReadOnlySpan<double> c = CTable8;
            return h * ((c[0] + h * c[1]) + h2 * (c[2] + h * c[3]) + h4 * ((c[4] + h * c[5]) + h2 * (c[6])));
        }
        else
        {
            double lp = Ln(Sinpi(x - fx) * z);
            return 1.1447298858494002 - f - lp;
        }
    }

    private static int FindHardCase(float x)
    {
        uint bits = BitConverter.SingleToUInt32Bits(x);
        int a = 0, b = TbArgument.Length;
        while (a + 1 < b)
        {
            int i = (a + b) / 2;
            if (bits < TbArgument[i])
                b = i;
            else
                a = i;
        }
        return bits == TbArgument[a] ? a : -1;
    }
}
