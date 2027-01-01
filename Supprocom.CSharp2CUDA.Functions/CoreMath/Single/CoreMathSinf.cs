/* Correctly-rounded sine of binary32 value.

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
// ported to C# from src/binary32/sin/sinf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

internal static class CoreMathSinf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's sin; with other values, its result is no longer correctly rounded.
    private const int
        WordBits = 64; // the bits of one word of 2/pi

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's sin; with other values, its result is no longer correctly rounded.
    private const uint
        LargeShiftedBits = 0x99000000u, // |x| above 6.71089e+07 needs the long reduction (bits shifted left by one)
        SmallShiftedBits = 0x73000000u, // |x| below 0.000244141: a short polynomial
        TinyShiftedBits = 0x66000000u, // |x| below 2.98023e-08: the result is x rounded toward zero
        ShortReductionShiftedBits = 0x822d97c8u, // |x| below 9.42478 takes the short reduction
        FirstHardCaseShiftedBits = 0x7e75b8a2u, // |x| = 0.729924, an input the polynomial misrounds
        SecondHardCaseShiftedBits = 0x7f4f0654u, // |x| = 1.30869, an input the polynomial misrounds
        ThirdHardCaseShiftedBits = 0x8c333330u; // |x| = 9830.4, an input the polynomial misrounds

    private static ReadOnlySpan<uint> StArgument =>
    [
        0x46199998u, 0x3f3adc51u, 0x3fa7832au, 0x4116cbe4u,
    ];

    private static ReadOnlySpan<float> StHigh =>
    [
        -0.34761325f, 0.6668132f, 0.9658464f, -2.384976e-08f,
    ];

    private static ReadOnlySpan<float> StLow =>
    [
        -7.450581e-09f, -1.4901161e-08f, -1.4901161e-08f, -4.440892e-16f,
    ];

    private static ReadOnlySpan<ulong> IpiTable =>
    [
        0xfe5163abdebbc562, 0xdb6295993c439041, 0xfc2757d1f534ddc0, 0xa2f9836e4e441529,
    ];

    // cosf.c and sincosf.c have the same tables and reductions; tanf.c has Rbig for quarter turns.
    internal static ReadOnlySpan<double> BTable =>
    [
        0.019276571095877645, -6.193103220211784e-05, 7.958785981094399e-08, -5.4777514393633976e-11,
    ];

    internal static ReadOnlySpan<double> ATable =>
    [
        0.19634954084936204, -0.0012616486279372187, 2.432025854080733e-06, -2.2318367225754577e-09,
    ];

    internal static ReadOnlySpan<double> TbTable =>
    [
        0.0, 0.19509032201612828, 0.3826834323650898, 0.5555702330196022,
        0.7071067811865476, 0.8314696123025452, 0.9238795325112867, 0.9807852804032304,
        1.0, 0.9807852804032304, 0.9238795325112867, 0.8314696123025452,
        0.7071067811865476, 0.5555702330196022, 0.3826834323650898, 0.19509032201612828,
        0.0, -0.19509032201612828, -0.3826834323650898, -0.5555702330196022,
        -0.7071067811865476, -0.8314696123025452, -0.9238795325112867, -0.9807852804032304,
        -1.0, -0.9807852804032304, -0.9238795325112867, -0.8314696123025452,
        -0.7071067811865476, -0.5555702330196022, -0.3826834323650898, -0.19509032201612828,
    ];

    // u times 2^unitBits * 2/pi, as the nearest whole number q and the rest.
    internal static double Rbig(uint u, int unitBits, out int q)
    {
        ReadOnlySpan<ulong> ipi = IpiTable;
        int e = (int)((u >> 23) & 0xff), i;
        ulong m = (u & (~0u >> 9)) | 1 << 23;
        UInt128 p0 = (UInt128)m * ipi[0];
        UInt128 p1 = (UInt128)m * ipi[1]; p1 += p0 >> 64;
        UInt128 p2 = (UInt128)m * ipi[2]; p2 += p1 >> 64;
        UInt128 p3 = (UInt128)m * ipi[3]; p3 += p2 >> 64;
        ulong p3h = (ulong)(p3 >> 64), p3l = (ulong)(p3), p2l = (ulong)(p2), p1l = (ulong)(p1);
        long a;
        int k = e - 127 + unitBits, s = k - 23;
        if (s < WordBits)
        {
            i = (int)(p3h << s | p3l >> (64 - s));
            a = (long)(p3l << s | p2l >> (64 - s));
        }
        else if (s == WordBits)
        {
            i = (int)p3l;
            a = (long)(p2l);
        }
        else
        {
            i = (int)(p3l << (s - 64) | p2l >> (128 - s));
            a = (long)(p2l << (s - 64) | p1l >> (128 - s));
        }
        int sgn = (int)u; sgn >>= 31;
        long sm = a >> 63;
        i -= (int)sm;
        double z = (a ^ sgn) * 5.421010862427522e-20;
        i = (i ^ sgn) - sgn;
        q = i;
        return z;
    }
    internal static double Rltl(float z, out int q)
    {
        double x = z;
        double idl = -3.1558305786379073e-09 * x, idh = 5.092958182096481 * x, id = Math.Round(idh);
        Bits64 Q = new() { Value = 6755399441055744.0 + id }; q = (int)(Q.Bits);
        return (idh - id) + idl;
    }
    internal static double Rltl0(double x, out int q)
    {
        double idh = 5.092958178940651 * x, id = Math.Round(idh);
        Bits64 Q = new() { Value = 6755399441055744.0 + id }; q = (int)(Q.Bits);
        return idh - id;
    }
    internal static float AddSign(float x, float rh, float rl)
    {
        float sgn = MathF.CopySign(1.0f, x);
        return sgn * rh + sgn * rl;
    }
    private static float SinfDatabase(float x, double r)
    {
        Bits32 t = new() { Value = x };
        uint ax = t.Bits & (~0u >> 1);
        for (int i = 0; i < StArgument.Length; i++)
            if (StArgument[i] == ax) return AddSign(x, StHigh[i], StLow[i]);
        return (float)r;
    }

    private static float SinfBig(float x)
    {
        Bits32 t = new() { Value = x };
        uint ax = t.Bits << 1;
        if (!float.IsFinite(x))
        {
            if (float.IsNaN(x)) return x + x;
            return float.NaN;
        }
        int ia;
        double z = Rbig(t.Bits, 3, out ia);
        double z2 = z * z, z4 = z2 * z2;
        double aa = (ATable[0] + z2 * ATable[1]) + z4 * (ATable[2] + z2 * ATable[3]);
        double bb = (BTable[0] + z2 * BTable[1]) + z4 * (BTable[2] + z2 * BTable[3]);
        double s0 = TbTable[ia & 31], c0 = TbTable[(int)((ia + 8u) & 31)];
        double r = s0 + z * (aa * c0 - bb * (z * s0));
        return (float)r;
    }
    internal static float Sin(float x)
    {
        Bits32 t = new() { Value = x };
        uint ax = t.Bits << 1;
        int ia;
        double z0 = x, z;
        if (ax > LargeShiftedBits || ax < SmallShiftedBits)
        {
            if (ax < SmallShiftedBits)
            {
                if (ax < TinyShiftedBits)
                {
                    if (ax == 0u)
                        return x;
                    float res = MathF.FusedMultiplyAdd(-x, MathF.Abs(x), x);
                    return res;
                }
                return (-0.16666667f * x) * (x * x) + x;
            }
            return SinfBig(x);
        }
        if (ax < ShortReductionShiftedBits)
        {
            if (ax == FirstHardCaseShiftedBits || ax == SecondHardCaseShiftedBits) return SinfDatabase(x, 0.0);
            z = Rltl0(z0, out ia);
        }
        else
        {
            if (ax == ThirdHardCaseShiftedBits) return SinfDatabase(x, 0.0);
            z = Rltl(x, out ia);
        }
        double z2 = z * z, z4 = z2 * z2;
        double aa = (ATable[0] + z2 * ATable[1]) + z4 * (ATable[2] + z2 * ATable[3]);
        double bb = (BTable[0] + z2 * BTable[1]) + z4 * (BTable[2] + z2 * BTable[3]);
        double s0 = TbTable[ia & 31], c0 = TbTable[(ia + 8) & 31];
        double r = s0 + aa * (z * c0) - bb * (z2 * s0);
        return (float)r;
    }
}
