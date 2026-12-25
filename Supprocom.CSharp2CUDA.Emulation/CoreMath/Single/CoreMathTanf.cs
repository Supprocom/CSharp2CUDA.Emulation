/* Correctly-rounded tangent of binary32 value.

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
// ported to C# from src/binary32/tan/tanf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathTanf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's tan; with other values, its result is no longer correctly rounded.
    private const int
        WordBits = 64, // the bits of one word of 2/pi
        LongReductionExponent = 127 + 28, // |x| from 2^28 needs the long reduction
        SmallExponent = 115, // |x| below 2^-12: a short polynomial
        TinyExponent = 102; // |x| below 2^-25: the result is x rounded away from zero

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's tan; with other values, its result is no longer correctly rounded.
    private const ulong
        HardCaseWindow = 14; // double results this close to a float midpoint are looked up

    private static ReadOnlySpan<uint> StArgument =>
    [
        0x3f8a1f62u, 0x4d56d355u, 0x57d7b0edu, 0x5980445eu,
        0x63fc86feu, 0x6a662711u, 0x6ad36709u, 0x72b505bbu,
    ];

    private static ReadOnlySpan<float> StHigh =>
    [
        1.8670954f, 0.238287f, 0.34455025f, 1.7895327f,
        0.6748017f, -3.9000707f, -0.88550705f, -1.8912677f,
    ];

    private static ReadOnlySpan<float> StLow =>
    [
        -3.409719e-16f, 4.358793e-18f, -3.268032e-17f, 2.1771658e-16f,
        1.7449128e-16f, 8.1730744e-16f, -1.2783293e-16f, -2.478792e-16f,
    ];

    private static ReadOnlySpan<ulong> IpiTable =>
    [
        0xfe5163abdebbc562, 0xdb6295993c439041, 0xfc2757d1f534ddc0, 0xa2f9836e4e441529,
    ];

    private static ReadOnlySpan<double> CnTable =>
    [
        1.5707963267948966, -0.49720165641032027, 0.02683402276915988, -0.00017660096093977045,
    ];

    private static ReadOnlySpan<double> CdTable =>
    [
        1.0, -1.1389954387488281, 0.1421268437745497, -0.0031314039049681057,
    ];

    private static ReadOnlySpan<double> STable =>
    [
        0, 1,
    ];

    private static double Rltl(float z, out int q)
    {
        double x = z;
        double idl = -3.944788223297384e-10 * x, idh = 0.6366197727620602 * x, id = Math.Round(idh);
        q = (int)((long)id);
        return (idh - id) + idl;
    }
    private static double Rbig(uint u, out int q)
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
        int k = e - 127, s = k - 23;
        if (s < WordBits)
        {
            i = (int)(p3h << s | p3l >> (64 - s));
            a = (long)(p3l << s | p2l >> (64 - s));
        }
        else if (s == WordBits)
        {
            i = (int)(p3l);
            a = (long)(p2l);
        }
        else
        {
            i = (int)(p3l << (s - 64) | p2l >> (128 - s));
            a = (long)(p2l << (s - 64) | p1l >> (128 - s));
        }
        int sgn = (int)(u); sgn >>= 31;
        long sm = a >> 63;
        i -= (int)sm;
        double z = (a ^ sgn) * 5.421010862427522e-20;
        i = (i ^ sgn) - sgn;
        q = i;
        return z;
    }
    internal static float Tan(float x)
    {
        Bits32 t = new() { Value = x };
        int e = (int)((t.Bits >> 23) & 0xff), i;
        double z;
        if (e < LongReductionExponent)
        {
            if (e < SmallExponent)
            {
                if (e < TinyExponent)
                {
                    return MathF.FusedMultiplyAdd(x, MathF.Abs(x), x);
                }
                float x2 = x * x;
                return MathF.FusedMultiplyAdd(x, 0.33333334f * x2, x);
            }
            z = Rltl(x, out i);
        }
        else if (float.IsFinite(x))
        {
            z = Rbig(t.Bits, out i);
        }
        else
        {
            if ((t.Bits << 9) != 0) return x + x;
            return float.NaN;
        }
        double z2 = z * z, z4 = z2 * z2;
        ReadOnlySpan<double> cn = CnTable;
        ReadOnlySpan<double> cd = CdTable;
        ReadOnlySpan<double> s = STable;
        double n = cn[0] + z2 * cn[1], n2 = cn[2] + z2 * cn[3]; n += z4 * n2;
        double d = cd[0] + z2 * cd[1], d2 = cd[2] + z2 * cd[3]; d += z4 * d2;
        n *= z;
        double s0 = s[i & 1], s1 = s[1 - (i & 1)];
        double r1 = (n * s1 - d * s0) / (n * s0 + d * s1);
        Bits64 tr = new() { Value = r1 };
        ulong tail = (tr.Bits + 7) & (~(ulong)0 >> 35);
        if (tail <= HardCaseWindow)
        {
            uint ax = t.Bits & (~0u >> 1), sgn = t.Bits >> 31;
            for (int j = 0; j < StArgument.Length; j++)
            {
                if (StArgument[j] == ax)
                {
                    if ((sgn) != 0)
                        return -StHigh[j] - StLow[j];
                    else
                        return StHigh[j] + StLow[j];
                }
            }
        }
        return (float)(r1);
    }
}
