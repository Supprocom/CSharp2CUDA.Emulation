/* Correctly-rounded cubic root of binary32 value.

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
// ported to C# from src/binary32/cbrt/cbrtf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathCbrtf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's cbrt; with other values, its result is no longer correctly rounded.
    private const uint
        NormalShiftedBits = 1u << 24, // the smallest normal number (bits shifted left by one)
        FractionMask = 0xffffff; // the fraction bits of the shifted value

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's cbrt; with other values, its result is no longer correctly rounded.
    private const long
        MidpointWindow = (long)1 << 31; // double results this close to a float midpoint are rounded to it

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's cbrt; with other values, its result is no longer correctly rounded.
    private const double
        NewtonStep = -13.34654827009379; // the constant of the correction step

    private static ReadOnlySpan<double> EscaleTable =>
    [
        1.0, 1.2599210498948732, 1.5874010519681996,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        0.5685564078059381, 0.7024960185339382, -0.39381000363475277, 0.21397507019181075,
        -0.08593966563932363, 0.023134567971640832, -0.003702862366439682, 0.00026571366637555694,
    ];

    internal static float Cbrt(float x)
    {
        ReadOnlySpan<double> escale = EscaleTable;
        Bits32 t = new() { Value = x };
        uint u = t.Bits, au = u << 1, sgn = u >> 31, e = au >> 24;
        if (au < NormalShiftedBits || !float.IsFinite(x))
        {
            if (!float.IsFinite(x)) return x + x;
            if (au == 0) return x;
            int nz = BitOperations.LeadingZeroCount(au) - 7;
            au <<= nz;
            e -= (uint)(nz - 1);
        }
        uint mant = au & FractionMask;
        Bits64 cvt1 = new() { Bits = (ulong)mant << 28 | ((ulong)0x3ff << 52) };
        e += 899;
        uint et = e / 3, it = e % 3;
        ulong isc = BitConverter.DoubleToUInt64Bits(escale[(int)it]);
        isc += (ulong)(et - 342) << 52;
        isc |= (ulong)sgn << 63;
        Bits64 cvt2 = new() { Bits = isc };
        ReadOnlySpan<double> c = CTable;
        double z = cvt1.Value, r0 = -0.024975246527242426 / z, z2 = z * z, z4 = z2 * z2;
        double f = ((c[0] + z * c[1]) + z2 * (c[2] + z * c[3])) + z4 * ((c[4] + z * c[5]) + z2 * (c[6] + z * c[7])) + r0;
        double r = f * cvt2.Value;
        float ub = (float)(r), lb = (float)(r - cvt2.Value * 1.4182e-9);
        if (ub == lb)
        {
            cvt2.Value = r;
            return ub;
        }

        double h = f * f * f - z;
        f -= (f * r0 * NewtonStep) * h;
        r = f * cvt2.Value;
        cvt1.Value = r;
        ub = (float)(r);
        long m0 = (long)(cvt1.Bits << 19), m1 = m0 >> 63;
        if ((m0 ^ m1) < (MidpointWindow))
        {
            cvt1.Bits = (cvt1.Bits + ((ulong)1 << 31)) & (ulong)0xffffffff00000000UL;
            ub = (float)(cvt1.Value);
        }
        return ub;
    }
}
