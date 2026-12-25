/* Correctly-rounded arc-tangent of binary32 value.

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
// ported to C# from src/binary32/atan/atanf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathAtanf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's atan; with other values, its result is no longer correctly rounded.
    private const int
        OneExponent = 127, // the exponent field of 1
        SmallExponent = 127 - 13, // |x| below 2^-13
        TinyExponent = 127 - 25; // |x| below 2^-25

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's atan; with other values, its result is no longer correctly rounded.
    private const uint
        MagnitudeMask = 0x7fffffff, // all bits but the sign
        SaturatedBits = 0x4c700518u; // |x| from 6.29198e+07: the result is pi/2 rounded

    private const double PiOver2High = 1.5625, PiOver2Low = 0.008296326794896619;
    private static ReadOnlySpan<double> CnTable =>
    [
        0.33000489885804146, 0.8269936260181494, 0.7536692267812706, 0.3041250206581639,
        0.052585465033265374, 0.0030928116297212196, 2.6680447001914062e-05,
    ];

    private static ReadOnlySpan<double> CdTable =>
    [
        0.3300048988580414, 0.9369952589708292, 1.0, 0.4972028591750377,
        0.1155090060414157, 0.0109022453539874, 0.00027322693677761577,
    ];

    internal static float Atan(float x)
    {
        const double pi2 = 1.5707963267948966;
        Bits32 t = new() { Value = x };
        int e = (int)((t.Bits >> 23) & 0xff);
        bool gt = e >= OneExponent;
        uint ta = t.Bits & MagnitudeMask;
        if (ta >= SaturatedBits)
        {
            if (float.IsNaN(x)) return x + x;
            return (float)(Math.CopySign(pi2, (double)x));
        }
        if (e < SmallExponent)
        {
            if (e < TinyExponent)
            {
                if ((t.Bits << 1) == 0) return x;
                float res = MathF.FusedMultiplyAdd(-x, MathF.Abs(x), x);
                return res;
            }
            return MathF.FusedMultiplyAdd(-0.33333334f * x, x * x, x);
        }
        double z = x;
        if (gt) z = 1 / z;
        double z2 = z * z, z4 = z2 * z2, z8 = z4 * z4;
        double r = Quotient(z, z2, z4, z8);
        if (!gt) return (float)(r);
        r = (Math.CopySign(PiOver2Low, z) - r) + Math.CopySign(PiOver2High, z);
        return (float)(r);
    }

    private static double Quotient(double z, double z2, double z4, double z8)
    {
        ReadOnlySpan<double> cn = CnTable;
        ReadOnlySpan<double> cd = CdTable;
        double cn0 = cn[0] + z2 * cn[1];
        double cn2 = cn[2] + z2 * cn[3];
        double cn4 = cn[4] + z2 * cn[5];
        double cn6 = cn[6];
        cn0 += z4 * cn2;
        cn4 += z4 * cn6;
        cn0 += z8 * cn4;
        cn0 *= z;
        double cd0 = cd[0] + z2 * cd[1];
        double cd2 = cd[2] + z2 * cd[3];
        double cd4 = cd[4] + z2 * cd[5];
        double cd6 = cd[6];
        cd0 += z4 * cd2;
        cd4 += z4 * cd6;
        cd0 += z8 * cd4;
        return cn0 / cd0;
    }
}
