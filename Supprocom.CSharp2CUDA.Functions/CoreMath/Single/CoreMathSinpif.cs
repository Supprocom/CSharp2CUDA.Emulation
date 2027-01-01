/* Correctly-rounded sine of binary32 value for angles in half-revolutions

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
// ported to C# from src/binary32/sinpi/sinpif.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

internal static class CoreMathSinpif
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's sinpi; with other values, its result is no longer correctly rounded.
    private const int
        EvenShift = -6, // shifts below this: x is an even integer
        HalfTurnIndex = 64, // the table index of an angle of pi
        SmallShift = 30; // shifts above this: |x| is below 2^-17 and a cubic is enough

    internal static float SinPi(float x)
    {
        ReadOnlySpan<double> sn = CoreMathCospif.SnTable;
        ReadOnlySpan<double> cn = CoreMathCospif.CnTable;
        ReadOnlySpan<double> S = CoreMathCospif.STable;
        Bits32 ix = new() { Value = x };
        int e = (int)((ix.Bits >> 23) & 0xff);
        if (!float.IsFinite(x))
        {
            if (float.IsInfinity(x))
            {
                return float.NaN;
            }
            return x + x;
        }
        int m = (int)((ix.Bits & ~0u >> 9) | 1 << 23), sgn = (int)(ix.Bits); sgn >>= 31;
        m = (m ^ sgn) - sgn;
        int s = 143 - e;
        if (s < 0)
        {
            if (s < EvenShift)
                return MathF.CopySign(0.0f, x);
            int iq = (int)((uint)m << (-s - 1));
            iq &= 127;
            if (iq == 0 || iq == HalfTurnIndex) return MathF.CopySign(0.0f, x);
            return (float)(S[iq]);
        }
        else if (s > SmallShift)
        {
            double w = x, w2 = w * w;
            return (float)(w * (3.141592653589793 + w2 * (-5.16771278004997)));
        }
        int si = 25 - s;
        if (si >= 0 && ((uint)m << si) == 0) return MathF.CopySign(0.0f, x);
        int k = (int)((uint)m << (31 - s));
        double z = k, z2 = z * z;
        double fs = sn[0] + z2 * (sn[1] + z2 * sn[2]);
        double fc = cn[0] + z2 * (cn[1] + z2 * cn[2]);
        uint ij = (uint)(m >> s); ij = (ij + 1) >> 1;
        uint isn = ij & 127, ic = (ij + 32) & 127;
        double ts = S[(int)isn], tc = S[(int)ic];
        double r = ts + (ts * z2) * fc + (tc * z) * fs;
        return (float)r;
    }
}
