/* Correctly-rounded cosine of binary32 value for angles in half-revolutions

Copyright (c) 2022 Alexei Sibidanov.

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
// ported to C# from src/binary32/cospi/cospif.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

internal static class CoreMathCospif
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's cospi; with other values, its result is no longer correctly rounded.
    private const uint
        SquareBits = 0x19f030u; // |x| from 2.38205e-39: the result is 1 - c x^2 with c near pi^2/2

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's cospi; with other values, its result is no longer correctly rounded.
    private const int
        FullShift = 31, // exponents above this shift every fraction bit out of the angle
        EvenShift = 63; // exponents above this: x is an even integer

    // sinpif.c has the same three tables.
    internal static ReadOnlySpan<double> SnTable =>
    [
        1.142904749427467e-11, -2.488163196168101e-34, 1.625023320396236e-57,
    ];

    internal static ReadOnlySpan<double> CnTable =>
    [
        -6.531156331319305e-23, 7.109333835435933e-46, -3.0954114513195225e-69,
    ];

    internal static ReadOnlySpan<double> STable =>
    [
        0.0, 0.049067674327418015, 0.0980171403295606, 0.14673047445536175,
        0.19509032201612828, 0.2429801799032639, 0.2902846772544624, 0.33688985339222005,
        0.3826834323650898, 0.4275550934302821, 0.47139673682599764, 0.5141027441932218,
        0.5555702330196022, 0.5956993044924334, 0.6343932841636455, 0.6715589548470184,
        0.7071067811865476, 0.7409511253549591, 0.773010453362737, 0.8032075314806449,
        0.8314696123025452, 0.8577286100002721, 0.881921264348355, 0.9039892931234433,
        0.9238795325112867, 0.9415440651830208, 0.9569403357322088, 0.970031253194544,
        0.9807852804032304, 0.989176509964781, 0.9951847266721969, 0.9987954562051724,
        1.0, 0.9987954562051724, 0.9951847266721969, 0.989176509964781,
        0.9807852804032304, 0.970031253194544, 0.9569403357322088, 0.9415440651830208,
        0.9238795325112867, 0.9039892931234433, 0.881921264348355, 0.8577286100002721,
        0.8314696123025452, 0.8032075314806449, 0.773010453362737, 0.7409511253549591,
        0.7071067811865476, 0.6715589548470184, 0.6343932841636455, 0.5956993044924334,
        0.5555702330196022, 0.5141027441932218, 0.47139673682599764, 0.4275550934302821,
        0.3826834323650898, 0.33688985339222005, 0.2902846772544624, 0.2429801799032639,
        0.19509032201612828, 0.14673047445536175, 0.0980171403295606, 0.049067674327418015,
        0.0, -0.049067674327418015, -0.0980171403295606, -0.14673047445536175,
        -0.19509032201612828, -0.2429801799032639, -0.2902846772544624, -0.33688985339222005,
        -0.3826834323650898, -0.4275550934302821, -0.47139673682599764, -0.5141027441932218,
        -0.5555702330196022, -0.5956993044924334, -0.6343932841636455, -0.6715589548470184,
        -0.7071067811865476, -0.7409511253549591, -0.773010453362737, -0.8032075314806449,
        -0.8314696123025452, -0.8577286100002721, -0.881921264348355, -0.9039892931234433,
        -0.9238795325112867, -0.9415440651830208, -0.9569403357322088, -0.970031253194544,
        -0.9807852804032304, -0.989176509964781, -0.9951847266721969, -0.9987954562051724,
        -1.0, -0.9987954562051724, -0.9951847266721969, -0.989176509964781,
        -0.9807852804032304, -0.970031253194544, -0.9569403357322088, -0.9415440651830208,
        -0.9238795325112867, -0.9039892931234433, -0.881921264348355, -0.8577286100002721,
        -0.8314696123025452, -0.8032075314806449, -0.773010453362737, -0.7409511253549591,
        -0.7071067811865476, -0.6715589548470184, -0.6343932841636455, -0.5956993044924334,
        -0.5555702330196022, -0.5141027441932218, -0.47139673682599764, -0.4275550934302821,
        -0.3826834323650898, -0.33688985339222005, -0.2902846772544624, -0.2429801799032639,
        -0.19509032201612828, -0.14673047445536175, -0.0980171403295606, -0.049067674327418015,
    ];

    internal static float CosPi(float x)
    {
        ReadOnlySpan<double> sn = SnTable;
        ReadOnlySpan<double> cn = CnTable;
        ReadOnlySpan<double> S = STable;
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
        int m = (int)((ix.Bits & ~0u >> 9) | 1 << 23), s = 143 - e, p = e - 112;
        if (p < 0)
        {
            uint ax = ix.Bits & (~0u >> 1);
            if (ax >= SquareBits)
                return MathF.FusedMultiplyAdd(-4.934802f * x, x, 1.0f);
            else
                return MathF.FusedMultiplyAdd(-x, x, 1.0f);
        }
        if (p > FullShift)
        {
            if (p > EvenShift) return 1.0f;
            int iq = (int)((uint)m << (p - 32));
            return (float)(S[(iq + 32) & 127]);
        }
        int k = (int)((uint)m << p);
        if (k == 0)
        {
            int iq = m >> (32 - p);
            return (float)(S[(iq + 32) & 127]);
        }
        double z = k, z2 = z * z;
        double fs = sn[0] + z2 * (sn[1] + z2 * sn[2]);
        double fc = cn[0] + z2 * (cn[1] + z2 * cn[2]);
        uint ij = (uint)(m >> s); ij = (ij + 1) >> 1;
        uint isn = ij & 127, ic = (ij + 32) & 127;
        double ts = S[(int)ic], tc = S[(int)isn];
        double r = ts + (ts * z2) * fc - (tc * z) * fs;
        return (float)r;
    }
}
