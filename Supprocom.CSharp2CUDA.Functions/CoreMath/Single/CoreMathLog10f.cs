/* Correctly-rounded radix-10 logarithm function for binary32 value.

Copyright (c) 2022-2026 Alexei Sibidanov <sibid@uvic.ca>.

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
// ported to C# from src/binary32/log10/log10f.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

internal static class CoreMathLog10f
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's log10; with other values, its result is no longer correctly rounded.
    private const uint
        InfinityBits = 0x7f800000u, // positive infinity
        SmallestNormalBits = 0x00800000u; // the smallest normal number

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's log10; with other values, its result is no longer correctly rounded.
    private const double
        Log10Of2 = 0.3010299956639812, // log10 2
        Log10Of2High = 0.30102999566398125, // the upper part of log10 2
        Log10Of2Low = -5.8314879359043e-17; // what Log10Of2High leaves of log10 2

    private static ReadOnlySpan<uint> StArgument =>
    [
        0x501502f9u, 0x41200000u, 0x42c80000u, 0x00000000u,
        0x447a0000u, 0x00000000u, 0x461c4000u, 0x47c35000u,
        0x00000000u, 0x49742400u, 0x00000000u, 0x4b189680u,
        0x4cbebc20u, 0x00000000u, 0x4e6e6b28u, 0x3f800000u,
    ];

    private static ReadOnlySpan<double> TlTable =>
    [
        -1.5987211554602254e-14, 0.006733382254484161, 0.01336396196243377, 0.019894828666364744,
        0.026328938823450224, 0.032669116513199134, 0.03891806625786707, 0.04507837474781176,
        0.051152522851833554, 0.05714288568152596, 0.06305174551955964, 0.06888128931931946,
        0.07463361794297847, 0.08031075159304697, 0.0859146289593699, 0.09144711736973643,
        0.09691001260357217, 0.10230504473043137, 0.10763387799534528, 0.1128981188345579,
        0.11809931248244676, 0.12323895183150664, 0.12831847779052916, 0.13333927915294033,
        0.1383026985707337, 0.14321003271156815, 0.1480625351773498, 0.15286141776840695,
        0.15760785341221065, 0.16230297497450022, 0.1669478791102102, 0.17154363071088186,
        0.17609125946013351, 0.18059176014330572, 0.1850461019361051, 0.18945522101811502,
        0.1938200256116286, 0.1981414002916851, 0.20242019787913146, 0.20665725058223308,
        0.21085336491040893, 0.215009324428774, 0.21912589150838047, 0.2232038039288199,
        0.22724378099746123, 0.2312465232741803, 0.2352127110226463, 0.23914300410757447,
        0.24303804909074672, 0.24689846968911106, 0.2507248769986597, 0.25451786583884395,
        0.2582780153946909, 0.2620058870291598, 0.2657020340047624, 0.2693669877246184,
        0.2730012721648387, 0.2766053961808713, 0.2801798562863768, 0.2837251380874764,
        0.28724171158280015, 0.29073003893567584, 0.294190571538128, 0.29762374698469335,
        0.3010299956639652,
    ];

    private static ReadOnlySpan<double> BTable =>
    [
        0.4342944825305097, -0.2171537639402152, 0.14474655973900713,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        0.4342944819032518, -0.2171472409516272, 0.14476482730105739, -0.10857362030408772,
        0.08685889777743865, -0.07238812530018697, 0.062026410488936715,
    ];

    private static float Special(float x)
    {
        Bits32 t = new() { Value = x };
        uint ux = t.Bits, ax = ux << 1;
        if (ax == 0u)
        {
            t.Bits = 0x1ffu << 23;
            return t.Value;
        }
        if (float.IsPositiveInfinity(x)) return x;
        if (float.IsNaN(x)) return x + x;
        t.Bits = 0x1ff8u << 19;
        return t.Value;
    }
    internal static float Log10(float x)
    {
        ReadOnlySpan<double> tr = CoreMathLogf.TrTable;
        ReadOnlySpan<double> tl = TlTable;

        ReadOnlySpan<double> b = BTable;
        ReadOnlySpan<double> c = CTable;

        Bits32 t = new() { Value = x };
        uint ux = t.Bits;
        if (ux >= InfinityBits) return Special(x);
        if (ux == StArgument[(int)((ux >> 24) & 0xf)])
        {
            uint je = (uint)(((int)ux >> 23) - 126);
            je = (je * 0x4d104d4) >> 28;
            return je;
        }
        if (ux < SmallestNormalBits)
        {
            if (ux == 0u) return Special(x);
            int n = BitOperations.LeadingZeroCount(ux) - 8;
            ux <<= n;
            ux -= (uint)(n << 23);
        }
        int e = ((int)ux >> 23) - 127;
        long m = ux & ((1 << 23) - 1), j = (m + (1 << (23 - 7))) >> (23 - 6);
        Bits64 tz = new() { Bits = ((ulong)m << (52 - 23)) | (0x3ffUL << 52) };
        double z = tz.Value * tr[(int)j] - 1, z2 = z * z;
        double r = ((e * Log10Of2 + tl[(int)j]) + z * b[0]) + z2 * (b[1] + z * b[2]);
        float ub = (float)r, lb = (float)(r + 9.802997302799099e-11);
        if (ub != lb)
        {
            double f = z * ((c[0] + z * c[1]) + z2 * ((c[2] + z * c[3]) + z2 * (c[4] + z * c[5] + z2 * c[6])));
            f += Log10Of2Low * e;
            f += tl[(int)j] - tl[0];
            double el = e * Log10Of2High;
            r = el + f;
            ub = (float)r;
            tz.Value = r;
            if ((tz.Bits & ((1u << 28) - 1u)) == 0)
            {
                double dr = (el - r) + f;
                r += dr * 32;
                ub = (float)r;
            }
        }
        return ub;
    }
}
