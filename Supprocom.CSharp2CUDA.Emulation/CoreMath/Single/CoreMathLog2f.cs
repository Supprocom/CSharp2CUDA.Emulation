/* Correctly-rounded binary logarithm function for binary32 value.

Copyright (c) 2022-2026 Alexei Sibidanov <sibid@uvic.ca>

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
// ported to C# from src/binary32/log2/log2f.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathLog2f
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's log2; with other values, its result is no longer correctly rounded.
    private const uint
        InfinityBits = 0x7f800000u, // positive infinity
        SmallestNormalBits = 1u << 23; // the smallest normal number

    private static ReadOnlySpan<double> IxTable =>
    [
        1.0, 0.9846153855323792, 0.969696968793869, 0.9552238807082176,
        0.9411764703691006, 0.9275362323969603, 0.9142857138067484, 0.9014084506779909,
        0.8888888880610466, 0.876712329685688, 0.8648648653179407, 0.8533333335071802,
        0.8421052638441324, 0.8311688303947449, 0.8205128200352192, 0.8101265821605921,
        0.8000000007450581, 0.7901234570890665, 0.7804878056049347, 0.7710843365639448,
        0.7619047611951828, 0.7529411762952805, 0.744186045601964, 0.7356321830302477,
        0.7272727265954018, 0.7191011235117912, 0.7111111115664244, 0.7032967042177916,
        0.6956521738320589, 0.6881720423698425, 0.6808510646224022, 0.673684211447835,
        0.666666666045785, 0.6597938146442175, 0.6530612241476774, 0.6464646458625793,
        0.6400000005960464, 0.6336633656173944, 0.627450980246067, 0.6213592234998941,
        0.615384615957737, 0.6095238104462624, 0.6037735845893621, 0.5981308408081532,
        0.5925925932824612, 0.5871559642255306, 0.5818181820213795, 0.5765765774995089,
        0.5714285708963871, 0.5663716811686754, 0.5614035092294216, 0.5565217398107052,
        0.551724137738347, 0.5470085479319096, 0.5423728805035353, 0.5378151256591082,
        0.533333333209157, 0.5289256200194359, 0.5245901644229889, 0.5203252024948597,
        0.5161290317773819, 0.5120000001043081, 0.5079365074634552, 0.5039370078593493,
        0.5,
    ];

    private static ReadOnlySpan<double> LixTable =>
    [
        0.0, -0.02236781168484005, -0.0443941207020679, -0.06608919028982063,
        -0.08746284158624303, -0.10852445598039796, -0.1292830177007496, -0.14974711954667003,
        -0.16992500278592682, -0.18982455736845097, -0.20945336487316665, -0.2288186902019652,
        -0.24792751226792284, -0.2667865420385158, -0.28540221970200735, -0.30378074838704267,
        -0.3219280935437479, -0.3398500023387814, -0.35755200327446923, -0.3750394328165031,
        -0.39231742412237475, -0.40939093647360536, -0.4262647564655919, -0.4429434975702343,
        -0.4594316199809117, -0.47573343113434957, -0.49185309540593974, -0.5077946383092384,
        -0.5235619562249647, -0.5391588124516459, -0.5545888499981193, -0.5698556063575141,
        -0.5849625020647706, -0.5999128417252602, -0.6147098448709913, -0.6293566214232241,
        -0.6438561884311103, -0.6582114843893249, -0.6724253423073993, -0.6865005267213509,
        -0.7004397167974777, -0.7142455154827492, -0.7279204553189823, -0.74146698715693,
        -0.7548875004839505, -0.7681843225095769, -0.7813597130208042, -0.7944158640407686,
        -0.8073549234012186, -0.820178963045007, -0.832890012989079, -0.8454900491808812,
        -0.8579809956314275, -0.8703647171481033, -0.8826430516291907, -0.8948177643576423,
        -0.9068905959444221, -0.9188632367707391, -0.9307373362192718, -0.9425145074386375,
        -0.9541963117304897, -0.9657842843681714, -0.9772799248435309, -0.9886846868141538,
        -1.0,
    ];

    private static ReadOnlySpan<double> BTable =>
    [
        1.4426950429725995, -0.7213691893530103, 0.4808376657770807,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        1.4426950408889683, -0.7213475204443797, 0.48089834631236367, -0.36067376567480197,
        0.2885606699465501, -0.24038686869298112,
    ];

    private static float Special(float x)
    {
        Bits32 t = new() { Value = x };
        uint ux = t.Bits, ax = ux << 1;
        if (ax == 0u)
        {
            return float.NegativeInfinity;
        }
        if (float.IsPositiveInfinity(x)) return x;
        if (float.IsNaN(x)) return x + x;
        return float.NaN;
    }
    internal static float Log2(float x)
    {
        ReadOnlySpan<double> ix = IxTable;
        ReadOnlySpan<double> lix = LixTable;
        ReadOnlySpan<double> b = BTable;
        ReadOnlySpan<double> c = CTable;
        Bits32 t = new() { Value = x };
        uint ux = t.Bits;
        if (ux >= InfinityBits) return Special(x);
        if (ux < (SmallestNormalBits))
        {
            if (ux == 0u) return Special(x);
            int n = BitOperations.LeadingZeroCount(ux) - 8;
            ux <<= n;
            ux -= (uint)(n << 23);
        }
        int e = ((int)ux >> 23) - 0x7f;
        uint m = ux & (~0u >> 9);
        if (m == 0) return e;
        int j = (int)((m + (1 << (23 - 7))) >> (23 - 6));
        Bits64 xd = new() { Bits = (ulong)m << (52 - 23) | 0x3ffUL << 52 };
        double z = xd.Value * ix[j] - 1.0, z2 = z * z, el = e - lix[j];
        double f = (el + z * b[0]) + z2 * (b[1] + z * b[2]);
        float lb = (float)(f), ub = (float)(f + 3.256559466535691e-10);
        if (lb == ub) return lb;
        double c0 = c[0] + z * c[1];
        double c2 = c[2] + z * c[3];
        double c4 = c[4] + z * c[5];
        c0 += z2 * (c2 + z2 * c4);
        return (float)(el + z * c0);
    }
}
