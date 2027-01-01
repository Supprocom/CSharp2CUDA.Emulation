/* Correctly-rounded logarithm function for binary32 value.

Copyright (c) 2023-2026 Alexei Sibidanov and Paul Zimmermann.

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
// ported to C# from src/binary32/log/logf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

internal static class CoreMathLogf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's log; with other values, its result is no longer correctly rounded.
    private const uint
        InfinityBits = 0x7f800000u, // positive infinity
        SmallestNormalBits = 1u << 23; // the smallest normal number

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's log; with other values, its result is no longer correctly rounded.
    private const float
        NearOneWidth = 0.0009765625f; // |x - 1| below 2^-10 returns the series without the table terms

    // log10f.c and log2f.c have the same table.
    internal static ReadOnlySpan<double> TrTable =>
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

    private static ReadOnlySpan<double> TlTable =>
    [
        -3.5e-14, 0.01550418560460768, 0.030771659598041262, 0.04580953591484388,
        0.060624622049230484, 0.07522342068457975, 0.08961215921352109, 0.10379679371071239,
        0.11778303658767103, 0.13157635674094637, 0.14518200932059394, 0.15860502997287676,
        0.17185025611171698, 0.18492233942529956, 0.19782574391196148, 0.2105647692528338,
        0.2231435503828522, 0.23556607093438212, 0.2478361629732237, 0.25995752545552514,
        0.27193371641492936, 0.28376817336344023, 0.29546421411616175, 0.3070250364881339,
        0.3184537320498222, 0.32975328648884833, 0.34092658633027395, 0.3519764218474708,
        0.36290549380574877, 0.37371641072487166, 0.3844116977461438, 0.39499380687295393,
        0.40546510903945193, 0.41582789482353383, 0.426084395834734, 0.4362367677062056,
        0.4462871016970619, 0.456237434616602, 0.46608973015739485, 0.47584590454978676,
        0.4855078148503432, 0.4950772652844173, 0.5045560112762293, 0.5139457516260683,
        0.5232481426003596, 0.53246479729783, 0.5415972820834634, 0.5506471163519167,
        0.5596157888667103, 0.5685047357891911, 0.5773153642198814, 0.5860490437811823,
        0.5947071080959038, 0.6032908497500271, 0.6118015426775647, 0.6202404104794182,
        0.6286086596551698, 0.6369074618877882, 0.6451379604422272, 0.6533012734679021,
        0.6613984831766526, 0.6694306537388675, 0.6773988245230937, 0.6853040031279882,
        0.6931471805599103,
    ];

    private static ReadOnlySpan<double> BTable =>
    [
        1.0000000014444432, -0.5000150201101822, 0.3332912677830366,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        -0.5, 0.3333333333337377, -0.25000000000064687, 0.1999999917184808,
        -0.16666665689564816, 0.14291141156288886, -0.12505426680916787,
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
    internal static float Log(float x)
    {
        ReadOnlySpan<double> tr = TrTable;
        ReadOnlySpan<double> tl = TlTable;
        ReadOnlySpan<double> b = BTable;
        ReadOnlySpan<double> c = CTable;
        Bits32 t = new() { Value = x };
        uint ux = t.Bits;
        if (ux < SmallestNormalBits || ux >= InfinityBits)
        {
            if (ux == 0 || ux >= InfinityBits) return Special(x);
            int n = BitOperations.LeadingZeroCount(ux) - 8;
            ux <<= n;
            ux -= (uint)(n << 23);
        }
        if (ux == 127u << 23) return 0.0f;
        uint m = ux & ((1 << 23) - 1), j = (m + (1 << (23 - 7))) >> (23 - 6);
        int e = ((int)ux >> 23) - 127;
        Bits64 tz = new() { Bits = ((ulong)m | ((long)1023 << 23)) << (52 - 23) };
        double z = tz.Value * tr[(int)j] - 1, z2 = z * z;
        double r = ((e * 0.6931471805599453 + tl[(int)j]) + z * b[0]) + z2 * (b[1] + z * b[2]);
        float ub = (float)r, lb = (float)(r + 2.2572521629626863e-10);
        if (ub != lb)
        {
            double f = z2 * ((c[0] + z * c[1]) + z2 * ((c[2] + z * c[3]) + z2 * (c[4] + z * c[5] + z2 * c[6])));
            if (MathF.Abs(x - 1.0f) < NearOneWidth)
            {
                return (float)(z + f);
            }
            f -= 1.8641886737243033e-15 * e;
            f += z;
            f += tl[(int)j] - tl[0];
            double el = e * 0.6931471805599472;
            r = el + f;
            ub = (float)r;
            tz.Value = r;
            if ((tz.Bits & ((1u << 28) - 1u)) == 0)
            {
                double dr = (el - r) + f;
                r += dr * 64.0;
                ub = (float)r;
            }
        }
        return ub;
    }
}
