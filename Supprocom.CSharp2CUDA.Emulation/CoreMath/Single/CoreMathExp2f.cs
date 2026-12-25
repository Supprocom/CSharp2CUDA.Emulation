/* Correctly-rounded 2^x function for binary32 value.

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
// ported to C# from src/binary32/exp2/exp2f.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathExp2f
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's exp2; with other values, its result is no longer correctly rounded.
    private const int
        ExponentLimit = 9, // integers of magnitude below 2^9 have exact results
        SignAndExponentBits = 9, // the bits above the fraction
        ExponentFieldLimit = 255, // the exponent field of infinity
        FractionBits = 23; // the bits of the fraction

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's exp2; with other values, its result is no longer correctly rounded.
    private const uint
        FractionMask = 0x7fffff, // the fraction bits
        UnderflowBits = 0xc3150000u, // x from -149 down: 2^x is below the smallest float
        HugeShiftedBits = 0x86000000u, // |x| from 128 (bits shifted left by one)
        TinyShiftedBits = 0x65000000u, // |x| below 1.49012e-08: the result is 1 + x
        SubnormalResultBits = 0xc3000000u, // x from -128 down: the result is subnormal
        SmallShiftedBits = 0x79e7526eu, // |x| up to 0.0297438 has three inputs the polynomial misrounds
        FirstHardCaseBits = 0x3b429d37u, // x = 0.00296958
        SecondHardCaseBits = 0xbcf3a937u, // x = -0.0297438
        ThirdHardCaseBits = 0xb8d3d026u; // x = -0.000101

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's exp2; with other values, its result is no longer correctly rounded.
    private const double
        UnderflowFloor = 3.503246160812043e-46; // 2^-151, a quarter of the smallest float

    private static ReadOnlySpan<double> TbTable =>
    [
        1.0, 1.0108892860517005, 1.0218971486541166, 1.0330248790212284,
        1.0442737824274138, 1.0556451783605572, 1.0671404006768237, 1.0787607977571199,
        1.0905077326652577, 1.102382583307841, 1.1143867425958924, 1.1265216186082418,
        1.1387886347566916, 1.1511892299529827, 1.1637248587775775, 1.1763969916502812,
        1.189207115002721, 1.202156731452703, 1.215247359980469, 1.22848053610687,
        1.241857812073484, 1.255380757024691, 1.2690509571917332, 1.2828700160787783,
        1.2968395546510096, 1.3109612115247644, 1.3252366431597413, 1.339667524053303,
        1.3542555469368927, 1.3690024229745905, 1.383909881963832, 1.3989796725383112,
        1.4142135623730951, 1.42961333839197, 1.4451808069770467, 1.460917794180647,
        1.4768261459394993, 1.4929077282912648, 1.5091644275934228, 1.5255981507445384,
        1.5422108254079407, 1.559004400237837, 1.5759808451078865, 1.593142151342267,
        1.6104903319492543, 1.6280274218573478, 1.645755478153965, 1.6636765803267364,
        1.681792830507429, 1.7001063537185235, 1.718619298122478, 1.7373338352737062,
        1.7562521603732995, 1.7753764925265212, 1.7947090750031072, 1.8142521755003989,
        1.8340080864093424, 1.8539791250833855, 1.8741676341103, 1.8945759815869656,
        1.9152065613971474, 1.9360617934922943, 1.9571441241754002, 1.978456026387951,
    ];

    private static ReadOnlySpan<float> IrTable =>
    [
        float.PositiveInfinity, 0.0f,
    ];

    private static ReadOnlySpan<double> BTable =>
    [
        1, 0.6931471805202393, 0.2402288551437867, 0.05550459682799693,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        0.6931471805599453, 0.24022650695910072, 0.05550410866402609, 0.009618129107500536,
        0.001333362331326638, 0.00015403602972146417,
    ];

    private static float Special(float x)
    {
        Bits32 t = new() { Value = x };
        uint ux = t.Bits << 1;
        if (!float.IsFinite(x))
        {
            if (float.IsNaN(x)) return x + x;
            ReadOnlySpan<float> ir = IrTable;
            return ir[(int)(t.Bits >> 31)];
        }
        if (t.Bits >= UnderflowBits)
        {
            double z = x, y = 1.401298464324817e-45 + (z + 149) * 7.006492321624085e-46;
            y = Math.Max(y, UnderflowFloor);
            return (float)y;
        }
        float r = 1.7014118e+38f * 1.7014118e+38f;
        return r;
    }
    internal static float Exp2(float x)
    {
        Bits32 t = new() { Value = x };
        if ((t.Bits & 0xffff) == 0)
        {
            int k = (int)(((t.Bits >> 23) & 0xff) - 127);
            if (k >= 0 && k < ExponentLimit && (t.Bits << (SignAndExponentBits + k)) == 0)
            {
                int msk = (int)t.Bits >> 31;
                int m = (int)(((t.Bits & FractionMask) | (1 << 23)) >> (23 - k));
                m = (m ^ msk) - msk + 127;
                if (m > 0 && m < ExponentFieldLimit)
                {
                    t.Bits = (uint)(m << 23);
                    return t.Value;
                }
                else if (m <= 0 && m > -FractionBits)
                {
                    t.Bits = (uint)(1 << (22 + m));
                    return t.Value;
                }
            }
        }
        uint ux = t.Bits << 1;
        if (ux >= HugeShiftedBits || ux < TinyShiftedBits)
        {
            if (ux < TinyShiftedBits) return 1.0f + x;
            if (!(t.Bits >= SubnormalResultBits && t.Bits < UnderflowBits)) return Special(x);
        }
        double offd = 105553116266496.0, xd = x, h = xd - ((xd + offd) - offd), h2 = h * h;
        Bits32 u = new() { Value = x + 196608.0f };
        Bits64 sv = new() { Value = TbTable[(int)(u.Bits & 0x3f)] };
        sv.Bits += (ulong)(u.Bits >> 6) << 52;
        ReadOnlySpan<double> b = BTable;
        double r = sv.Value * ((b[0] + h * b[1]) + h2 * (b[2] + h * b[3])), eps = 1.4438228390645236e-10;
        float ub = (float)(r), lb = (float)(r - r * eps);
        if (ub != lb)
        {
            if (ux <= SmallShiftedBits)
            {
                if (t.Bits == FirstHardCaseBits) return 1.0020605f - 2.9802322e-08f;
                if (t.Bits == SecondHardCaseBits) return 0.9795943f - 1.4901161e-08f;
                if (t.Bits == ThirdHardCaseBits) return 0.99992996f + 1.4901161e-08f;
            }
            ReadOnlySpan<double> c = CTable;
            r = sv.Value + (sv.Value * h) * ((c[0] + h * c[1]) + h2 * ((c[2] + h * c[3]) + h2 * (c[4] + h * c[5])));
            ub = (float)(r);
        }
        return ub;
    }
}
