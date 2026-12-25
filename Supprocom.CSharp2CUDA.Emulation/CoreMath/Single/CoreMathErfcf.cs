/* Correctly-rounded complementary error function for the binary32 format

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
// ported to C# from src/binary32/erfc/erfcf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathErfcf
{
    // UGG override: UGG7001
    // Why: these are the two parts of ln 2 / 128 in CORE-MATH's erfc; with other values, its result is no longer correctly rounded.
    private const double
        Ln2StepHigh = 0.005415212348111709, // the leading bits of ln 2 / 128
        Ln2StepLow = 1.2864023133262396e-14; // the rest of ln 2 / 128

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's erfc; with other values, its result is no longer correctly rounded.
    private const int
        RowLength = 16, // the entries of one row of the rational table
        TailLength = 13; // the polynomial coefficients at the end of a row

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's erfc; with other values, its result is no longer correctly rounded.
    private const uint
        NegativeInfinityBits = 0xff800000, // negative infinity
        InfinityBits = 0x7f800000u, // positive infinity
        SecondRangeBits = 0x40051000, // |x| above 2.0791 takes the second rational function
        NegativeSaturationBits = 0xc07547ca, // x below -3.83251: the result is 2 rounded
        UnderflowBits = 0x4120ddfcu, // |x| from 10.0542: a positive x underflows
        CentralPathBits = 0x3db80000u, // |x| up to 0.0898438 takes the odd polynomial
        HardCaseBits = 0xb76c9f62u, // x = -1.41038e-05, an input the polynomial misrounds
        TinyBits = 0x32e2dfc4; // |x| up to 2.64116e-08: the result is 1 rounded toward x

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's erfc; with other values, its result is no longer correctly rounded.
    private const double
        Log2Inverse = 1.4426950408889634; // 1 / ln 2

    private static ReadOnlySpan<double> ETable =>
    [
        1.0, 1.0054299011128027, 1.0108892860517005, 1.016378314910953,
        1.0218971486541166, 1.0274459491187637, 1.0330248790212284, 1.0386341019613787,
        1.0442737824274138, 1.0499440858006872, 1.0556451783605572, 1.061377227289262,
        1.0671404006768237, 1.0729348675259756, 1.0787607977571199, 1.0846183622133092,
        1.0905077326652577, 1.0964290818163769, 1.102382583307841, 1.1083684117236787,
        1.1143867425958924, 1.1204377524096067, 1.1265216186082418, 1.1326385195987192,
        1.1387886347566916, 1.1449721444318042, 1.1511892299529827, 1.1574400736337511,
        1.1637248587775775, 1.1700437696832502, 1.1763969916502812, 1.182784710984341,
        1.189207115002721, 1.1956643920398273, 1.202156731452703, 1.2086843236265816,
        1.215247359980469, 1.2218460329727576, 1.22848053610687, 1.2351510639369334,
        1.241857812073484, 1.2486009771892048, 1.255380757024691, 1.2621973503942507,
        1.2690509571917332, 1.275941778396392, 1.2828700160787783, 1.2898358734066657,
        1.2968395546510096, 1.3038812651919358, 1.3109612115247644, 1.318079601266064,
        1.3252366431597413, 1.3324325470831615, 1.339667524053303, 1.3469417862329458,
        1.3542555469368927, 1.3616090206382248, 1.3690024229745905, 1.3764359707545302,
        1.383909881963832, 1.3914243757719262, 1.3989796725383112, 1.4065759938190154,
        1.4142135623730951, 1.4218926021691656, 1.42961333839197, 1.4373759974489824,
        1.4451808069770467, 1.4530279958490526, 1.460917794180647, 1.4688504333369818,
        1.4768261459394993, 1.4848451658727524, 1.4929077282912648, 1.5010140696264256,
        1.5091644275934228, 1.5173590411982147, 1.5255981507445384, 1.533881997840956,
        1.5422108254079407, 1.550584877685, 1.559004400237837, 1.567469639965553,
        1.5759808451078865, 1.5845382652524937, 1.593142151342267, 1.6017927556826934,
        1.6104903319492543, 1.6192351351948637, 1.6280274218573478, 1.6368674497669644,
        1.645755478153965, 1.6546917676561943, 1.6636765803267364, 1.6727101796415966,
        1.681792830507429, 1.6909247992693053, 1.7001063537185235, 1.709337763100463,
        1.718619298122478, 1.7279512309618377, 1.7373338352737062, 1.746767386199169,
        1.7562521603732995, 1.7657884359332727, 1.7753764925265212, 1.785016611318935,
        1.7947090750031072, 1.804454167806624, 1.8142521755003989, 1.8241033854070534,
        1.8340080864093424, 1.843966568958626, 1.8539791250833855, 1.864046048397789,
        1.8741676341103, 1.8843441790323345, 1.8945759815869656, 1.9048633418176741,
        1.9152065613971474, 1.925605943636125, 1.9360617934922943, 1.9465744175792332,
        1.9571441241754002, 1.9677712232331759, 1.978456026387951, 1.9891988469672663,
    ];

    private static ReadOnlySpan<float> DTable =>
    [
        (float)(-1.4901161193847656e-08), (float)(2.9802322387695312e-08),
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        1.1283791670955126, -0.37612638903148427, 0.11283791635934358, -0.02686604912025618,
        0.005206760160490499,
    ];

    private static ReadOnlySpan<double> ChTable =>
    [
        -0.4999999999998181, 0.16666666666681407, -0.04166669845578799, 0.008333328785338493,
    ];

    private static ReadOnlySpan<double> CtTable =>
    [
        0.8777023949849978, 3.7, 0.4634594459136497, -1.4411533473283251,
        2.4804529237471646, -3.2268872806885516, 3.1822789433641323, -2.3097311555393483,
        1.120893497742982, -0.24054063081368343, -0.0923431569772441, 0.07445755843308839,
        0.001303398643906896, -0.016107485379421634, 0.0011106794945719596, 0.003590883161041724,
        4.304476145626969, 2.95, 0.1277870732084466, -0.2050575647371633,
        0.11677187850253941, -0.05604779654508989, 0.021876078119428374, -0.006440300708301159,
        0.0011412012141349293, 3.8348710612507015e-05, -8.722199940010998e-05, 1.5843323715748103e-05,
        4.583168277792045e-06, -2.13078125377227e-06, -2.1255636530549933e-07, 2.2754647679221864e-07,
    ];

    private static ReadOnlySpan<double> OffTable =>
    [
        0, 2,
    ];

    internal static float Erfc(float x)
    {
        float ax = MathF.Abs(x);
        double axd = ax, x2 = axd * axd;
        Bits32 t = new() { Value = x };
        uint at = t.Bits & (~0u >> 1), sgn = t.Bits >> 31;
        long i = at > SecondRangeBits ? 1 : 0;
        if (t.Bits > NegativeSaturationBits)
        {
            if (t.Bits >= NegativeInfinityBits)
            {
                if (float.IsNegativeInfinity(x)) return 2.0f;
                return x + x;
            }
            return 2.0f - 2.9802322e-08f;
        }
        if (at >= UnderflowBits)
        {
            if (at >= InfinityBits)
            {
                if (float.IsInfinity(x)) return 0.0f;
                return x + x;
            }
            return 1e-45f * 0.25f;
        }
        if (at <= CentralPathBits)
        {
            if (t.Bits == HardCaseBits)
                return 1.0000159f + 2.9802322e-08f;
            if (at <= TinyBits)
            {
                if (at == 0) return 1.0f;
                ReadOnlySpan<float> tiny = DTable;
                return 1.0f + tiny[(int)sgn];
            }
            ReadOnlySpan<double> p = CTable;
            double f0 = (double)x * (p[0] + x2 * (p[1] + x2 * (p[2] + x2 * (p[3] + x2 * (p[4])))));
            return (float)(1.0 - f0);
        }
        return ErfcOfRest(axd, x2, (int)i, (int)sgn);
    }

    private static float ErfcOfRest(double axd, double x2, int i, int sgn)
    {
        Bits64 jt = new() { Value = x2 * Log2Inverse - 1024.00390625 };
        long j = (long)(jt.Bits << 12) >> 48;
        Bits64 S = new() { Bits = (ulong)((j >> 7) + (0x3ff | (long)sgn << 11)) << 52 };
        ReadOnlySpan<double> ch = ChTable;
        double d = (x2 + Ln2StepHigh * j) + Ln2StepLow * j, d2 = d * d, e0 = ETable[(int)(j & 127)];
        double f = d + d2 * ((ch[0] + d * ch[1]) + d2 * (ch[2] + d * ch[3]));
        ReadOnlySpan<double> ct = CtTable; // rows of 16
        double z = (axd - ct[RowLength * i + 0]) / (axd + ct[RowLength * i + 1]), z2 = z * z, z4 = z2 * z2, z8 = z4 * z4;
        ReadOnlySpan<double> c = ct.Slice(RowLength * i + 3, TailLength);
        double s = (((c[0] + z * c[1]) + z2 * (c[2] + z * c[3])) + z4 * ((c[4] + z * c[5]) + z2 * (c[6] + z * c[7]))) +
          z8 * (((c[8] + z * c[9]) + z2 * (c[10] + z * c[11])) + z4 * (c[12]));
        s = ct[RowLength * i + 2] + z * s;
        ReadOnlySpan<double> off = OffTable;
        double r = (S.Value * (e0 - f * e0)) * s;
        double y = off[sgn] + r;
        return (float)y;
    }
}
