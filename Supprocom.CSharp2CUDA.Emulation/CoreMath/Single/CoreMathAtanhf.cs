/* Correctly-rounded inverse hyperbolic tangent function for binary32 value.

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
// ported to C# from src/binary32/atanh/atanhf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathAtanhf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's atanh; with other values, its result is no longer correctly rounded.
    private const uint
        OneShiftedBits = 0x7f000000u, // |x| = 1, the end of the domain (bits shifted left by one)
        CentralPathShiftedBits = 0x7a300000u, // |x| below 0.0371094 takes the polynomial
        TinyShiftedBits = 0x73713744u; // |x| below 0.000352112: the result is x rounded away from zero

    private static ReadOnlySpan<double> TrTable =>
    [
        0.9922480620443821, 0.9770992361009121, 0.9624060150235891, 0.9481481481343508,
        0.9343065693974495, 0.9208633098751307, 0.9078014176338911, 0.8951048944145441,
        0.8827586211264133, 0.8707483001053333, 0.8590604029595852, 0.8476821184158325,
        0.8366013076156378, 0.8258064519613981, 0.815286623314023, 0.8050314467400312,
        0.7950310558080673, 0.78527607396245, 0.7757575754076242, 0.7664670664817095,
        0.757396450266242, 0.7485380116850138, 0.7398843932896852, 0.7314285710453987,
        0.7231638412922621, 0.7150837983936071, 0.7071823198348284, 0.6994535513222218,
        0.6918918918818235, 0.6844919789582491, 0.677248677238822, 0.6701570674777031,
        0.6632124353200197, 0.6564102564007044, 0.6497461926192045, 0.6432160809636116,
        0.6368159204721451, 0.6305418722331524, 0.6243902444839478, 0.6183574870228767,
        0.6124401912093163, 0.606635071337223, 0.6009389664977789, 0.5953488368541002,
        0.5898617506027222, 0.5844748858362436, 0.5791855212301016, 0.5739910323172808,
        0.5688888896256685, 0.5638766512274742, 0.5589519646018744, 0.5541125535964966,
        0.5493562240153551, 0.5446808505803347, 0.5400843881070614, 0.5355648528784513,
        0.5311203319579363, 0.5267489720135927, 0.5224489793181419, 0.5182186234742403,
        0.5140562243759632, 0.5099601596593857, 0.5059288535267115, 0.5019607841968536,
    ];

    private static ReadOnlySpan<double> TlTable =>
    [
        0.0038910702064755593, 0.011583529917253579, 0.01915943215834426, 0.0266222572666821,
        0.033975330925150045, 0.041221834321774946, 0.04836481367310897, 0.05540718355577081,
        0.06235173900309606, 0.0692011609784502, 0.07595802085284992, 0.08262478691331487,
        0.08920382848175064, 0.09569742628881196, 0.10210777126004227, 0.1084369690266159,
        0.11468705059063057, 0.12085996822529385, 0.1269576052160364, 0.1329817738483913,
        0.13893422513065432, 0.14481664629879729, 0.15063066513628579, 0.15637785526388293,
        0.16205973468362792, 0.1676777713025389, 0.17323338410238578, 0.17872794488290744,
        0.18416278058662977, 0.1895391762128262, 0.19485837557728855, 0.20012158250006382,
        0.20532996242715057, 0.21048464732934077, 0.21558673262018843, 0.22063727996588015,
        0.22563732201152162, 0.23058785731370252, 0.23548985714373422, 0.2403442654004717,
        0.24515199416811606, 0.24991393457449784, 0.25463095142604886, 0.2593038824023371,
        0.2639335452760825, 0.26852073295571777, 0.2730662180496442, 0.2775707529626195,
        0.2820350684948413, 0.28645987745028084, 0.29084587023204084, 0.29519372376674946,
        0.29950409405906614, 0.3037776255561043, 0.3080149386805166, 0.31221664463895504,
        0.31638333477824293, 0.32051558893193816, 0.3246139735744894, 0.32867903636145596,
        0.3327113167818623, 0.33671133731504505, 0.34067961262950625, 0.3446166407358198,
    ];

    private static ReadOnlySpan<double> Ln2nTable =>
    [
        0.34657359016697264, 0.6931471804469453, 1.039720770726918, 1.3862943610068905,
        1.7328679512868632, 2.079441541566836, 2.4260151318468086, 2.7725887221267813,
        3.119162312406754, 3.4657359026867267, 3.8123094929666994, 4.158883083246672,
        4.505456673526645, 4.8520302638066175, 5.19860385408659, 5.545177444366563,
        5.891751034646535, 6.238324624926507, 6.58489821520648, 6.931471805486453,
        7.2780453957664255, 7.624618986046398, 7.971192576326371, 8.317766166606344,
    ];

    private static ReadOnlySpan<double> BTable =>
    [
        0.4999999998193859, -0.2500075119752796, 0.1666756818257912,
    ];

    private static ReadOnlySpan<double> STable =>
    [
        1, -1,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        0.33333333333333076, 0.20000000005949592, 0.14285692689117752, 0.11136190102118979,
    ];

    private static ReadOnlySpan<double> CTable2 =>
    [
        0.5, -0.2500000000000015, 0.16666666666666946, -0.12499999980249463,
        0.0999999997586265, -0.08333990646672795, 0.07143514433126309,
    ];

    private static float Special(float x)
    {
        Bits32 t = new() { Value = x };
        uint ax = t.Bits << 1;
        if (ax == OneShiftedBits)
        {
            return x / 0.0f;
        }
        if (float.IsNaN(x)) return x + x;
        return float.NaN;
    }
    internal static float Atanh(float x)
    {
        ReadOnlySpan<double> tr = TrTable;
        ReadOnlySpan<double> tl = TlTable;
        ReadOnlySpan<double> ln2n = Ln2nTable;
        ReadOnlySpan<double> b = BTable;
        ReadOnlySpan<double> s = STable;
        Bits32 t = new() { Value = x };
        uint ux = t.Bits, ax = ux << 1;
        if (ax < CentralPathShiftedBits || ax >= OneShiftedBits)
        {
            if (ax >= OneShiftedBits) return Special(x);
            if (ax < TinyShiftedBits)
            {
                if (ax == 0) return x;
                return MathF.FusedMultiplyAdd(x, 2.9802322e-08f, x);
            }
            else
            {
                ReadOnlySpan<double> c = CTable;
                double z = x, z2 = z * z, z4 = z2 * z2, p = c[0] + z2 * c[1] + z4 * (c[2] + z2 * c[3]);
                return (float)(z + (z * z2) * p);
            }
        }
        double sgn = s[(int)(ux >> 31)];
        uint e = ax >> 24, md = (uint)(((ux << 8) | 1UL << 31) >> (int)(126 - e)), mn = 0u - md;
        int nz = BitOperations.LeadingZeroCount(mn) + 1;
        mn <<= nz;
        uint jn = mn >> 26, jd = md >> 26;
        Bits64 tn = new() { Bits = (ulong)(((long)mn << 20) | ((long)1023 << 52)) },
                 td = new() { Bits = (ulong)(((long)md << 20) | ((long)1023 << 52)) };
        double zn = tn.Value * tr[(int)(jn)] - 1, zd = td.Value * tr[(int)(jd)] - 1, zn2 = zn * zn, zd2 = zd * zd;
        double rn = ((tl[(int)(jn)] - ln2n[nz - 1]) + zn * b[0]) + zn2 * (b[1] + zn * b[2]);
        double rd = (tl[(int)(jd)] + zd * b[0]) + zd2 * (b[1] + zd * b[2]);
        double r = sgn * (rd - rn);
        float ub = (float)(r), lb = (float)(r + sgn * 0.226e-9);
        if (ub != lb)
        {
            ReadOnlySpan<double> c = CTable2;
            double zn4 = zn2 * zn2, zd4 = zd2 * zd2;
            double fn = zn * (((c[0] + zn * c[1]) + zn2 * (c[2] + zn * c[3])) + zn4 * ((c[4] + zn * c[5]) + zn2 * c[6]));
            fn += 9.320943368621517e-16 * nz;
            fn += tl[(int)(jn)];
            double en = nz * 0.3465735902799736;
            double fd = zd * (((c[0] + zd * c[1]) + zd2 * (c[2] + zd * c[3])) + zd4 * ((c[4] + zd * c[5]) + zd2 * c[6]));
            fd += tl[(int)(jd)];
            r = fd - fn + en;
            ub = (float)(sgn * r);
        }
        return ub;
    }
}
