/* Correctly-rounded inverse hyperbolic cosine function for binary32 format.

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
// ported to C# from src/binary32/acosh/acoshf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

internal static class CoreMathAcoshf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's acosh; with other values, its result is no longer correctly rounded.
    private const uint
        OneBits = 0x3f800000u, // x = 1, the start of the domain
        NearOneBits = 0x3f99db23u, // x up to 1.202 is computed from x - 1
        InfinityBits = 0x7f800000u; // positive infinity

    private const long
        RoundingTestMask = 0xfffffffL; // the low 28 bits of the double result

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's acosh; with other values, its result is no longer correctly rounded.
    private const int
        RoundingTestOffset = 259000, // added before the test for a result near a midpoint
        RoundingTestWidth = 260000; // double results this close to a float midpoint are redone

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's acosh; with other values, its result is no longer correctly rounded.
    private const double
        Ln2Low = 1.4286068203094173e-06, // what Ln2High leaves of ln 2
        Ln2High = 0.693145751953125; // the upper part of ln 2

    // asinhf.c has the same four tables.
    internal static ReadOnlySpan<double> IxTable =>
    [
        1.0, 0.9922480620152783, 0.9846153846156085, 0.977099236639333,
        0.9696969696960878, 0.962406015038141, 0.9552238805918023, 0.9481481481489027,
        0.9411764705873793, 0.9343065693392418, 0.9275362318876432, 0.9208633093512617,
        0.9142857142869616, 0.9078014184342464, 0.9014084507070947, 0.8951048950984841,
        0.8888888888905058, 0.8827586206898559, 0.8767123287689174, 0.8707482993195299,
        0.8648648648668313, 0.8590604026830988, 0.8533333333325572, 0.8476821192016359,
        0.8421052631601924, 0.8366013071936322, 0.8311688311659964, 0.8258064516121522,
        0.8205128205154324, 0.8152866242016898, 0.8101265822770074, 0.8050314465363044,
        0.8000000000029104, 0.7950310558953788, 0.7901234567834763, 0.7852760736132041,
        0.7804878048773389, 0.7757575757568702, 0.7710843373497482, 0.766467065870529,
        0.7619047619082266, 0.7573964496987173, 0.7529411764699034, 0.7485380116995657,
        0.7441860465187347, 0.7398843930568546, 0.7356321839033626, 0.7314285714237485,
        0.7272727272793418, 0.7231638418015791, 0.7191011235991027, 0.7150837988883723,
        0.711111111115315, 0.7071823204460088, 0.7032967033010209, 0.6994535519188503,
        0.6956521739193704, 0.6918918918963755, 0.6881720430101268, 0.6844919786090031,
        0.6808510638365988, 0.6772486772533739, 0.6736842105310643, 0.6701570680597797,
        0.6666666666715173, 0.6632124352327082, 0.6597938144259388, 0.6564102564152563,
        0.6530612244969234, 0.6497461928956909, 0.6464646464592079, 0.6432160803960869,
        0.6399999999994179, 0.6368159203993855, 0.6336633663304383, 0.6305418719275622,
        0.6274509803915862, 0.6243902439018711, 0.6213592232961673, 0.6183574879250955,
        0.6153846153902123, 0.6124401913839392, 0.6095238095294917, 0.6066350710898405,
        0.6037735849095043, 0.6009389671380632, 0.5981308411282953, 0.5953488372033462,
        0.5925925925985212, 0.589861751155695, 0.58715596330876, 0.5844748858507955,
        0.5818181818176527, 0.5791855203569867, 0.5765765765827382, 0.5739910313859582,
        0.571428571434808, 0.5688888888835208, 0.566371681416058, 0.5638766519841738,
        0.5614035087783122, 0.5589519650675356, 0.5565217391267652, 0.5541125541058136,
        0.551724137927522, 0.549356223171344, 0.5470085470151389, 0.5446808510605479,
        0.5423728813620983, 0.540084388179821, 0.5378151260520099, 0.5355648535623914,
        0.5333333333401242, 0.5311203319433844, 0.528925619830261, 0.5267489711986855,
        0.5245901639282238, 0.5224489795946283, 0.5203252032515593, 0.5182186234887922,
        0.5161290322575951, 0.5140562248998322, 0.5120000000024447, 0.5099601593683474,
        0.5079365079436684, 0.5059288537595421, 0.5039370078739012, 0.501960784313269,
        0.5,
    ];

    internal static ReadOnlySpan<double> LixTable =>
    [
        0.0, 0.007782140442282323, 0.01550418653573788, 0.023167059283467056,
        0.030771658667663182, 0.03831886430156817, 0.04580953603675117, 0.05324451451801648,
        0.060624621817344335, 0.06795066191260048, 0.07522342123372218, 0.08244366921243883,
        0.0896121586883229, 0.09672962646457652, 0.10379679367846033, 0.11081436634745238,
        0.11778303565456447, 0.12470347850072987, 0.1315763577866729, 0.1384023228593465,
        0.14518200984222415, 0.15191604202754727, 0.15860503017754807, 0.16524957289962727,
        0.17185025692393074, 0.17840765746792978, 0.1849223384974226, 0.19139485300053896,
        0.19782574332673664, 0.20421554143130569, 0.21056476910916863, 0.2168739383062987,
        0.22314355131057179, 0.22937410107143966, 0.23556607132117974, 0.2417199368953306,
        0.24783616390549076, 0.25391520998187295, 0.2599575244364713, 0.2659635484941821,
        0.2719337154790943, 0.2778684510106186, 0.2837681731315541, 0.2896332925781541,
        0.2954642128842862, 0.30126133058725674, 0.30702503530127834, 0.31275571001049074,
        0.31845373110943964, 0.32411946866296587, 0.32975328636746576, 0.33535554191317973,
        0.3409265869646815, 0.34646676734052423, 0.3519764231510391, 0.35745588891282254,
        0.3629054936802735, 0.3683255611522275, 0.37371640979449355, 0.37907835293587894,
        0.3844116989003276, 0.3897167511330903, 0.3949938082338204, 0.4002431641315602,
        0.4054651081008884, 0.4106599249859505, 0.41582789515439755, 0.4209692946365126,
        0.42608439529998615, 0.43117346481484703, 0.4362367667833309, 0.44127456081408384,
        0.446287102629329, 0.4512746441372985, 0.45623743349136464, 0.461175715112052,
        0.46608972992550873, 0.4709797152197005, 0.4758459048776946, 0.48068852934188655,
        0.4855078157726059, 0.49030398805110553, 0.4950772667885292, 0.49982786955679037,
        0.5045560107460288, 0.5092619017866247, 0.5139457510908656, 0.5186077642180501,
        0.5232481437545434, 0.5278670896147033, 0.53246479885924, 0.5370414658865381,
        0.5415972824336539, 0.5461324376067759, 0.5506471179419757, 0.5551415075477776,
        0.5596157879245087, 0.564070138294239, 0.5685047353524414, 0.5729197535586023,
        0.5773153650234549, 0.5816917396309845, 0.5860490450101721, 0.5903874466143408,
        0.5947071077530592, 0.5990081896544962, 0.6032908514260334, 0.6075552502305672,
        0.6118015410946243, 0.6160298772263143, 0.6202404097489017, 0.6244332880008658,
        0.6286086594096412, 0.6327666695838844, 0.636907462245482, 0.6410311794109268,
        0.6451379613854081, 0.6492279466197666, 0.6533012720136552, 0.6573580726948313,
        0.6613984822462745, 0.6654226325446357, 0.6694306539378544, 0.673422675200798,
        0.677398823577709, 0.6813592247988082, 0.6853040030991467, 0.6892332812397185,
        0.6931471805599453,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        -0.08333333333328993, 0.018749999994215116, -0.0055803568456194285, 0.0018988638601201038,
        -0.0006990184157670764, 0.00027017646829586764, -0.00010420707647055027, 3.116411306139845e-05,
    ];

    internal static ReadOnlySpan<double> CTable2 =>
    [
        1.0000000000932958, -0.5000037855050093, 0.33332252602066714,
    ];

    internal static ReadOnlySpan<double> CpTable =>
    [
        1.0, -0.5, 0.33333333331462334, -0.24999999997581948,
        0.20000326978745125, -0.16666993701509006,
    ];

    private static float Special(float x)
    {
        Bits32 t = new() { Value = x };
        if (x == 1.0f) return 0.0f;
        if (float.IsNaN(x)) return x + x;
        if (float.IsPositiveInfinity(x)) return x;
        return float.NaN;
    }
    internal static float Acosh(float x)
    {
        ReadOnlySpan<double> ix = IxTable;
        ReadOnlySpan<double> lix = LixTable;
        Bits32 t = new() { Value = x };
        if (t.Bits <= OneBits)
        {
            return Special(x);
        }
        else if (t.Bits <= NearOneBits)
        {
            float zf = x - 1.0f;
            double z = zf, a = Math.Sqrt(2.0 * z);
            ReadOnlySpan<double> c = CTable;
            double z2 = z * z, z4 = z2 * z2;
            double f = ((c[0] + z * c[1]) + z2 * (c[2] + z * c[3])) + z4 * ((c[4] + z * c[5]) + z2 * (c[6] + z * c[7]));
            double r = a + (a * z) * f;
            return (float)r;
        }
        else if (t.Bits < InfinityBits)
        {
            double xd = x, x2 = xd * xd;
            Bits64 tp = new() { Value = xd + Math.Sqrt(x2 - 1) };
            ulong m = tp.Bits & (~(ulong)0 >> 12);
            int j = (int)((m + ((long)1 << (52 - 8))) >> (52 - 7));
            int e = (int)((tp.Bits >> 52) - 0x3ff);
            Bits64 w = new() { Bits = m | (ulong)0x3ff << 52 };
            double z = w.Value * ix[j] - 1.0;
            ReadOnlySpan<double> c = CTable2;
            double z2 = z * z;
            Bits64 r = new() { Value = ((lix[128] * e + lix[j]) + z * c[0]) + z2 * (c[1] + z * c[2]) };
            if (((r.Bits + RoundingTestOffset) & RoundingTestMask) < RoundingTestWidth)
            {
                ReadOnlySpan<double> cp = CpTable;
                z2 = z * z;
                double c0 = cp[0] + z * cp[1];
                double c2 = cp[2] + z * cp[3];
                double c4 = cp[4] + z * cp[5];
                c0 += z2 * (c2 + z2 * c4);

                double Lh = Ln2High * e, Ll = Ln2Low * e;
                r.Value = (z * c0 + (Ll + lix[j])) + Lh;
                if ((r.Bits & RoundingTestMask) == 0)
                {
                    double h = (z * c0 + (Ll + lix[j])) + (Lh - r.Value);
                    r.Value = r.Value + 64.0 * h;
                }
            }
            return (float)(r.Value);
        }
        else
        {
            return Special(x);
        }
    }
}
