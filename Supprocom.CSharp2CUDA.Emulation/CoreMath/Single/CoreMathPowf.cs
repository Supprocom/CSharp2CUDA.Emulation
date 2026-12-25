/* Correctly-rounded power function for binary32 values.

Copyright (c) 2022-2025 Alexei Sibidanov and Paul Zimmermann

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
// ported to C# from src/binary32/pow/powf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

internal static class CoreMathPowf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's pow; with other values, its result is no longer correctly rounded.
    private const int
        BitsPerWord = sizeof(uint) * 8, // the bits of the float's word
        SmallestExponent = -149, // 2^-149 is the smallest float
        ExponentLimit = 128, // 2^128 is above every float
        LargestSmallPower = 15, // exact powers of an odd number above 1 need an exponent up to 15
        SqrtTwoIndex = 13, // table intervals above 13 are halved: the argument is then above sqrt 2
        ExponentFieldMask = 0x7ff; // the exponent bits of a double

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's pow; with other values, its result is no longer correctly rounded.
    private const uint
        PowerOfTwoMantissa = 1, // the odd mantissa of a power of two
        FractionMask = 0x7fffff; // the fraction bits of a float

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's pow; with other values, its result is no longer correctly rounded.
    private const ulong
        SqrtTwoFraction = 0x6a09e667f3bcdUL, // the fraction bits of sqrt 2
        RoundingTestMask = 0xfffffffUL, // the low 28 bits of the double result
        RoundingTestOffset = 468, // the error bound of the first path, in units of the double result
        RoundingTestWidth = 2 * RoundingTestOffset, // results this close to a float midpoint take the accurate path
        ExactWindow = 2; // an exact result is this close to a multiple of the mask

    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's pow; with other values, its result is no longer correctly rounded.
    private const double
        OverflowLog = 2048, // 16 * 128: the result is infinite
        UnderflowLog = -2400, // 16 * -150: the result is a zero
        LinearLog = 1.4901161193847656e-08, // 2^-26: the result is 1 + z rounded
        LowPartLimit = 4.0389678347315804e-28; // 2^-91: smaller low parts are rounding noise

    private static ReadOnlySpan<uint> XmaxTable =>
    [
        0, 0xffffff, 4095, 255,
        63, 27, 15, 9,
        7, 5, 5, 3,
        3, 3, 3, 3,
    ];

    private static ReadOnlySpan<double> IxTable =>
    [
        1.0, 0.9696969696960878, 0.9411764705873793, 0.9142857142869616,
        0.8888888888905058, 0.8648648648668313, 0.8421052631601924, 0.8205128205154324,
        0.8000000000029104, 0.7804878048773389, 0.7619047619082266, 0.7441860465114587,
        0.7272727272720658, 0.711111111108039, 0.6956521739120944, 0.6808510638293228,
        0.6666666666642413, 0.6530612244896474, 0.6399999999994179, 0.6274509803915862,
        0.6153846153829363, 0.6037735849022283, 0.5925925925912452, 0.5818181818176527,
        0.571428571427532, 0.5614035087710363, 0.551724137927522, 0.5423728813548223,
        0.5333333333328483, 0.5245901639354997, 0.5161290322575951, 0.5079365079363924,
        0.5,
    ];

    private static ReadOnlySpan<double> LixTable =>
    [
        0.0, 0.0, -0.04443359375, 3.9474390234438854e-05,
        -0.08740234375, -6.049750165153175e-05, -0.12890625, -0.0003767669429982701,
        -0.169921875, -3.1264396881159154e-06, -0.208984375, -0.0004689906256694731,
        -0.248046875, 0.0001193615603508767, -0.28515625, -0.0002459688576559096,
        -0.322265625, 0.0003375301178861461, -0.357421875, -0.00013012961939581666,
        -0.392578125, 0.0002607022278003286, -0.42578125, -0.00048350470242596976,
        -0.458984375, -0.0004472436386093797, -0.4921875, 0.00033440366409270264,
        0.4765625, -0.00012445605898105753, 0.4453125, 9.86483213785352e-05,
        0.4140625, 0.0009749992735953246, 0.384765625, 0.0005245308844637542,
        0.35546875, 0.0006750602239631808, 0.328125, -0.0005503419728077132,
        0.298828125, 0.0007321568549714691, 0.271484375, 0.0005951704286000489,
        0.2451171875, -4.689666748853101e-06, 0.21875, -0.00010971352597172757,
        0.1923828125, 0.00026226543977164556, 0.1669921875, 0.00011779833296210864,
        0.1416015625, 0.0004174423632430148, 0.1171875, 0.00016945063520646333,
        0.09326171875, -0.00015231435983065282, 0.0693359375, -7.32750599339986e-05,
        0.0458984375, -9.47478881873323e-05, 0.022705078125, 1.4998374755498776e-05,
        0.0, 0.0,
    ];

    private static ReadOnlySpan<double> CTable =>
    [
        1.4426950408889634, -0.7213475204444817, 0.4808983469635712, -0.36067376022317404,
        0.28853899623008594, -0.24044915938489397, 0.20617758474822143, -0.1804151705675918,
    ];

    private static ReadOnlySpan<double> CeTable =>
    [
        0.043321698784995886, 0.0009383847928200837, 1.3550807712983854e-05, 1.4676119301623784e-07,
        1.271309415715539e-09, 9.382438953978075e-12,
    ];

    private static ReadOnlySpan<double> TbTable =>
    [
        1.0, 1.0442737824274138, 1.0905077326652577, 1.1387886347566916,
        1.189207115002721, 1.241857812073484, 1.2968395546510096, 1.3542555469368927,
        1.4142135623730951, 1.4768261459394993, 1.5422108254079407, 1.6104903319492543,
        1.681792830507429, 1.7562521603732995, 1.8340080864093424, 1.9152065613971474,
    ];

    private static ReadOnlySpan<double> OTable =>
    [
        1, 2,
    ];

    private static ReadOnlySpan<double> ChTable =>
    [
        2.8853900817779268, 4.071054748191002e-17, 0.9617966939259756, 5.057761609823965e-17,
        0.5770780163555853, 5.2552074957089844e-17, 0.4121985831111324, 1.2966716928545934e-17,
        0.3205988979753255, 2.2721007160373763e-17, 0.26230818925246924, -1.3180082845309455e-17,
        0.22195308322397042, -7.03730411210251e-18, 0.19235933776779732, 1.3451966316321192e-17,
        0.16972889712828465, -4.892356301506132e-18, 0.15185945002402543, 1.1034764462533595e-18,
        0.13749878152691522, -1.0236531880234422e-17, 0.12347055433477307, -2.2899638320795317e-18,
        0.13806280141791244, 8.12205453916993e-18,
    ];

    private static ReadOnlySpan<double> CeTable2 =>
    [
        1.0, 6.210306603644812e-30, 0.6931471805599453, 2.3190468138467075e-17,
        0.24022650695910072, -9.493931257207092e-18, 0.05550410866482158, -3.1658222912778202e-18,
        0.009618129107628477, 2.8324649708472296e-19, 0.0013333558146428443, 1.392811665254468e-20,
        0.0001540353039338161, 1.1765991431639673e-20, 1.5252733804059841e-05, -8.0442948550066915e-22,
        1.3215486790144314e-06, -6.293372509344185e-23, 1.0178086009239703e-07, -1.3006186993534895e-24,
        7.054911620796934e-09, -1.659037271615654e-25, 4.4455382718682324e-10, -5.296718261089315e-28,
        2.5678436021925767e-11, 6.132224146744111e-28, 1.3691488868804127e-12, -2.8921457069199386e-29,
        6.778715106350512e-14, -6.174675424236808e-30, 3.132431569193972e-15, 1.9136583918642863e-31,
        1.3594238037092167e-16, -8.23812497323582e-33, 5.542771640076379e-18, -4.787321441390354e-35,
    ];


    internal static float Pow(float x0, float y0)
    {
        if (x0 == 1.0f) return x0;
        if (y0 == 0.0f) return 1.0f;
        if (x0 == -1.0f) return float.IsNaN(y0) ? y0 : Isint(y0) ? (Isodd(y0) ? x0 : -x0) : float.NaN;
        if (y0 == 1.0f) return x0;
        if (!float.IsFinite(y0))
        {
            if (float.IsNaN(x0) || float.IsNaN(y0)) return x0 + y0;
            return (MathF.Abs(x0) < 1.0f) ^ (y0 < 0.0f) ? 0.0f : float.PositiveInfinity;
        }
        if (float.IsNaN(x0)) return x0 + x0;
        if (float.IsInfinity(x0) || x0 == 0.0f) return PowOfZeroOrInfinity(x0, y0);
        if (x0 < 0.0f && !Isint(y0)) return float.NaN;
        return PowOfFinite(x0, y0);
    }

    private static float PowOfZeroOrInfinity(float x0, float y0)
    {
        // an odd integer exponent keeps the sign; a negative exponent takes the reciprocal
        float x = Isodd(y0) ? x0 : MathF.Abs(x0);
        return y0 < 0.0f ? 1.0f / x : x;
    }

    private static float PowOfFinite(float x0, float y0)
    {
        double x = x0, y = y0;
        Bits64 tx = new() { Value = x };
        ulong m = tx.Bits & ~(ulong)0 >> 12;
        int e = (int)(((tx.Bits >> 52) & (ulong)ExponentFieldMask) - 0x3ff);
        int j = (int)((m + (1UL << (52 - 6))) >> (52 - 5)), k = j > SqrtTwoIndex ? 1 : 0;
        e += k;
        Bits64 xd = new() { Bits = m | (ulong)0x3ff << 52 };
        double z = Math.FusedMultiplyAdd(xd.Value, IxTable[j], -1.0);
        double z2 = z * z, z4 = z2 * z2;
        double c6 = CTable[6] + z * CTable[7];
        double c4 = CTable[4] + z * CTable[5];
        double c2 = CTable[2] + z * CTable[3];
        double c0 = CTable[0] + z * CTable[1];
        c0 += z2 * c2;
        c4 += z2 * c6;
        c0 += z4 * c4;
        double l = z * c0 - LixTable[2 * j + 1];
        y *= 16;
        double zt = (e - LixTable[2 * j]) * y;
        z = l * y + zt;
        // a negative x has a negative result for an odd exponent
        bool negative = x0 < 0.0f && Isodd(y0);
        if (z > OverflowLog) return negative ? float.NegativeInfinity : float.PositiveInfinity;
        if (z < UnderflowLog) return negative ? -0.0f : 0.0f;
        // not negated: a negative x has an integer exponent, so its z is this small only where the result is 1
        if (Math.Abs(z) < LinearLog) return (float)(1.0 + z);
        double ia = Math.Floor(z), h = Math.FusedMultiplyAdd(l, y, zt - ia);
        Bits64 rr = new() { Value = Exp16th(ia, h) };
        if (((rr.Bits + RoundingTestOffset) & RoundingTestMask) <= RoundingTestWidth)
        {
            return PowfAccurate2(x0, y0, IsExact(x0, y0));
        }
        return (float)(negative ? -rr.Value : rr.Value);
    }

    // 2^((ia + h) / 16) for an integer ia and h in [0, 1)
    private static double Exp16th(double ia, double h)
    {
        long il = (long)ia, jl = il & 0xf, el = il - jl;
        el >>= 4;
        double s = TbTable[(int)jl];
        Bits64 su = new() { Bits = ((ulong)el + 0x3ff) << 52 };
        s *= su.Value;
        double h2 = h * h;
        double c0 = CeTable[0] + h * CeTable[1];
        double c2 = CeTable[2] + h * CeTable[3];
        double c4 = CeTable[4] + h * CeTable[5];
        c0 += h2 * (c2 + h2 * c4);
        double w = s * h;
        return s + w * c0;
    }

    private static double Muldd(double xh, double xl, double ch, double cl, out double l)
    {
        double ahlh = ch * xl, alhh = cl * xh, ahhh = ch * xh, ahhl = Math.FusedMultiplyAdd(ch, xh, -ahhh);
        ahhl += alhh + ahlh;
        ch = ahhh + ahhl;
        l = (ahhh - ch) + ahhl;
        return ch;
    }
    private static double Mulddd(double xh, double xl, double ch, out double l)
    {
        double ahlh = ch * xl, ahhh = ch * xh, ahhl = Math.FusedMultiplyAdd(ch, xh, -ahhh);
        ahhl += ahlh;
        ch = ahhh + ahhl;
        l = (ahhh - ch) + ahhl;
        return ch;
    }
    private static double Polydd(double xh, double xl, int n, ReadOnlySpan<double> c, out double l)
    {
        int i = n - 1;
        double ch = c[2 * i], cl = c[2 * i + 1];
        while (--i >= 0)
        {
            ch = Muldd(xh, xl, ch, cl, out cl);
            double th = ch + c[2 * i], tl = (c[2 * i] - th) + ch;
            ch = th;
            cl += tl + c[2 * i + 1];
        }
        l = cl;
        return ch;
    }
    private static bool Isint(float y0)
    {
        Bits32 wy = new() { Value = y0 };
        int ey = (int)((wy.Bits >> 23) & 0xff) - 127, s = ey + 9;
        if (ey >= 0)
        {
            if (s >= BitsPerWord) return true;
            return (wy.Bits << s) == 0;
        }
        if ((wy.Bits << 1) == 0) return true;
        return false;
    }
    private static bool Isodd(float y0)
    {
        Bits32 wy = new() { Value = y0 };
        int ey = (int)((wy.Bits >> 23) & 0xff) - 127, s = ey + 9, odd = 0;
        if (ey >= 0)
        {
            if (s < BitsPerWord && (wy.Bits << s) == 0) odd = (int)((wy.Bits >> (BitsPerWord - s)) & 1);
            if (s == BitsPerWord) odd = (int)(wy.Bits & 1);
        }
        return odd != 0;
    }
    // whether x^y can be a float or the midpoint of two floats
    private static bool IsExact(float x, float y)
    {
        Bits32 v = new() { Value = x }, w = new() { Value = y };
        if (MathF.Abs(x) == 1.0f) return true;
        if ((w.Bits << (32 - 16)) != 0) return false;
        uint m = OddMantissa(v.Bits, out int e);
        if (y >= 0 && Isint(y)) return IsExactIntegerPower(m, e, y);
        uint n = OddMantissa(w.Bits, out int f);
        return y < 0 ? IsExactNegativePower(m, e, n, f) : IsExactRootPower(m, e, n, f);
    }

    // |value| = mantissa * 2^exponent with an odd mantissa
    private static uint OddMantissa(uint bits, out int exponent)
    {
        uint m = bits & FractionMask;
        int e = (int)((bits << 1) >> 24) - 0x96;
        if (e >= SmallestExponent)
            m |= 0x800000;
        else
            e++;
        int t = BitOperations.TrailingZeroCount(m);
        exponent = e + t;
        return m >> t;
    }

    private static bool IsExactIntegerPower(uint m, int e, float y)
    {
        if (m == PowerOfTwoMantissa) return SmallestExponent <= y * e && y * e < ExponentLimit;
        if (LargestSmallPower < y) return false;
        int power = (int)y;
        if (m > XmaxTable[power]) return false;
        ulong my = m * m;
        for (int i = 2; i < power; i++)
            my = my * m;
        int t = BitOperations.Log2(m) + 1;
        int ez = e * power + t;
        if (ez <= SmallestExponent || ExponentLimit < ez) return false;
        return e * power >= SmallestExponent;
    }

    private static bool IsExactNegativePower(uint m, int e, uint n, int f)
    {
        int ez;
        if (m != PowerOfTwoMantissa) return false;
        if (f >= 0)
            ez = (int)(((e >= 0) ? -(e << f) : (-e << f)) * n);
        else
        {
            int t = BitOperations.TrailingZeroCount(e);
            if (-f > t) return false;
            ez = (int)((-e >> (-f)) * n);
        }
        return SmallestExponent <= ez && ez < ExponentLimit;
    }

    private static bool IsExactRootPower(uint m, int e, uint n, int f)
    {
        while ((f++) != 0)
        {
            if ((e & 1) != 0) return false;
            e = e / 2;
            float dm = (float)m;
            float s = MathF.Round(MathF.Sqrt(dm));
            if (s * s != dm) return false;
            m = (uint)s;
        }
        if (m > PowerOfTwoMantissa)
        {
            if (LargestSmallPower < n) return false;
            if (m > XmaxTable[(int)n]) return false;
        }
        uint my = m, n0 = n;
        while (n0-- > 1)
            my = my * m;
        int t = BitOperations.Log2(my) + 1;
        return SmallestExponent <= e * (int)n && e * (int)n + t <= ExponentLimit;
    }

    private static float PowfAccurate2(float x0, float y0, bool isExact)
    {
        double x = x0, y = y0;
        Bits64 t = new() { Value = x };
        int e = (int)(((t.Bits >> 52) & (ulong)ExponentFieldMask) - 0x3ff);
        t.Bits &= ~(ulong)0 >> 12;
        int k = t.Bits > SqrtTwoFraction ? 1 : 0;
        e += k;
        t.Bits |= (long)0x3ff << 52;
        x = t.Value;
        double xm = x - OTable[k], xp = x + OTable[k], zh = xm / xp, zl = Math.FusedMultiplyAdd(zh, -xp, xm) / xp;
        double z2l, z2h = Muldd(zh, zl, zh, zl, out z2l);
        z2h = Polydd(z2h, z2l, 13, ChTable, out z2l);
        zh = Muldd(zh, zl, z2h, z2l, out zl);
        zh = Mulddd(zh, zl, y, out zl);
        double ey = e * y, eh = ey + zh, el = ((ey - eh) + zh) + zl, ee = Math.Round(eh);
        eh -= ee;
        eh = Polydd(eh, el, 18, CeTable2, out el);
        Bits64 r = new() { Bits = (ulong)(0x3ff + (long)ee) << 52 };
        Bits64 ll = new() { Value = el }, lh = new() { Value = eh };
        if ((!isExact && (lh.Bits & RoundingTestMask) == 0) || (isExact && ((lh.Bits + 1) & RoundingTestMask) <= ExactWindow))
        {
            if (Math.Abs(ll.Value) > LowPartLimit)
            {
                if (el < 0)
                {
                    lh.Bits--;
                    eh = lh.Value;
                }
                else
                {
                    lh.Bits++;
                    eh = lh.Value;
                }
            }
        }
        eh *= r.Value;
        if (x0 < 0.0f && Isodd(y0)) eh = -eh;
        return (float)eh;
    }
}
