/* Correctly-rounded power function for two binary64 values.

Copyright (c) 2022-2025 CERN and Inria
Authors: Tom Hubrecht and Paul Zimmermann

Copyright (c) 2022, 2023 CERN and Inria
Authors: Tom Hubrecht and Paul Zimmermann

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
// ported to C# from src/binary64/pow/pow.c at commit 441f0ee.
// ported to C# from src/binary64/pow/qint.h at commit 441f0ee.
// ported to C# from src/binary64/pow/pow.h at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

// The third phase of CORE-MATH's pow, in 256-bit precision.
internal static partial class CoreMathPowQint
{
    // UGG override: UGG7001
    // Why: this is the reduction bound of CORE-MATH's pow; with another value, its tables have no entry.
    private const ulong SqrtTwoHigh = 0xb504f333f9de6484ul; // sqrt(2), the upper bits of the mantissa

    // UGG override: UGG7001
    // Why: these are the step counts of the polynomials and the exponent bounds of CORE-MATH's pow; with other values, the result is no longer correctly rounded.
    private const int
        LogSteps11 = 4, // the logarithm's steps below this use one limb of the previous result
        LogSteps21 = 8, // below this two limbs
        LogSteps31 = 14, // below this three limbs
        ExpSteps22 = 7, // the exponential's steps below this use two limbs
        ExpSteps33 = 12, // below this three limbs
        LargestExponent = 1023, // the largest exponent of a finite double
        OverflowExponent = 1024, // 2^1024, which still rounds to a finite double when the mantissa is below 1
        SubnormalExponent = -1023, // results at or below this exponent are subnormal
        SmallestExponent = -1074, // the exponent of the smallest double
        HalfSmallestExponent = -1075, // half of the smallest double
        ExponentFieldMask = 0x7ff; // the eleven exponent bits

    // log x for x > 0.
    internal static Qint Log(Qint x)
    {
        long e = x.Exponent;
        int i;
        if (x.Hh > SqrtTwoHigh)
        {
            e++;
            i = (int)(x.Hh >> (63 + 1 - 7));
        }
        else
        {
            i = (int)(x.Hh >> (63 - 7));
        }
        x = x with { Exponent = x.Exponent - e };
        Qint z = Qint.Multiply(x, Qint.Read(Inverse1, i - 90));
        int j = (int)(z.Hh >> (int)(63 - 13 - z.Exponent));
        z = Qint.Multiply(z, Qint.Read(Inverse2, j - 8128));
        z = Qint.Add(MinusOne, z);
        Qint r = Qint.Multiply(e, Ln2);
        Qint p = LogPolynomial(z);
        p = Qint.Add(Qint.Read(LogInverse2, j - 8128), p);
        p = Qint.Add(Qint.Read(LogInverse1, i - 90), p);
        return Qint.Add(p, r);
    }

    private static Qint MinusOne => new((UInt128)1 << 127, 0, 0, 1);

    private static Qint Ln2 => new(new UInt128(0xb17217f7d1cf79abul, 0xc9e3b39803f2f6aful), new UInt128(0x40f343267298b62dul, 0x8a0d175b8baafa2bul), -1, 0);

    private static Qint InverseLn2 => new(new UInt128(0xb8aa3b295c17f0bcul, 0), 0, 12, 0);

    private static Qint LogPolynomial(in Qint z)
    {
        Qint r = Qint.Multiply11(Qint.Read(LogCoefficients, 0), z);
        r = Qint.AddHigh(Qint.Read(LogCoefficients, 1), r);
        int k = 2;
        for (; k < LogSteps11; k++)
            r = Qint.AddHigh(Qint.Read(LogCoefficients, k), Qint.Multiply11(r, z));
        for (; k < LogSteps21; k++)
            r = Qint.AddHigh(Qint.Read(LogCoefficients, k), Qint.Multiply21(r, z));
        for (; k < LogSteps31; k++)
            r = Qint.Add(Qint.Read(LogCoefficients, k), Qint.Multiply31(r, z));
        for (; k < LogCoefficients.Length / 6; k++)
            r = Qint.Add(Qint.Read(LogCoefficients, k), Qint.Multiply41(r, z));
        return Qint.Multiply41(r, z);
    }

    private static Qint ExpPolynomial(in Qint y)
    {
        Qint r = Qint.Multiply11(y, Qint.Read(ExpCoefficients, 0));
        r = Qint.AddHigh(Qint.Read(ExpCoefficients, 1), r);
        int k = 2;
        for (; k < ExpSteps22; k++)
            r = Qint.AddHigh(Qint.Read(ExpCoefficients, k), Qint.Multiply22(y, r));
        for (; k < ExpSteps33; k++)
            r = Qint.Add(Qint.Read(ExpCoefficients, k), Qint.Multiply33(y, r));
        for (; k < ExpCoefficients.Length / 6; k++)
            r = Qint.Add(Qint.Read(ExpCoefficients, k), Qint.Multiply(y, r));
        return r;
    }

    private static long ToInteger(in Qint a)
    {
        if (a.Exponent < 0)
            return 0;
        long r = (long)(a.Hh >> (int)(63 - a.Exponent));
        return a.Sign != 0 ? -r : r;
    }

    // e^x.
    internal static Qint Exp(in Qint x)
    {
        long k = ToInteger(Qint.Multiply11(x, InverseLn2));
        Qint kLn2 = Qint.Multiply(k, Ln2);
        kLn2 = kLn2 with { Exponent = kLn2.Exponent - 12, Sign = kLn2.Sign ^ 1 };
        Qint y = Qint.Add(x, kLn2);
        long m = k >> 12;
        int i2 = (int)((k >> 6) & 0x3f);
        int i1 = (int)(k & 0x3f);
        Qint r = ExpPolynomial(y);
        r = Qint.Multiply(Qint.Read(Powers1, i2), r);
        r = Qint.Multiply(Qint.Read(Powers2, i1), r);
        return r with { Exponent = r.Exponent + m };
    }

    // Rounds a subnormal result to the bits it has as a double.
    private static Qint Subnormalize(in Qint a)
    {
        if (a.Exponent > SubnormalExponent)
            return a;
        int ex = (int)-(1011 + a.Exponent);
        ulong hi = a.Hh >> ex;
        ulong md = (a.Hh >> (ex - 1)) & 0x1;
        ulong lo = (a.Hh & (~0UL >> ex)) != 0 || a.Hl != 0 || a.Rl != 0 ? 1UL : 0UL;
        hi += lo != 0 ? md : hi & md;
        ulong high = hi << ex;
        long exponent = a.Exponent;
        if (high == 0)
        {
            exponent++;
            high = 1UL << 63;
        }
        return new Qint(new UInt128(high, 0), 0, exponent, a.Sign);
    }

    // Rounded to nearest, ties to even.
    internal static double ToDouble(Qint a)
    {
        if (a.Exponent == HalfSmallestExponent)
        {
            ulong roundBit = a.Hh >> 63;
            bool sticky = (a.Hh << 1) != 0 || a.Hl != 0 || a.Rl != 0;
            double tiny = (roundBit == 0 || !sticky) ? 0.0 : double.Epsilon;
            return a.Sign != 0 ? -tiny : tiny;
        }
        a = Subnormalize(a);
        double r = B64.Value((a.Hh >> 11) | (0x3fful << 52) | (a.Sign << 63));
        double rd = 0.0;
        if ((a.Hh & 0x400) != 0)
            rd += 1.1102230246251565e-16;
        if ((a.Hh & 0x3ff) != 0 || a.Hl != 0 || a.Rl != 0)
            rd += 5.551115123125783e-17;
        if (a.Sign != 0)
            rd = -rd;
        r += rd;
        if (a.Exponent > SubnormalExponent)
        {
            if (a.Exponent > LargestExponent)
                return a.Exponent == OverflowExponent ? r * 2.0 * 8.98846567431158e+307 : double.PositiveInfinity;
            return r * B64.Value((ulong)((a.Exponent + 1023) & ExponentFieldMask) << 52);
        }
        if (a.Exponent < SmallestExponent)
        {
            // half the smallest double, or a product of two copies of it, which is zero
            return a.Exponent == HalfSmallestExponent ? r * 0.5 * double.Epsilon : double.Epsilon * double.Epsilon;
        }
        return r * B64.Value(1UL << (int)(a.Exponent + 1074));
    }
}
