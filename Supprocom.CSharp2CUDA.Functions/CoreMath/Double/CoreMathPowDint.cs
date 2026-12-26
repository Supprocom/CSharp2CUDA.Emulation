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
// ported to C# from src/binary64/pow/dint.h at commit 441f0ee.
// ported to C# from src/binary64/pow/pow.h at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// The second phase of CORE-MATH's pow, in 128-bit precision.
internal static partial class CoreMathPowDint
{
    // UGG override: UGG7001
    // Why: these are the reduction bounds and table offsets of CORE-MATH's pow; with other values, its tables have no entry.
    private const ulong SqrtTwoHigh = 0xb504f333f9de6484ul; // sqrt(2), the upper bits of the mantissa

    // UGG override: UGG7001
    // Why: these are the exponent bounds of CORE-MATH's pow; with other values, the result is no longer correctly rounded.
    private const int
        HighSteps = 4, // the steps of the logarithm's polynomial that the high halves are enough for
        LargeExponent = 10, // from 2^10 on, the exponential over- or underflows
        LargestExponent = 1023, // the largest exponent of a finite double
        OverflowExponent = 1024, // 2^1024, which still rounds to a finite double when the mantissa is below 1
        SubnormalExponent = -1022, // results with a smaller exponent are subnormal
        DeepSubnormalShift = 64, // a shift that leaves no mantissa bit
        ExponentFieldMask = 0x7ff; // the eleven exponent bits

    // log x for x > 0.
    internal static PowDint Log(PowDint x)
    {
        long e = x.Exponent;
        int i;
        if (x.High > SqrtTwoHigh)
        {
            e++;
            i = (int)(x.High >> (63 + 1 - 7));
        }
        else
        {
            i = (int)(x.High >> (63 - 7));
        }
        x = x with { Exponent = x.Exponent - e };
        PowDint z = PowDint.MultiplyHigh(x, PowDint.Read(Inverse1, i - 90));
        int j = (int)(z.High >> (int)(63 - 13 - z.Exponent));
        z = PowDint.MultiplyHigh(z, PowDint.Read(Inverse2, j - 8128));
        z = PowDint.Add(MinusOne, z);
        PowDint r = PowDint.Multiply(Ln2, e);
        PowDint p = LogPolynomial(z);
        p = PowDint.Add(PowDint.Read(LogInverse2, j - 8128), p);
        p = PowDint.Add(PowDint.Read(LogInverse1, i - 90), p);
        return PowDint.Add(p, r);
    }

    private static PowDint MinusOne => new((UInt128)1 << 127, 0, 1);

    private static PowDint Ln2 => new(new UInt128(0xb17217f7d1cf79abul, 0xc9e3b39803f2f6aful), -1, 0);

    private static PowDint InverseLn2 => new(new UInt128(0xb8aa3b295c17f0bcul, 0), 12, 0);

    private static PowDint LogPolynomial(in PowDint z)
    {
        PowDint r = PowDint.MultiplyHigh(z, PowDint.Read(LogCoefficients, 0));
        for (int k = 1; k < HighSteps; k++)
            r = PowDint.MultiplyHigh(z, PowDint.AddHigh(PowDint.Read(LogCoefficients, k), r));
        r = PowDint.Add(PowDint.Read(LogCoefficients, HighSteps), r);
        r = PowDint.MultiplyByHigh(r, z);
        for (int k = HighSteps + 1; k < LogCoefficients.Length / 4; k++)
            r = PowDint.MultiplyByHigh(PowDint.Add(PowDint.Read(LogCoefficients, k), r), z);
        return r;
    }

    private static PowDint ExpPolynomial(in PowDint y)
    {
        PowDint r = PowDint.MultiplyHigh(y, PowDint.Read(ExpCoefficients, 0));
        r = PowDint.AddHigh(PowDint.Read(ExpCoefficients, 1), r);
        r = PowDint.MultiplyHigh(y, r);
        r = PowDint.AddHigh(PowDint.Read(ExpCoefficients, 2), r);
        r = PowDint.MultiplyHigh(y, r);
        r = PowDint.Add(PowDint.Read(ExpCoefficients, 3), r);
        for (int k = 4; k < ExpCoefficients.Length / 4; k++)
            r = PowDint.Add(PowDint.Read(ExpCoefficients, k), PowDint.Multiply(y, r));
        return r;
    }

    // The integer part toward zero.
    private static long ToInteger(in PowDint a)
    {
        if (a.Exponent < 0)
            return 0;
        long r = (long)(a.High >> (int)(63 - a.Exponent));
        return a.Sign != 0 ? -r : r;
    }

    // e^x.
    internal static PowDint Exp(in PowDint x)
    {
        if (x.Exponent >= LargeExponent)
            return x with { Exponent = x.Sign != 0 ? -1076 : 1025, Sign = 0 };
        long k = ToInteger(PowDint.MultiplyHigh(x, InverseLn2));
        PowDint kLn2 = PowDint.Multiply(Ln2, k);
        kLn2 = kLn2 with { Exponent = kLn2.Exponent - 12, Sign = kLn2.Sign ^ 1 };
        PowDint y = PowDint.Add(x, kLn2);
        long m = k >> 12;
        int i2 = (int)((k >> 6) & 0x3f);
        int i1 = (int)(k & 0x3f);
        PowDint r = ExpPolynomial(y);
        r = PowDint.Multiply(PowDint.Read(Powers1, i2), r);
        r = PowDint.Multiply(PowDint.Read(Powers2, i1), r);
        return r with { Exponent = r.Exponent + m };
    }

    private static double Subnormal(in PowDint a)
    {
        ulong ex = (ulong)-(1011 + a.Exponent);
        ulong sign = a.Sign << 63;
        if (ex >= DeepSubnormalShift)
        {
            ulong roundBit = a.High >> 63;
            ulong sticky = (a.High << 1) | a.Low;
            double tiny = (ex > DeepSubnormalShift || roundBit == 0 || sticky == 0) ? 0.0 : double.Epsilon;
            return a.Sign != 0 ? -tiny : tiny;
        }
        ulong hi = a.High >> (int)ex;
        ulong rb = (a.High >> (int)(ex - 1)) & 0x1;
        ulong sb = (a.High << (int)(65 - ex)) != 0 || a.Low != 0 ? 1UL : 0UL;
        hi += sb != 0 ? rb : hi & rb;
        return B64.Value(hi | sign);
    }

    // Rounded to nearest, ties to even.
    internal static double ToDouble(in PowDint a)
    {
        if (a.Exponent < SubnormalExponent)
            return Subnormal(a);
        double r = B64.Value((a.High >> 11) | (0x3fful << 52) | (a.Sign << 63));
        double rd = 0.0;
        if (((a.High >> 10) & 0x1) != 0)
            rd += 1.1102230246251565e-16;
        if ((a.High & 0x3ff) != 0 || a.Low != 0)
            rd += 5.551115123125783e-17;
        if (a.Sign != 0)
            rd = -rd;
        r += rd;
        if (a.Exponent > LargestExponent)
        {
            if (a.Exponent == OverflowExponent)
                return r * 2.0 * 8.98846567431158e+307;
            return double.PositiveInfinity;
        }
        return r * B64.Value((ulong)((a.Exponent + 1023) & ExponentFieldMask) << 52);
    }
}
