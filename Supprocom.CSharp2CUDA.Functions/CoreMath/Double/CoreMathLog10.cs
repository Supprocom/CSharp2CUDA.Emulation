/* Correctly rounded base-10 logarithm of binary64 values.

Copyright (c) 2022-2025 INRIA and CERN.
Authors: Paul Zimmermann and Tom Hubrecht.

Copyright (c) 2022 CERN.
Author: Tom Hubrecht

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
// ported to C# from src/binary64/log10/log10.c at commit 441f0ee.
// ported to C# from src/binary64/log10/dint.h at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathLog10
{
    // UGG override: UGG7001
    // Why: this is the mantissa CORE-MATH's log10 halves from; with another value, the result is no longer correctly rounded.
    private const ulong SqrtTwoFraction = 0x6a09e667f3bcdul; // the fraction bits of sqrt(2)

    // UGG override: UGG7001
    // Why: these are the exponent cases of CORE-MATH's log10; with other values, special and subnormal arguments give wrong results.
    private const int
        NotFiniteExponent = 0x400, // infinity, NaN and every negative number are at or above it
        NegativeNanExponent = 0xc00, // the exponent field of a negative NaN or -infinity
        SubnormalExponent = -0x3ff; // zero and the subnormal numbers

    // UGG override: UGG7001
    // Why: these are the error bound and constants of CORE-MATH's log10; with other values, the result is no longer correctly rounded.
    private const double
        FastError = 1.7205356741102976e-21, // the error bound of the fast path
        Ln2High = 0.6931471805598903, // ln 2, high bits
        Ln2Low = 5.497923018708371e-14, // the next bits of ln 2
        InverseLn10High = 0.4342944819032518, // 1/ln 10, high bits
        InverseLn10Low = 1.098319650216765e-17; // the next bits of 1/ln 10

    /// <summary>The base 10 logarithm of x, correctly rounded.</summary>
    internal static double Log10(double x)
    {
        ulong u = B64.Bits(x);
        int e = (int)(u >> 52) - 0x3ff;
        if (e >= NotFiniteExponent || e == SubnormalExponent)
        {
            if (e == NotFiniteExponent || (e == NegativeNanExponent && x != double.NegativeInfinity))
                return x + x; // nan or +inf
            if (x <= 0.0)
                return x < 0 ? double.NaN : double.NegativeInfinity;
            u = B64.Bits(x * 4503599627370496.0); // subnormal
            e = (int)(u >> 52) - 0x3ff - 52;
        }
        // exact powers of ten, found from the exponent
        int n = (int)((0x267cfa2u * ((uint)e + 1u)) >> 27);
        if (u == B64.Bits(PowersOfTen[n]))
            return n;
        double h = Fast(e, u, out double l);
        double left = h + (l - FastError), right = h + (l + FastError);
        return left == right ? left : Accurate(x);
    }

    private static double Fast(int e, ulong v, out double l)
    {
        ulong m = v & (~0UL >> 12);
        int c = m >= SqrtTwoFraction ? 1 : 0;
        v = ((0x3fful - (ulong)c) << 52) + m;
        e += c;
        double y = B64.Value(v);
        int i = (int)(((1UL << 52) + m) >> (43 + c));
        double r = Reciprocals[i - 362];
        double l1 = Logarithms[2 * (i - 362)];
        double l2 = Logarithms[(2 * (i - 362)) + 1];
        double z = Math.FusedMultiplyAdd(r, y, -1.0);
        double z2 = z * z;
        double p45 = Math.FusedMultiplyAdd(FastCoefficients[5], z, FastCoefficients[4]);
        double p23 = Math.FusedMultiplyAdd(FastCoefficients[3], z, FastCoefficients[2]);
        double ph = Math.FusedMultiplyAdd(p45, z2, p23);
        ph = Math.FusedMultiplyAdd(ph, z, FastCoefficients[1]);
        ph *= z2;
        double ee = e;
        double h = DoubleDouble.FastTwoSum(Math.FusedMultiplyAdd(ee, Ln2High, l1), z, out l);
        l = ph + (l + l2);
        l = Math.FusedMultiplyAdd(ee, Ln2Low, l);
        // times 1/ln 10
        double high = h * InverseLn10High;
        double s = Math.FusedMultiplyAdd(h, InverseLn10High, -high);
        double t = Math.FusedMultiplyAdd(l, InverseLn10High, s);
        l = Math.FusedMultiplyAdd(h, InverseLn10Low, t);
        return high;
    }

    private static double Accurate(double x)
    {
        Dint64 y = CoreMathTableDint.Log(Dint64.FromDouble(x));
        var inverseLn10 = new Dint64(new UInt128(0xde5bd8a937287195ul, 0x355baaafad33dc32ul), -2, 0);
        return Dint64.Multiply(inverseLn10, y).ToDouble();
    }
}
