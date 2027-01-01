/* Correctly rounded logarithm of binary64 values.

Copyright (c) 2022-2026 INRIA and CERN.
Authors: Paul Zimmermann and Tom Hubrecht.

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
// ported to C# from src/binary64/log/log.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathLog
{
    // UGG override: UGG7001
    // Why: these are the case bounds of CORE-MATH's log; with other values, the result is no longer correctly rounded.
    private const ulong
        NearOneLow = 0x3feff00000000000ul, // 1 - 2^-9: from here to the next constant a series in x - 1 is used
        NearOneHigh = 0x3ff0080000000000ul, // 1 + 2^-9
        SqrtTwoMantissa = 0x16a09e667f3bcdul; // sqrt(2) with the leading bit: larger mantissas are halved

    // UGG override: UGG7001
    // Why: these are the exponent cases of CORE-MATH's log; with other values, special and subnormal arguments give wrong results.
    private const int
        NotFiniteExponent = 0x400, // infinity, NaN and every negative number are at or above it
        NegativeNanExponent = 0xc00, // the exponent field of a negative NaN or -infinity
        SubnormalExponent = -0x3ff; // zero and the subnormal numbers

    // UGG override: UGG7001
    // Why: these are the error bounds and constants of CORE-MATH's log; with other values, the result is no longer correctly rounded.
    private const double
        ZeroLogArgument = 1.0, // the only argument whose logarithm is exact
        NearOneError = 7.877406409464993e-19, // the error bound of the series, times x - 1
        FastError = 2.898440866385809e-21, // the error bound of the fast path
        Ln2High = 0.6931471805598903, // ln 2, high bits
        Ln2Low = 5.497923018708371e-14; // the next bits of ln 2

    /// <summary>The natural logarithm of x, correctly rounded.</summary>
    internal static double Log(double x)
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
        if (NearOneLow <= u && u < NearOneHigh)
            return NearOne(x);
        u = (0x3fful << 52) | (u & (~0UL >> 12));
        double h = Fast(e, u, out double l);
        double left = h + (l - FastError), right = h + (l + FastError);
        return left == right ? left : Undecided(x);
    }

    // log x for a normal x away from 1, close to correctly rounded: the second pass's start value.
    internal static double Estimate(double x)
    {
        ulong bits = B64.Bits(x);
        double h = Fast((int)(bits >> 52) - 0x3ff, (0x3fful << 52) | (bits & (~0UL >> 12)), out double l);
        return h + l; // l holds the polynomial: without it, this is right to 17 bits only
    }

    // log of 2^e times the number with the bits v, in [1, 2)
    private static double Fast(int e, ulong v, out double l)
    {
        ulong m = (1UL << 52) | (v & (~0UL >> 12));
        int c = m >= SqrtTwoMantissa ? 1 : 0;
        e += c;
        int i = (int)(m >> (43 + c));
        double y = B64.Value(v - ((ulong)c << 52)); // halved when c is set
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
        return h;
    }

    private static double NearOne(double x)
    {
        if (x == ZeroLogArgument)
            return 0;
        double r = x - 1, r2 = r * r;
        double p6 = NearCoefficients[4] + r * NearCoefficients[5];
        double p4 = NearCoefficients[2] + r * NearCoefficients[3];
        double p2 = NearCoefficients[0] + r * NearCoefficients[1];
        p4 = p4 + r2 * p6;
        p2 = p2 + r2 * p4;
        double h = DoubleDouble.FastTwoSum(r, r2 * p2, out double l);
        double lb = h + (l - NearOneError * r), ub = h + (l + NearOneError * r);
        return lb == ub ? lb : Undecided(x);
    }

    private static double Undecided(double x) =>
        SecondPass.Decide(SecondPass.Log(Dint64.FromDouble(x)), Float128Transcendental.Log, x);
}
