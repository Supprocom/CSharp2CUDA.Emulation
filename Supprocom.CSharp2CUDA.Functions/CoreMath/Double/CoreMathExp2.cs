/* Correctly rounded exp2 function for binary64 values.

Copyright (c) 2023-2026 Alexei Sibidanov <sibid@uvic.ca>.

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
// ported to C# from src/binary64/exp2/exp2.c at commit 441f0ee: the first pass. What it can't decide goes to
// SecondPass and ThirdPass, which are ours.

using static Supprocom.CSharp2CUDA.Functions.CoreMath.Double.CoreMathHyperbolic;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathExp2
{
    // UGG override: UGG7001
    // Why: these are the interval ends, case bounds and step counts of CORE-MATH's exp2; with other values, the result is no longer correctly rounded.
    private const ulong
        LargeInputBits = 0x8120000000000000ul, // 1024 without the sign bit, shifted left by one
        UnderflowBits = 0xc090cc0000000000ul, // -1075: at or below it 2^x rounds to 0
        TinyInputBits = 0x792e2a8eca5705fcul, // 8.0e-17 shifted left by one: up to it 2^x rounds to 1
        NormalResultBits = 0xc08ff00000000000ul; // -1022: up to it 2^x is a normal number

    // UGG override: UGG7001
    // Why: these are the interval ends, case bounds and step counts of CORE-MATH's exp2; with other values, the result is no longer correctly rounded.
    private const double
        FastPathError = 2.1556988507621944e-19; // the error bound of the fast path

    /// <summary>2 raised to x, correctly rounded.</summary>
    internal static double Exp2(double x)
    {
        B64 ix = new() { f = x };
        ulong ax = ix.u << 1;
        if (ax == 0) return 1.0;
        // Above 1024 in size (also NaN and infinity), and below -1075 when negative, the result needs no computation.
        if (ax >= LargeInputBits && ((ix.u >> 63) == 0 || ix.u >= UnderflowBits))
            return B64.ExponentialOutOfRange(x);

        // for |x| <= 8.008566259537294e-17, 2^x rounds to 1 to nearest
        // this avoids a spurious underflow in z*z below
        if (ax <= TinyInputBits)
            return 1.0 + Math.CopySign(5.551115123125783e-17, x);

        ulong m = ix.u << 12, ex = (ax >> 53) - 0x3ff, frac = ex >> 63 | m << (int)(ex & 63);
        double sx = 4096.0 * x, fx = B64.RoundEven(sx), z = sx - fx, z2 = z * z;
        long k = (long)fx, ie = k >> 12;
        int i1 = (int)(k & 0x3f), i0 = (int)((k >> 6) & 0x3f);
        double t0h = T0[(2 * i0) + 1], t0l = T0[2 * i0];
        double t1h = T1[(2 * i1) + 1], t1l = T1[2 * i1];
        double tl, th = DoubleDouble.Multiply(t0h, t0l, t1h, t1l, out tl);

        double tz = th * z, fh = th, fl = tz * ((FastCoefficients[0] + z * FastCoefficients[1]) + z2 * (FastCoefficients[2] + z * FastCoefficients[3])) + tl;
        // fails with FastPathError = 1.8931186371133613e-19 and x=-127.01354979978102 (rndz,no fma)
        if (ix.u <= NormalResultBits)
        { // x >= -1022
          // warning: on 32-bit machines, frac does not work
          // since only the low 32 bits of frac are taken into account
            if (frac != 0)
            {
                double ub = fh + (fl + FastPathError); fh += fl - FastPathError;
                if (ub != fh) return Undecided(x);
            }
            fh = B64.Ldexp(fh, ie);
        }
        else
        { // subnormal case
            ix.u = (ulong)(1 - ie) << 52;
            double e;
            fh = DoubleDouble.FastTwoSum(ix.f, fh, out e);
            fl += e;
            if (frac != 0)
            {
                double ub = fh + (fl + FastPathError); fh += fl - FastPathError;
                if (ub != fh) return Undecided(x);
            }
            fh = B64.ToDenormal(fh);
        }
        return fh;
    }

    private static double Undecided(double x) =>
        SecondPass.Decide(
            SecondPass.Exp(Dint64.Multiply(Dint64.FromDouble(x), SecondPass.Ln2)),
            Float128Transcendental.Exp2, x);
}
