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
// ported to C# from src/binary64/exp2/exp2.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

internal static partial class CoreMathExp2
{
    // UGG override: UGG7001
    // Why: these are the interval ends, case bounds and step counts of CORE-MATH's exp2; with other values, the result is no longer correctly rounded.
    private const ulong
        LargeInputBits = 0x8120000000000000ul, // 1024 without the sign bit, shifted left by one
        UnderflowBits = 0xc090cc0000000000ul, // -1075: at or below it 2^x rounds to 0
        TinyInputBits = 0x792e2a8eca5705fcul, // 8.0e-17 shifted left by one: up to it 2^x rounds to 1
        NormalResultBits = 0xc08ff00000000000ul, // -1022: up to it 2^x is a normal number
        AmbiguousTailUlps = 2; // a low part this close to a rounding boundary needs the table of exceptions

    // UGG override: UGG7001
    // Why: these are the interval ends, case bounds and step counts of CORE-MATH's exp2; with other values, the result is no longer correctly rounded.
    private const int
        LastNeighbour = 1; // the table result is one ulp below, at, or one above the computed one

    // UGG override: UGG7001
    // Why: these are the interval ends, case bounds and step counts of CORE-MATH's exp2; with other values, the result is no longer correctly rounded.
    private const double
        FastPathError = 2.1556988507621944e-19, // the error bound of the fast path
        LowestRoundingToX = -8.008566259537294e-17, // from here to the next constant 2^x rounds like 1 + x/2
        HighestRoundingToX = 1.6017132519074586e-16; // see above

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
                if (ub != fh) return Exp2Accurate(x);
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
                if (ub != fh) return Exp2Accurate(x);
            }
            fh = B64.ToDenormal(fh);
        }
        return fh;
    }

    private static double Exp2Accurate(double x)
    {
        B64 ix = new() { f = x };
        double sx = 4096.0 * x, fx = B64.RoundEven(sx), z = sx - fx;
        long k = (long)fx, ie = k >> 12;
        int i1 = (int)(k & 0x3f), i0 = (int)((k >> 6) & 0x3f);
        double t0h = T0[(2 * i0) + 1], t0l = T0[2 * i0];
        double t1h = T1[(2 * i1) + 1], t1l = T1[2 * i1];
        double tl, th = DoubleDouble.Multiply(t0h, t0l, t1h, t1l, out tl);

        double fl, fh = Polydd(z, AccurateCoefficients, out fl);
        fh = DoubleDouble.MultiplyDouble(z, fh, fl, out fl);
        if (ix.u <= NormalResultBits)
        { // x >= -1022
          // for LowestRoundingToX <= x <= HighestRoundingToX,
          // exp2(x) round to x to nearest
            if (LowestRoundingToX <= x && x <= HighestRoundingToX)
                return Math.FusedMultiplyAdd(x, 0.5, 1.0);
            else if ((k & 0xfff) == 0)
            { // 4096*x rounds to 4096*integer
                double e;
                fh = DoubleDouble.FastTwoSum(th, fh, out e);
                fl = DoubleDouble.FastTwoSum(e, fl, out e);
                ix.f = fl;
                if ((ix.u & (~(ulong)0 >> 12)) == 0)
                { // fl is a power of 2
                  // we assume fl is not be zero here
                    B64 v = new() { f = e };
                    long step = ((long)(ix.u ^ v.u) >> 63) * 2 + 1;
                    ix.u += (ulong)step;
                    fl = ix.f;
                }
            }
            else
            {
                fh = DoubleDouble.Multiply(fh, fl, th, tl, out fl);
                fh = DoubleDouble.FastSum(th, tl, fh, fl, out fl);
            }
            fh = DoubleDouble.FastTwoSum(fh, fl, out fl);
            ix.f = fl;
            ulong d = (ix.u + 2) & (~(ulong)0 >> 12);
            if (d <= AmbiguousTailUlps) fh = Exp2Database(x, fh);
            fh = B64.Ldexp(fh, ie);
        }
        else
        {
            ix.u = (ulong)(1 - ie) << 52;
            fh = DoubleDouble.Multiply(fh, fl, th, tl, out fl);
            fh = DoubleDouble.FastSum(th, tl, fh, fl, out fl);
            double e;
            fh = DoubleDouble.FastTwoSum(ix.f, fh, out e);
            fl += e;
            fh = B64.ToDenormal(fh + fl);
        }
        return fh;
    }

    private static double Exp2Database(double x, double f)
    {

        B64 ix = new() { f = x };
        int a = 0, b = Exceptions.Length - 1, m = (a + b) / 2;
        while (a <= b)
        {
            ulong t = BitConverter.DoubleToUInt64Bits(Exceptions[m]);
            if (t < ix.u)
                a = m + 1;
            else if (t == ix.u)
            {

                const ulong k = 8677191773140ul;
                ulong p = (ExceptionBits[m >> 5] >> ((m * 2) & 63)) & 3;
                B64 jf = new() { f = f }, dy = new() { u = (0x3c90 | ((k >> m) << 15)) << 48 };
                for (int i = -1; i <= LastNeighbour; i++)
                {
                    B64 y = new() { u = jf.u + (ulong)i };
                    if ((y.u & 3) == p) return y.f + dy.f;
                }
            }
            else
            {
                b = m - 1;
            }
            m = (a + b) / 2;
        }
        return f;
    }

    // The polynomial with double-double coefficients c, pairs of high and low part, at xh.
    private static double Polydd(double xh, ReadOnlySpan<double> c, out double l)
    {
        int i = (c.Length / 2) - 1;
        double ch = c[2 * i], cl = c[(2 * i) + 1];
        while (--i >= 0)
        {
            ch = DoubleDouble.MultiplyDouble(xh, ch, cl, out cl);
            double th = ch + c[2 * i], tl = (c[2 * i] - th) + ch;
            ch = th;
            cl += tl + c[(2 * i) + 1];
        }
        l = cl;
        return ch;
    }
}
