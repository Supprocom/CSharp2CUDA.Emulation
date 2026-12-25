/* Correctly-rounded cubic root of binary64 value.

Copyright (c) 2021-2022 Alexei Sibidanov.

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
// ported to C# from src/binary64/cbrt/cbrt.c at commit 441f0ee.

using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

internal static partial class CoreMathCbrt
{
    // UGG override: UGG7001
    // Why: these are the case bounds of CORE-MATH's cbrt; with other values, the result is no longer correctly rounded.
    private const ulong
        SmallestNormalBits = 0x0010000000000000ul, // 2^-1022: smaller arguments are normalized first
        NotFiniteBits = 0x7ff0000000000000ul, // infinity: it and every NaN is at or above it
        ExactWindow = 1ul << 30; // a result this close to a short binary number may be exact

    // UGG override: UGG7001
    // Why: these are the error bounds and exceptional arguments of CORE-MATH's cbrt; with other values, the result is no longer correctly rounded.
    private const double
        HalfUlp = 1.1102230246251565e-16, // a correction of this size is the middle between two results
        FirstTieBound = 2.6469779601696886e-23, // the error bound of the first iteration
        SecondTieBound = 3.1554436208840472e-30, // the error bound of the second iteration
        FirstHardArgument = 3.2146036897957497, // 3.21..: an argument the iterations round wrongly
        SecondHardArgument = 6.531417795099968, // 6.53..: the other one
        ExactBound = 8.673617379884035e-19; // the bound below which a rounded result is taken as exact

    /// <summary>The cube root of x, correctly rounded.</summary>
    internal static double Cbrt(double x)
    {
        ulong hx = BitConverter.DoubleToUInt64Bits(x), magnitude = hx & (~0UL >> 1), mant = hx & (~0UL >> 12), sign = hx >> 63;
        // zero, infinity and NaN return themselves
        if (magnitude == 0 || magnitude >= NotFiniteBits)
            return x + x;
        int e = (int)(magnitude >> 52);
        if (magnitude < SmallestNormalBits)
        {
            int nz = BitOperations.LeadingZeroCount(magnitude) - 11; // subnormal
            mant <<= nz;
            mant &= ~0UL >> 12;
            e -= nz - 1;
        }
        e += 3072;
        ulong reduced = mant | (0x3fful << 52);
        int et = e / 3, it = e % 3;
        // 2^it*x
        double zz = BitConverter.UInt64BitsToDouble((reduced + ((ulong)it << 52)) | (sign << 63));
        double y1 = Root(BitConverter.UInt64BitsToDouble(reduced), zz, it, sign, out double dy);
        ulong bits = BitConverter.DoubleToUInt64Bits(y1) + ((ulong)(et - 342 - 1023) << 52);
        return RoundExact(bits, y1, dy, zz);
    }

    // The cube root of zz, with what it lost by rounding in dy.
    private static double Root(double z, double zz, int it, ulong sign, out double dy)
    {
        double r = 1 / z, rr = r * Scale(it, sign), z2 = z * z;
        double c0 = 0.5528234184016472 + z * 0.5871142918266982, c2 = -0.16296967194987905 + z * 0.02310496411078147;
        double y = c0 + z2 * c2, y2 = y * y;
        double h = y2 * (y * r) - 1;
        // newton step
        y -= (h * y) * (0.3333333333333333 - 0.2222222222222222 * h);
        // rescale
        y *= BitConverter.UInt64BitsToDouble(BitConverter.DoubleToUInt64Bits(Escale[it]) | (sign << 63));
        double y1 = Correct(y, zz, rr, out dy);
        double ady = Math.Abs(dy);
        // maybe y1 is exactly representable or near a midpoint
        if (Math.Abs(ady - HalfUlp) < FirstTieBound || Math.Abs(ady - (2.220446049250313e-16 + HalfUlp)) < FirstTieBound)
        {
            y1 = Correct(y1, zz, rr, out dy);
            ady = Math.Abs(dy);
            if (Math.Abs(ady - HalfUlp) < SecondTieBound || Math.Abs(ady - (2.220446049250313e-16 + HalfUlp)) < SecondTieBound)
            {
                double azz = Math.Abs(zz);
                if (azz == FirstHardArgument) // ~ 1.4758508835342132
                    y1 = Math.CopySign(1.4758508835342132, zz);
                if (azz == SecondHardArgument) // ~ 1.86925759992312
                    y1 = Math.CopySign(1.86925759992312, zz);
            }
        }
        return y1;
    }

    // One Newton step on y in double-double arithmetic.
    private static double Correct(double y, double zz, double rr, out double dy)
    {
        double y2 = y * y, y2l = Math.FusedMultiplyAdd(y, y, -y2);
        double y3 = y2 * y, y3l = Math.FusedMultiplyAdd(y, y2, -y3) + y * y2l;
        double h = ((y3 - zz) + y3l) * rr;
        double step = h * (y * 0.3333333333333333);
        double y1 = y - step;
        dy = (y - y1) - step;
        return y1;
    }

    private static double RoundExact(ulong bits, double y1, double dy, double zz)
    {
        long m0 = (long)(bits << 30), m1 = m0 >> 63;
        if ((ulong)(m0 ^ m1) <= ExactWindow)
        {
            double rounded = BitConverter.UInt64BitsToDouble((BitConverter.DoubleToUInt64Bits(y1) + (1UL << 15)) & 0xffffffffffff0000ul);
            if (Math.Abs((rounded - y1) - dy) < ExactBound || Math.Abs(zz) == 1.0)
                bits = (bits + (1UL << 15)) & 0xffffffffffff0000ul;
        }
        return BitConverter.UInt64BitsToDouble(bits);
    }

    // 2^(it/3) for it = 0, 1, 2
    private static ReadOnlySpan<double> Escale => [1.0, 1.2599210498948732, 1.5874010519681996];

    // 1, -1, 1/2, -1/2, 1/4, -1/4 for it and the sign
    private static double Scale(int it, ulong sign)
    {
        double scale = 1.0 / (1 << it);
        return sign == 0 ? scale : -scale;
    }
}
