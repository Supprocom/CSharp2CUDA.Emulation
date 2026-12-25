/* Correctly-rounded true gamma function for binary64 value.

Copyright (c) 2024 Alexei Sibidanov <sibid@uvic.ca>.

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
// Ported to C# from src/binary64/tgamma/tgamma.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

// The logarithm of a positive normal double that tgamma and lgamma share.
internal static partial class CoreMathGammaLog
{
    // Returns the high part of ln x and puts the rest into low.
    internal static double Log(double x, out double low)
    {
        var bits = BitConverter.DoubleToUInt64Bits(x);
        var exponent = (double)((int)(bits >> 52) - 0x3ff);
        bits &= ~0UL >> 12;
        Split(bits, out var i1, out var i2);
        var t = BitConverter.UInt64BitsToDouble(bits | (0x3ffUL << 52));
        // r is close to 1/t, from two tables
        var r = R1[i1] * R2[i2];
        var o = r * t;
        var dxl = Math.FusedMultiplyAdd(r, t, -o);
        var dxh = o - 1;
        var c = Series;
        var dx = Math.FusedMultiplyAdd(r, t, -1);
        var dx2 = dx * dx;
        var f = dx2 * ((c[0] + dx * c[1]) + dx2 * (c[2] + dx * c[3]));
        var lt = (L1[2 * i1 + 1] + L2[2 * i2 + 1]) + exponent * 0.6931471805437468;
        var lh = lt + dxh;
        var ll = (lt - lh) + dxh;
        ll += ((L1[2 * i1] + L2[2 * i2]) + 1.619851018665656e-11 * exponent) + dxl;
        ll += f;
        low = ll;
        return lh;
    }

    // The indices into the two levels of tables for the mantissa bits of x.
    internal static void Split(ulong mantissa, out int i1, out int i2)
    {
        var i = (int)(mantissa >> (52 - 5));
        var d = (long)(mantissa & (~0UL >> 17));
        var j = unchecked(mantissa + ((ulong)B[2 * i] << 33) + (ulong)(B[2 * i + 1] * (d >> 16))) >> (52 - 10);
        i1 = (int)(j >> 5);
        i2 = (int)(j & 0x1f);
    }
}
