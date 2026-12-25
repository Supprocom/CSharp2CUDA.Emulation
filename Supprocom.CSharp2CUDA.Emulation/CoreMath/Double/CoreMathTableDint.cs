/* Correctly rounded logarithm of binary64 values.

Copyright (c) 2022-2026 INRIA and CERN.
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
// ported to C# from src/binary64/log/log.c at commit 441f0ee.
// ported to C# from src/binary64/log/dint.h at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

// The accurate logarithm in 128-bit precision that CORE-MATH's log and log10 share.
internal static partial class CoreMathTableDint
{
    // UGG override: UGG7001
    // Why: this is where CORE-MATH's accurate logarithm halves the mantissa; with another value, its table has no entry.
    private const ulong SqrtTwoMantissa = 0xb504f333f9de6484ul; // sqrt(2), the upper bits of the mantissa

    // log x for x > 0.
    internal static Dint64 Log(Dint64 x)
    {
        long e = x.Exponent;
        ulong high = (ulong)(x.Mantissa >> 64);
        int i = (int)(high >> 55);
        if (high > SqrtTwoMantissa)
        {
            e++;
            i >>= 1;
        }
        x = x with { Exponent = x.Exponent - e };
        Dint64 z = Dint64.Multiply(x, Dint64.Read(Reciprocals, i - 128));
        z = Dint64.Add(MinusOne, z);
        Dint64 r = Dint64.Multiply(e, Ln2);
        Dint64 p = Dint64.Multiply(z, Dint64.Read(Coefficients, 0));
        for (int k = 1; k < Coefficients.Length / 4; k++)
            p = Dint64.Multiply(z, Dint64.Add(Dint64.Read(Coefficients, k), p));
        p = Dint64.Add(Dint64.Read(Logarithms, i - 128), p);
        return Dint64.Add(p, r);
    }

    private static Dint64 MinusOne => new((UInt128)1 << 127, 0, 1);

    private static Dint64 Ln2 => new(new UInt128(0xb17217f7d1cf79abul, 0xc9e3b39803f2f6aful), -1, 0);
}
