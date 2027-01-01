/* Correctly-rounded inverse hyperbolic sine function for binary64.

Copyright (c) 2023-2025 Alexei Sibidanov <sibid@uvic.ca>.

Copyright (c) 2023 Alexei Sibidanov.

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
// ported to C# from src/binary64/asinh/asinh.c at commit 441f0ee.
// ported to C# from src/binary64/acosh/acosh.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// The tables and their index that the first passes of CORE-MATH's asinh, acosh, atanh and log2 share.
internal static partial class CoreMathTableLog
{
    // The index into the fast path's tables for the mantissa bits: high 5 bits i1, low 5 bits i2.
    internal static void Index(ulong fraction, out int i1, out int i2)
    {
        ulong i = fraction >> (52 - 5);
        long d = (long)(fraction & (~0UL >> 17));
        ulong j = (fraction + ((ulong)B[2 * (int)i] << 33) + (ulong)(B[(2 * (int)i) + 1] * (d >> 16))) >> (52 - 10);
        i1 = (int)(j >> 5);
        i2 = (int)(j & 0x1f);
    }
}
