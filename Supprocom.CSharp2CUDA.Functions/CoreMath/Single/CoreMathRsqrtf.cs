/* Correctly-rounded reciprocal square root of binary32 value.

Copyright (c) 2022-2026 Alexei Sibidanov and Paul Zimmermann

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
// ported to C# from src/binary32/rsqrt/rsqrtf.c at commit 441f0ee
using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

internal static class CoreMathRsqrtf
{
    // UGG override: UGG7001
    // Why: these are thresholds and step constants of CORE-MATH's rsqrt; with other values, its result is no longer correctly rounded.
    private const uint
        InfinityBits = 0xffu << 23, // positive infinity; negative numbers are above it
        FirstHardCaseBits = 0x2f7e2au, // x = 4.36153e-39, an input the quotient misrounds
        SecondHardCaseFraction = 0xbdf8a800u, // exponent and fraction bits of inputs the quotient misrounds
        ThirdHardCaseFraction = 0x55b7bd00u; // exponent and fraction bits of inputs the quotient misrounds

    internal static float Rsqrt(float x)
    {
        double xd = x;
        Bits32 ix = new() { Value = x };
        if (ix.Bits >= InfinityBits || ix.Bits == 0)
        {
            if ((ix.Bits << 1) == 0)
            {
                return 1.0f / x;
            }
            if ((ix.Bits >> 31) != 0)
            {
                ix.Bits &= ~0u >> 1;
                if (float.IsNaN(x)) return x + x;
                return float.NaN;
            }
            if ((ix.Bits << 9) == 0) return 0.0f;
            return x + x;
        }
        double c = 1.0, sq = Math.Sqrt(xd);
        uint m = ix.Bits << 8;
        if (ix.Bits == FirstHardCaseBits || m == SecondHardCaseFraction || m == ThirdHardCaseFraction)
        {
            c = 0.9999999999999998;
        }
        return (float)(sq * (c / xd));
    }
}
