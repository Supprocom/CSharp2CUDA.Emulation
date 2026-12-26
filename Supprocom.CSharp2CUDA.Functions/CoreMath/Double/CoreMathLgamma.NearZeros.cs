/* Correctly-rounded natural logarithm of the gamma function for binary64 value.

Copyright (c) 2025 Alexei Sibidanov <sibid@uvic.ca>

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
// Ported to C# from src/binary64/lgamma/lgamma.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathLgamma
{
    // UGG override: UGG7001
    // Why: these are the sizes below which CORE-MATH's lgamma takes the series around each zero.
    private const double
        Limit1 = 0.0908203125, // result size
        Limit2 = 0.0679931640625, // result size
        Limit3 = 0.07354736328125, // result size
        Limit4 = 0.0604248046875, // result size
        Limit5 = 0.125, // result size
        Limit6 = 0.064453125, // result size
        Limit7 = 0.06640625, // result size
        Limit8 = 0.13427734375, // result size
        Limit9 = 0.13525390625, // result size
        Limit10 = 0.150390625, // result size
        Limit11 = 0.134918212890625, // result size
        Limit12 = 0.182952880859375, // result size
        Limit13 = 0.1829833984375, // result size
        Limit14 = 0.19970703125, // result size
        Limit15 = 0.19970703125, // result size
        Limit16 = 0.182952880859375, // result size
        Limit17 = 0.182952880859375; // result size

    // UGG override: UGG7001
    // Why: these are the ends of the intervals around the zeros, and the scales of their series.
    private const double
        At2_61 = -2.61, // interval end
        At2 = -2.0, // interval end
        At3 = -3.0, // interval end
        At3_5 = -3.5, // interval end
        At4 = -4.0, // interval end
        At4_5 = -4.5, // interval end
        At5 = -5.0, // interval end
        At5_5 = -5.5, // interval end
        At6 = -6.0, // interval end
        At6_5 = -6.5, // interval end
        At7 = -7.0, // interval end
        At7_5 = -7.5, // interval end
        At8 = -8.0, // interval end
        At8_5 = -8.5, // interval end
        At9 = -9.0, // interval end
        At9_5 = -9.5, // interval end
        At10 = -10.0, // interval end
        At10_5 = -10.5, // interval end
        Scale8 = 8.0, // scale
        Scale16 = 16.0, // scale
        Scale64 = 64.0, // scale
        Scale256 = 256.0, // scale
        Scale128 = 128.0, // scale
        Scale1024 = 1024.0, // scale
        Scale4096 = 4096.0, // scale
        Scale16384 = 16384.0, // scale
        Scale32768 = 32768.0, // scale
        Scale131072 = 131072.0, // scale
        Scale1048576 = 1048576.0, // scale
        Scale16777216 = 16777216.0; // scale

    // Numbers at the end of a series around a zero that are summed in double: six or seven terms.
    private const int High6 = 12, High7 = 14;

    private static void NearZeros(double sx, ref double fh, ref double fl)
    {
        var size = Math.Abs(fh);
        if (size < Limit1 && sx > At2_61 && sx < At2)
        {
            fh = Expand(sx, Root1, Series1, Scale8, High6, out fl);
        }
        else if (size < Limit2 && sx > At3 && sx < At2_61)
        {
            fh = Expand(sx, Root2, Series2, Scale16, High6, out fl);
        }
        else if (size < Limit3 && sx > At3_5 && sx < At3)
        {
            fh = Expand(sx, Root3, Series3, Scale64, High7, out fl);
        }
        else if (size < Limit4 && sx > At4 && sx < At3_5)
        {
            fh = Expand(sx, Root4, Series4, Scale256, High7, out fl);
        }
        else if (size < Limit5 && sx > At4_5 && sx < At4)
        {
            fh = Expand(sx, Root5, Series5, Scale128, High7, out fl);
        }
        else if (size < Limit6 && sx > At5 && sx < At4_5)
        {
            fh = Expand(sx, Root6, Series6, Scale1024, High7, out fl);
        }
        else if (size < Limit7 && sx > At5_5 && sx < At5)
        {
            fh = Expand(sx, Root7, Series7, Scale1024, High6, out fl);
        }
        else if (size < Limit8 && sx > At6 && sx < At5_5)
        {
            fh = Expand(sx, Root8, Series8, Scale4096, High6, out fl);
        }
        else if (size < Limit9 && sx > At6_5 && sx < At6)
        {
            fh = Expand(sx, Root9, Series9, Scale4096, High6, out fl);
        }
        else
        {
            FarZeros(sx, ref fh, ref fl);
        }
    }

    private static void FarZeros(double sx, ref double fh, ref double fl)
    {
        var size = Math.Abs(fh);
        if (size < Limit10 && sx > At7 && sx < At6_5)
        {
            fh = Expand(sx, Root10, Series10, Scale16384, High6, out fl);
        }
        else if (size < Limit11 && sx > At7_5 && sx < At7)
        {
            fh = Expand(sx, Root11, Series11, Scale32768, High6, out fl);
        }
        else if (size < Limit12 && sx > At8 && sx < At7_5)
        {
            fh = Expand(sx, Root12, Series12, Scale131072, High6, out fl);
        }
        else if (size < Limit13 && sx > At8_5 && sx < At8)
        {
            fh = Expand(sx, Root13, Series13, Scale131072, High6, out fl);
        }
        else if (size < Limit14 && sx > At9 && sx < At8_5)
        {
            fh = Expand(sx, Root14, Series14, Scale1048576, High6, out fl);
        }
        else if (size < Limit15 && sx > At9_5 && sx < At9)
        {
            fh = Expand(sx, Root15, Series15, Scale1048576, High6, out fl);
        }
        else if (size < Limit16 && sx > At10 && sx < At9_5)
        {
            fh = Expand(sx, Root16, Series16, Scale16777216, High6, out fl);
        }
        else if (size < Limit17 && sx > At10_5 && sx < At10)
        {
            fh = Expand(sx, Root17, Series17, Scale16777216, High6, out fl);
        }
    }

    // The series of ln|Gamma| around a zero: root holds it in three parts, series (high, low) pairs of
    // which the last highNumbers / 2 are summed in double.
    private static double Expand(
        double sx, ReadOnlySpan<double> root, ReadOnlySpan<double> series, double scale, int highNumbers, out double fl)
    {
        var zh = DoubleDouble.FastTwoSum(root[0] + sx, root[1], out var zl);
        zl += root[2];
        var sh = zh * scale;
        var sl = zl * scale;
        var split = series.Length - highNumbers;
        fl = sh * DoubleDouble.PolynomialOfHighParts(sh, series[split..]);
        var fh = DoubleDouble.PolynomialFast(sh, sl, series[..split], ref fl);
        return DoubleDouble.Multiply(zh, zl, fh, fl, out fl);
    }
}
