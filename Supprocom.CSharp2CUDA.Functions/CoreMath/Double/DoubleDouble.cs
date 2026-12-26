/* Correctly-rounded sine function for binary64 value.

Copyright (c) 2026 Paul Zimmermann and Alexei Sibidanov

Copyright (c) 2023-2026 Alexei Sibidanov <sibid@uvic.ca>.

Copyright (c) 2022-2026 Alexei Sibidanov <sibid@uvic.ca>.

Copyright (c) 2024-2025 Alexei Sibidanov.

Copyright (c) 2024 Alexei Sibidanov <sibid@uvic.ca>.

Copyright (c) 2025 Alexei Sibidanov <sibid@uvic.ca>

Copyright (c) 2023-2025 Alexei Sibidanov <sibid@uvic.ca>.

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
// ported to C# from src/binary64/sin/sin.c at commit 441f0ee.
// ported to C# from src/binary64/sinpi/sinpi.c at commit 441f0ee.
// ported to C# from src/binary64/asin/asin.c at commit 441f0ee.
// ported to C# from src/binary64/acos/acos.c at commit 441f0ee.
// ported to C# from src/binary64/tgamma/tgamma.c at commit 441f0ee.
// ported to C# from src/binary64/lgamma/lgamma.c at commit 441f0ee.
// ported to C# from src/binary64/atanh/atanh.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// A value held as the unevaluated sum high + low of two doubles.
internal static class DoubleDouble
{
    // UGG override: UGG7001
    // Why: a coefficient is a high and a low part, and the sum over them steps by that width.
    private const int
        Pair = 2; // doubles per coefficient

    // Returns the rounded x + y and puts what the rounding lost into error.
    // |x| >= |y| or x = 0 is expected.
    internal static double FastTwoSum(double x, double y, out double error)
    {
        var s = x + y;
        var z = s - x;
        error = y - z;
        return s;
    }

    // (xh + xl) + (yh + yl), with |xh| >= |yh|.
    internal static double FastSum(double xh, double xl, double yh, double yl, out double low)
    {
        var sh = FastTwoSum(xh, yh, out var sl);
        low = (xl + yl) + sl;
        return sh;
    }

    // (xh + xl) * (ch + cl) without the product xl * cl.
    internal static double Multiply(double xh, double xl, double ch, double cl, out double low)
    {
        var product = xh * ch;
        low = (xh * cl + xl * ch) + Math.FusedMultiplyAdd(xh, ch, -product);
        return product;
    }

    // (xh + xl) + (ch + cl) for operands in either order of size.
    internal static double Add(double xh, double xl, double ch, double cl, out double low)
    {
        var s = xh + ch;
        var d = s - xh;
        low = ((ch - d) + (xh + (d - s))) + (xl + cl);
        return s;
    }

    // (xh + xl) * (ch + cl) without the product xl * cl, renormalized.
    internal static double MultiplyNormalized(double xh, double xl, double ch, double cl, out double low)
    {
        var ahlh = ch * xl;
        var alhh = cl * xh;
        var ahhh = ch * xh;
        var ahhl = Math.FusedMultiplyAdd(ch, xh, -ahhh);
        ahhl += alhh + ahlh;
        return FastTwoSum(ahhh, ahhl, out low);
    }

    // (xh + xl) * ch, renormalized.
    internal static double MultiplyByDouble(double xh, double xl, double ch, out double low)
    {
        var ahlh = ch * xl;
        var ahhh = ch * xh;
        var ahhl = Math.FusedMultiplyAdd(ch, xh, -ahhh);
        ahhl += ahlh;
        ch = ahhh + ahhl;
        low = (ahhh - ch) + ahhl;
        return ch;
    }

    // Horner's rule in x = xh + xl; coefficients holds (high, low) pairs from degree 0 up, and low
    // comes in as a correction added to the leading coefficient.
    internal static double Polynomial(double xh, double xl, ReadOnlySpan<double> coefficients, ref double low)
    {
        var i = coefficients.Length - Pair;
        var ch = coefficients[i] + low;
        var cl = ((coefficients[i] - ch) + low) + coefficients[i + 1];
        for (i -= Pair; i >= 0; i -= Pair)
        {
            ch = MultiplyNormalized(xh, xl, ch, cl, out cl);
            var th = ch + coefficients[i];
            var tl = (coefficients[i] - th) + ch;
            ch = th;
            cl += tl + coefficients[i + 1];
        }

        low = cl;
        return ch;
    }

    // a + b for operands in either order of size.
    internal static double TwoSum(double a, double b, out double error)
    {
        var s = a + b;
        var aPrime = s - b;
        var bPrime = s - aPrime;
        var deltaA = a - aPrime;
        var deltaB = b - bPrime;
        error = deltaA + deltaB;
        return s;
    }

    // Horner's rule in x = xh + xl with the cheaper sum; coefficients holds (high, low) pairs from
    // degree 0 up, and low comes in as a correction added to the leading coefficient.
    internal static double PolynomialFast(double xh, double xl, ReadOnlySpan<double> coefficients, ref double low)
    {
        var i = coefficients.Length - Pair;
        var ch = FastTwoSum(coefficients[i], low, out low);
        var cl = coefficients[i + 1] + low;
        for (i -= Pair; i >= 0; i -= Pair)
        {
            ch = Multiply(xh, xl, ch, cl, out cl);
            ch = FastSum(coefficients[i], coefficients[i + 1], ch, cl, out cl);
        }

        low = cl;
        return ch;
    }

    // FastTwoSum with the operands put in order of magnitude first.
    internal static double OrderedTwoSum(double x, double y, out double error) =>
        Math.Abs(x) > Math.Abs(y) ? FastTwoSum(x, y, out error) : FastTwoSum(y, x, out error);

    // (xh + xl) + (yh + yl) with the high parts in either order of size.
    internal static double OrderedSum(double xh, double xl, double yh, double yl, out double low)
    {
        var sh = OrderedTwoSum(xh, yh, out var sl);
        low = (xl + yl) + sl;
        return sh;
    }

    // (xh + xl) * (yh + yl) with all four products, renormalized.
    internal static double MultiplyFull(double xh, double xl, double yh, double yl, out double low)
    {
        var ch = xh * yh;
        var cl1 = Math.FusedMultiplyAdd(xh, yh, -ch);
        var tl0 = xl * yl;
        var tl1 = tl0 + xh * yl;
        var cl2 = tl1 + xl * yh;
        var cl3 = cl1 + cl2;
        return FastTwoSum(ch, cl3, out low);
    }

    // x * (ch + cl)
    internal static double MultiplyDouble(double x, double ch, double cl, out double low)
    {
        var product = ch * x;
        low = cl * x + Math.FusedMultiplyAdd(ch, x, -product);
        return product;
    }

    // Horner's rule in the double x with the cheaper sum; coefficients as in PolynomialFast.
    internal static double PolynomialByDouble(double x, ReadOnlySpan<double> coefficients, ref double low)
    {
        var i = coefficients.Length - Pair;
        var ch = FastTwoSum(coefficients[i], low, out var cl);
        cl += coefficients[i + 1];
        for (i -= Pair; i >= 0; i -= Pair)
        {
            ch = MultiplyDouble(x, ch, cl, out cl);
            ch = FastSum(coefficients[i], coefficients[i + 1], ch, cl, out cl);
        }

        low = cl;
        return ch;
    }

    // The same with the sum that takes its operands in either order of size.
    internal static double PolynomialByDoubleOrdered(double x, ReadOnlySpan<double> coefficients, ref double low)
    {
        var i = coefficients.Length - Pair;
        var ch = FastTwoSum(coefficients[i], low, out var cl);
        cl += coefficients[i + 1];
        for (i -= Pair; i >= 0; i -= Pair)
        {
            ch = MultiplyDouble(x, ch, cl, out cl);
            ch = OrderedSum(coefficients[i], coefficients[i + 1], ch, cl, out cl);
        }

        low = cl;
        return ch;
    }

    // Horner's rule in double over the high parts of (high, low) pairs.
    internal static double PolynomialOfHighParts(double x, ReadOnlySpan<double> coefficients)
    {
        var i = coefficients.Length - Pair;
        var ch = coefficients[i];
        for (i -= Pair; i >= 0; i -= Pair)
        {
            ch = coefficients[i] + x * ch;
        }

        return ch;
    }

    // The rounded x - y and what the rounding lost.
    internal static double FastTwoSubtract(double x, double y, out double error)
    {
        var s = x - y;
        var z = x - s;
        error = z - y;
        return s;
    }
}
