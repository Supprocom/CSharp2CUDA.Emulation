/* Correctly-rounded sine function for binary64 value.

Copyright (c) 2026 Paul Zimmermann and Alexei Sibidanov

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
// Ported to C# from src/binary64/sin/sin.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

// A value held as the unevaluated sum high + low of two doubles.
internal static class DoubleDouble
{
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
}
