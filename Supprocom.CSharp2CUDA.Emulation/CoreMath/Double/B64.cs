/* Correctly rounded exponential function for binary64 values.

Copyright (c) 2022-2026 Alexei Sibidanov <sibid@uvic.ca>.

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
// ported to C# from src/binary64/exp/exp.c at commit 441f0ee.
// ported to C# from src/binary64/asinh/asinh.c at commit 441f0ee.

using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

/// <summary>A binary64 value and its bits, CORE-MATH's b64u64_u.</summary>
[StructLayout(LayoutKind.Explicit)]
internal struct B64
{
    [FieldOffset(0)]
    public double f;

    [FieldOffset(0)]
    public ulong u;

    /// <summary>x rounded to the nearest integer, ties to even.</summary>
    public static double RoundEven(double x) => Math.Round(x, MidpointRounding.ToEven);

    /// <summary>x with i added to its exponent field.</summary>
    public static double Ldexp(double x, long i) => BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(x) + (i << 52));

    /// <summary>x with sign and exponent cleared, which is the subnormal (or zero) with its fraction.</summary>
    public static double ToDenormal(double x) => BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(x) & (long)(~0UL >> 12));

    /// <summary>The result of an exponential whose argument is NaN or so large that nothing has to be computed.</summary>
    public static double ExponentialOutOfRange(double x)
    {
        if (double.IsNaN(x))
            return x + x;
        return x < 0.0 ? 0.0 : double.PositiveInfinity;
    }

    /// <summary>The bits of x.</summary>
    public static ulong Bits(double x) => BitConverter.DoubleToUInt64Bits(x);

    /// <summary>The value with these bits.</summary>
    public static double Value(ulong bits) => BitConverter.UInt64BitsToDouble(bits);

    /// <summary>One step from low0 toward the side error lies on, when low0 is a power of two (CORE-MATH's tie breaking).</summary>
    public static double NudgePowerOfTwo(double low0, double error)
    {
        ulong t = Bits(low0);
        if ((t & (~0UL >> 12)) != 0)
            return low0;
        return Value(((Bits(error) ^ t) >> 63) != 0 ? t - 1 : t + 1);
    }

    /// <summary>Looks x up in rows of (argument, high, low), sorted by argument.</summary>
    public static bool TryFind(ReadOnlySpan<double> rows, double x, out double high, out double low)
    {
        int a = 0, b = (rows.Length / 3) - 1;
        while (a <= b)
        {
            int m = (a + b) / 2;
            double key = rows[3 * m];
            if (key < x)
            {
                a = m + 1;
            }
            else if (key == x)
            {
                high = rows[(3 * m) + 1];
                low = rows[(3 * m) + 2];
                return true;
            }
            else
            {
                b = m - 1;
            }
        }
        high = 0;
        low = 0;
        return false;
    }
}
