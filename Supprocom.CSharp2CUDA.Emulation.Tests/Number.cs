using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>A finite number as Significand * 2^Exponent, with the sign kept apart so that -0 stays.</summary>
[StructLayout(LayoutKind.Auto)]
internal readonly record struct Number(bool Negative, BigInteger Significand, int Exponent)
{
    public BigInteger Signed => Negative ? -Significand : Significand;

    public static Number Of(double x)
    {
        var bits = BitConverter.DoubleToInt64Bits(x);
        var exponent = (int)((bits >>> 52) & 0x7FF);
        var mantissa = bits & 0xF_FFFF_FFFF_FFFF;
        return new(
            bits < 0,
            exponent == 0 ? mantissa : mantissa | (1L << 52),
            Math.Max(exponent, 1) - 1075);
    }
}
