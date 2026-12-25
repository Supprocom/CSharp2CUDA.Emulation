using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>An exact operand of a sum: a number in BigInteger, or an infinity or a NaN kept as it is.</summary>
[StructLayout(LayoutKind.Auto)]
internal readonly record struct Exact(
    bool Negative, BigInteger Significand, int Exponent, bool Finite = true, double Special = 0)
{
    public BigInteger Signed => Negative ? -Significand : Significand;

    public static Exact Of(double x)
    {
        if (!double.IsFinite(x))
        {
            return new(false, default, 0, false, x);
        }

        var number = Number.Of(x);
        return new(number.Negative, number.Significand, number.Exponent, true, x);
    }
}
