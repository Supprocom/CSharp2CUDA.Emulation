using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

internal static class ComplexDivision
{
    // At least 64 quotient bits (one ulong) keep ExactRounding's sticky bit strictly below the rounding bit of both float (24) and double (53).
    private const int TargetQuotientBits = sizeof(ulong) * 8;

    internal static float2 DivideSingle(float2 x, float2 y)
    {
        if (!TryDivideExact(x.x, x.y, y.x, y.y, out var real, out var imaginary))
        {
            var (re, im) = Fallback(x.x, x.y, y.x, y.y);
            return new float2 { x = re, y = im };
        }

        return new float2
        {
            x = real.ToSingle(ExactRounding.Mode.NearestEven),
            y = imaginary.ToSingle(ExactRounding.Mode.NearestEven),
        };
    }

    internal static double2 DivideDouble(double2 x, double2 y)
    {
        if (!TryDivideExact(x.x, x.y, y.x, y.y, out var real, out var imaginary))
        {
            var (re, im) = Fallback(x.x, x.y, y.x, y.y);
            return new double2 { x = re, y = im };
        }

        return new double2
        {
            x = real.ToDouble(ExactRounding.Mode.NearestEven),
            y = imaginary.ToDouble(ExactRounding.Mode.NearestEven),
        };
    }

    // The quotient (a + bi) / (c + di), ready to round; false for a non-finite operand or a zero divisor.
    private static bool TryDivideExact(double a, double b, double c, double d, out ExactValue real, out ExactValue imaginary)
    {
        if (!double.IsFinite(a) || !double.IsFinite(b) || !double.IsFinite(c) || !double.IsFinite(d)
            || (c == 0.0 && d == 0.0))
        {
            real = default;
            imaginary = default;
            return false;
        }

        var (_, denSig, denExp) = ExactSum.OfProducts(c, c, d, d);
        real = DivideComponent(ExactSum.OfProducts(a, c, b, d), denSig, denExp);
        imaginary = DivideComponent(ExactSum.OfProducts(b, c, -a, d), denSig, denExp);
        return true;
    }

    // Not promised: HIP's plain formula for non-finite inputs or a zero divisor.
    private static (T Real, T Imaginary) Fallback<T>(T a, T b, T c, T d)
        where T : struct, IBinaryFloatingPointIeee754<T>
    {
        var cSq = c * c;
        var dSq = d * d;
        var denom = cSq + dSq;
        var ac = a * c;
        var bd = b * d;
        var realNum = ac + bd;
        var real = realNum / denom;
        var bc = b * c;
        var ad = a * d;
        var imagNum = bc - ad;
        var imag = imagNum / denom;
        return (real, imag);
    }

    private static ExactValue DivideComponent(
        (bool Negative, BigInteger Magnitude, int Exponent) numerator, BigInteger denSig, int denExp)
    {
        var (numNeg, numAbs, numExp) = numerator;
        if (numAbs.IsZero)
        {
            return new(numNeg, UInt128.Zero, 0, false);
        }

        var shift = TargetQuotientBits - ((int)numAbs.GetBitLength() - (int)denSig.GetBitLength());
        var (quotient, remainder) = shift >= 0
            ? BigInteger.DivRem(numAbs << shift, denSig)
            : BigInteger.DivRem(numAbs, denSig << -shift);
        return new(numNeg, (UInt128)quotient, numExp - denExp - shift, !remainder.IsZero);
    }
}
