using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

internal static class ComplexDivision
{
    // At least 64 quotient bits (one ulong) keep ExactRounding's sticky bit strictly below the rounding bit of both float (24) and double (53).
    private const int TargetQuotientBits = sizeof(ulong) * 8;

    internal static float2 DivideSingle(float2 x, float2 y)
    {
        if (!float.IsFinite(x.x) || !float.IsFinite(x.y) || !float.IsFinite(y.x) || !float.IsFinite(y.y)
            || (y.x == 0f && y.y == 0f))
        {
            return FallbackSingle(x, y);
        }

        var (_, denSig, denExp) = ExactSum.OfProducts(y.x, y.x, y.y, y.y);
        var (reNeg, reSig, reExp, reSticky) = DivideComponent(ExactSum.OfProducts(x.x, y.x, x.y, y.y), denSig, denExp);
        var (imNeg, imSig, imExp, imSticky) = DivideComponent(ExactSum.OfProducts(x.y, y.x, -x.x, y.y), denSig, denExp);
        return new float2
        {
            x = ExactRounding.ToSingle(reNeg, reSig, reExp, reSticky, ExactRounding.Mode.NearestEven),
            y = ExactRounding.ToSingle(imNeg, imSig, imExp, imSticky, ExactRounding.Mode.NearestEven),
        };
    }

    internal static double2 DivideDouble(double2 x, double2 y)
    {
        if (!double.IsFinite(x.x) || !double.IsFinite(x.y) || !double.IsFinite(y.x) || !double.IsFinite(y.y)
            || (y.x == 0.0 && y.y == 0.0))
        {
            return FallbackDouble(x, y);
        }

        var (_, denSig, denExp) = ExactSum.OfProducts(y.x, y.x, y.y, y.y);
        var (reNeg, reSig, reExp, reSticky) = DivideComponent(ExactSum.OfProducts(x.x, y.x, x.y, y.y), denSig, denExp);
        var (imNeg, imSig, imExp, imSticky) = DivideComponent(ExactSum.OfProducts(x.y, y.x, -x.x, y.y), denSig, denExp);
        return new double2
        {
            x = ExactRounding.ToDouble(reNeg, reSig, reExp, reSticky, ExactRounding.Mode.NearestEven),
            y = ExactRounding.ToDouble(imNeg, imSig, imExp, imSticky, ExactRounding.Mode.NearestEven),
        };
    }

    // Not promised: HIP's plain formula for non-finite inputs or a zero divisor.
    private static float2 FallbackSingle(float2 x, float2 y)
    {
        var yxSq = y.x * y.x;
        var yySq = y.y * y.y;
        var denom = yxSq + yySq;
        var ac = x.x * y.x;
        var bd = x.y * y.y;
        var realNum = ac + bd;
        var real = realNum / denom;
        var bc = x.y * y.x;
        var ad = x.x * y.y;
        var imagNum = bc - ad;
        var imag = imagNum / denom;
        return new float2 { x = real, y = imag };
    }

    // Not promised: HIP's plain formula for non-finite inputs or a zero divisor.
    private static double2 FallbackDouble(double2 x, double2 y)
    {
        var yxSq = y.x * y.x;
        var yySq = y.y * y.y;
        var denom = yxSq + yySq;
        var ac = x.x * y.x;
        var bd = x.y * y.y;
        var realNum = ac + bd;
        var real = realNum / denom;
        var bc = x.y * y.x;
        var ad = x.x * y.y;
        var imagNum = bc - ad;
        var imag = imagNum / denom;
        return new double2 { x = real, y = imag };
    }

    private static (bool Negative, UInt128 Significand, int Exponent, bool Sticky) DivideComponent(
        (bool Negative, BigInteger Magnitude, int Exponent) numerator, BigInteger denSig, int denExp)
    {
        var (numNeg, numAbs, numExp) = numerator;
        if (numAbs.IsZero)
        {
            return (numNeg, UInt128.Zero, 0, false);
        }

        var shift = TargetQuotientBits - ((int)numAbs.GetBitLength() - (int)denSig.GetBitLength());
        var (quotient, remainder) = shift >= 0
            ? BigInteger.DivRem(numAbs << shift, denSig)
            : BigInteger.DivRem(numAbs, denSig << -shift);
        return (numNeg, (UInt128)quotient, numExp - denExp - shift, !remainder.IsZero);
    }
}
