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

        var (denSig, denExp) = SplitDenominator(y.x, y.y);
        var (reNeg, reSig, reExp, reSticky) = DivideComponent(x.x, x.y, y.x, y.y, denSig, denExp, imaginary: false);
        var (imNeg, imSig, imExp, imSticky) = DivideComponent(x.x, x.y, y.x, y.y, denSig, denExp, imaginary: true);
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

        var (denSig, denExp) = SplitDenominator(y.x, y.y);
        var (reNeg, reSig, reExp, reSticky) = DivideComponent(x.x, x.y, y.x, y.y, denSig, denExp, imaginary: false);
        var (imNeg, imSig, imExp, imSticky) = DivideComponent(x.x, x.y, y.x, y.y, denSig, denExp, imaginary: true);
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

    private static (BigInteger Sig, int Exp) SplitDenominator(double c, double d)
    {
        var (_, mc, ec) = ExactRounding.Split(c);
        var (_, md, ed) = ExactRounding.Split(d);
        var cc = (BigInteger)mc * mc;
        var dd = (BigInteger)md * md;
        var expC = ec * 2;
        var expD = ed * 2;
        if (mc == 0)
        {
            return (dd, expD);
        }

        if (md == 0)
        {
            return (cc, expC);
        }

        var minExp = Math.Min(expC, expD);
        return ((cc << (expC - minExp)) + (dd << (expD - minExp)), minExp);
    }

    private static (bool Negative, UInt128 Significand, int Exponent, bool Sticky) DivideComponent(
        double a, double b, double c, double d, BigInteger denSig, int denExp, bool imaginary)
    {
        var (sa, ma, ea) = ExactRounding.Split(a);
        var (sb, mb, eb) = ExactRounding.Split(b);
        var (sc, mc, ec) = ExactRounding.Split(c);
        var (sd, md, ed) = ExactRounding.Split(d);

        var (s1, m1, e1, s2, m2, e2) = imaginary
            ? (sb ^ sc, (BigInteger)mb * mc, eb + ec, !(sa ^ sd), (BigInteger)ma * md, ea + ed)
            : (sa ^ sc, (BigInteger)ma * mc, ea + ec, sb ^ sd, (BigInteger)mb * md, eb + ed);

        if (m1.IsZero && m2.IsZero)
        {
            return (s1 && s2, UInt128.Zero, 0, false);
        }

        var (numNeg, numAbs, numExp) = CombineTerms(s1, m1, e1, s2, m2, e2);
        if (numAbs.IsZero)
        {
            return (false, UInt128.Zero, 0, false);
        }

        var shift = TargetQuotientBits - ((int)numAbs.GetBitLength() - (int)denSig.GetBitLength());
        var (quotient, remainder) = shift >= 0
            ? BigInteger.DivRem(numAbs << shift, denSig)
            : BigInteger.DivRem(numAbs, denSig << -shift);
        return (numNeg, (UInt128)quotient, numExp - denExp - shift, !remainder.IsZero);
    }

    private static (bool Negative, BigInteger Magnitude, int Exponent) CombineTerms(
        bool s1, BigInteger m1, int e1, bool s2, BigInteger m2, int e2)
    {
        if (m1.IsZero)
        {
            return (s2, m2, e2);
        }

        if (m2.IsZero)
        {
            return (s1, m1, e1);
        }

        var minExp = Math.Min(e1, e2);
        var t1 = m1 << (e1 - minExp);
        var t2 = m2 << (e2 - minExp);
        var sum = (s1 ? -t1 : t1) + (s2 ? -t2 : t2);
        return (sum.Sign < 0, BigInteger.Abs(sum), minExp);
    }
}
