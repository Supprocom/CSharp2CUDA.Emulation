using System.Numerics;
using static Supprocom.CSharp2CUDA.Functions.Float128Operations;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>High-precision pure <see cref="BigInteger"/> implementations of binary128 transcendental and hypot functions.</summary>
internal static class Float128Transcendental
{
    // UGG override: UGG7001
    // Why: these control Ziv working precision, guard bits, and error brackets so binary128 rounding is mathematically enclosed.
    private const int
        InitialPrecision = 320,
        ExtraGuardBits = 64,
        PowExtraGuardBits = 96,
        DefaultErrorBits = 48,
        PowErrorBits = 64,
        InitialPiBits = 17500,
        ConstantGuardBits = 32,
        TrigReductionGuardBits = 200,
        TrigMinRemainingBits = 64,
        TrigReductionPadding = 64,
        SeriesStopMargin = 8,
        AddDropMargin = 64,
        DivisionGuardBits = 2,
        SqrtGuardBits = 4,
        QuotientPrecision = 48,
        HalfPrecisionOffset = 16,
        ExpHalvingCount = 4,
        AtanHalvingShift = 4;

    // UGG override: UGG7001
    // Why: these are exact domain, overflow, underflow, and fast-path exponent bounds derived for IEEE 754 binary128.
    private const int
        ExpOverflowTop = 14,
        Exp2OverflowTop = 15,
        Exp10OverflowTop = 13,
        Exp10ExactIntBound = 5000,
        Exp2MaxInt = 16384,
        Expm1NegSaturateTop = 7,
        TanhSaturateTop = 8,
        PowExactIntBound = 256,
        PowExactIntMaxShift = 8,
        PowExactIntMaxBitLength = 9,
        PowIntLogHighBound = 16400,
        PowIntLogLowBound = -16510,
        Pow2MaxExactShift = 14,
        Log10ExactMaxPower = 48,
        Log10OddFactor = 5,
        Ten = 10,
        HypotExponentGapLimit = 300,
        TinyLinearExp = -60,
        TinyOneExp = -116,
        TinyExp10Exp = -117,
        AtanLargeExp = 120,
        Log1pSmallExp = -2,
        Expm1SmallExp = -1,
        MachinPrimaryDivisor = 5,
        MachinSecondaryDivisor = 239,
        MachinPrimaryScale = 16,
        MachinSecondaryScale = 4,
        Ln2AtanhDivisor = 3,
        Ln10AtanhDivisor = 9,
        Ln2ScaleForLn10 = 6,
        Two = 2,
        Three = 3,
        QuadrantOne = 1,
        HalfPowerExponent = -1;

    private static readonly UInt128 NegativeOneBits = SignMask | OneBits;

    private static readonly BigFloat BigOne = new(BigInteger.One, 0);
    private static readonly BigFloat BigNegativeOne = new(BigInteger.MinusOne, 0);
    private static readonly BigFloat BigTwo = new(new BigInteger(Two), 0);
    private static readonly BigInteger BigTen = new(Ten);
    private static readonly BigInteger BigFive = new(Log10OddFactor);

    private static CachedConstant _cachedPi = new(0, BigInteger.Zero);
    private static CachedConstant _cachedLn2 = new(0, BigInteger.Zero);
    private static CachedConstant _cachedLn10 = new(0, BigInteger.Zero);

    internal static UInt128 Exp(UInt128 bits)
    {
        var negative = IsNeg(bits);
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == InfBits)
        {
            return negative ? UInt128.Zero : InfBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return OneBits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        var top = TopBit(mantissa, exponent);
        if (top > ExpOverflowTop)
        {
            return negative ? UInt128.Zero : InfBits;
        }

        if (top < TinyOneExp)
        {
            return OneBits;
        }

        var input = new BigFloat(negative ? -mantissa : mantissa, exponent);
        return ZivRound(false, precision => ExpBigFloat(input, precision + ExtraGuardBits), DefaultErrorBits);
    }

    internal static UInt128 Exp2(UInt128 bits)
    {
        var negative = IsNeg(bits);
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == InfBits)
        {
            return negative ? UInt128.Zero : InfBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return OneBits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        var top = TopBit(mantissa, exponent);
        if (top > Exp2OverflowTop)
        {
            return negative ? UInt128.Zero : InfBits;
        }

        if (exponent >= 0)
        {
            var exactInt = (int)(mantissa << exponent);
            return Pow2Exact(negative ? -exactInt : exactInt);
        }

        if (top < TinyOneExp)
        {
            return OneBits;
        }

        var input = new BigFloat(negative ? -mantissa : mantissa, exponent);
        return ZivRound(false, precision => Exp2BigFloat(input, precision + ExtraGuardBits), DefaultErrorBits);
    }

    internal static UInt128 Exp10(UInt128 bits)
    {
        var negative = IsNeg(bits);
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == InfBits)
        {
            return negative ? UInt128.Zero : InfBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return OneBits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        var top = TopBit(mantissa, exponent);
        if (top > Exp10OverflowTop)
        {
            return negative ? UInt128.Zero : InfBits;
        }

        // Here |x| < 2^14, so an integer fits in an int.
        if (exponent >= 0 && (int)(mantissa << exponent) <= Exp10ExactIntBound)
        {
            var power = BigInteger.Pow(BigTen, (int)(mantissa << exponent));
            return negative ? RoundReciprocal(false, power, 0) : Round(false, power, 0, sticky: false);
        }

        if (top < TinyExp10Exp)
        {
            return OneBits;
        }

        var input = new BigFloat(negative ? -mantissa : mantissa, exponent);
        return ZivRound(
            false,
            precision =>
            {
                var work = precision + ExtraGuardBits;
                return ExpBigFloat(Multiply(input, GetLn10(work), work), work);
            },
            DefaultErrorBits);
    }

    internal static UInt128 Expm1(UInt128 bits)
    {
        var negative = IsNeg(bits);
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return bits;
        }

        if (magnitude == InfBits)
        {
            return negative ? NegativeOneBits : InfBits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        var top = TopBit(mantissa, exponent);
        if (!negative && top > ExpOverflowTop)
        {
            return InfBits;
        }

        if (negative && top > Expm1NegSaturateTop)
        {
            return NegativeOneBits;
        }

        if (top < TinyOneExp)
        {
            return bits;
        }

        var input = new BigFloat(negative ? -mantissa : mantissa, exponent);
        return ZivRoundSigned(precision => Expm1BigFloat(input, precision + ExtraGuardBits), DefaultErrorBits);
    }

    internal static UInt128 Log(UInt128 bits)
    {
        var negative = IsNeg(bits);
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return NegInfBits;
        }

        if (negative)
        {
            return QuietNanBits;
        }

        if (magnitude == InfBits)
        {
            return InfBits;
        }

        if (magnitude == OneBits)
        {
            return UInt128.Zero;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        var input = new BigFloat(mantissa, exponent);
        return ZivRoundSigned(precision => LnBigFloat(input, precision + ExtraGuardBits), DefaultErrorBits);
    }

    internal static UInt128 Log2(UInt128 bits)
    {
        var negative = IsNeg(bits);
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return NegInfBits;
        }

        if (negative)
        {
            return QuietNanBits;
        }

        if (magnitude == InfBits)
        {
            return InfBits;
        }

        if (magnitude == OneBits)
        {
            return UInt128.Zero;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        if (mantissa.IsOne)
        {
            return FromInt64(exponent);
        }

        var input = new BigFloat(mantissa, exponent);
        return ZivRoundSigned(
            precision =>
            {
                var work = precision + ExtraGuardBits;
                return Divide(LnBigFloat(input, work), GetLn2(work), work);
            },
            DefaultErrorBits);
    }

    internal static UInt128 Log10(UInt128 bits)
    {
        var negative = IsNeg(bits);
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return NegInfBits;
        }

        if (negative)
        {
            return QuietNanBits;
        }

        if (magnitude == InfBits)
        {
            return InfBits;
        }

        if (magnitude == OneBits)
        {
            return UInt128.Zero;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        if (exponent >= 0 && exponent <= Log10ExactMaxPower && mantissa == BigInteger.Pow(BigFive, exponent))
        {
            return FromInt64(exponent);
        }

        var input = new BigFloat(mantissa, exponent);
        return ZivRoundSigned(
            precision =>
            {
                var work = precision + ExtraGuardBits;
                return Divide(LnBigFloat(input, work), GetLn10(work), work);
            },
            DefaultErrorBits);
    }

    internal static UInt128 Log1p(UInt128 bits)
    {
        var negative = IsNeg(bits);
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return bits;
        }

        if (magnitude == InfBits)
        {
            return negative ? QuietNanBits : InfBits;
        }

        if (negative && magnitude >= OneBits)
        {
            return magnitude == OneBits ? NegInfBits : QuietNanBits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        if (TopBit(mantissa, exponent) < TinyOneExp)
        {
            return bits;
        }

        var input = new BigFloat(negative ? -mantissa : mantissa, exponent);
        return ZivRoundSigned(precision => Log1pBigFloat(input, precision + ExtraGuardBits), DefaultErrorBits);
    }

    internal static UInt128 Pow(UInt128 bitsX, UInt128 bitsY)
    {
        var absX = bitsX & MagnitudeMask;
        var absY = bitsY & MagnitudeMask;
        if (absY == UInt128.Zero || bitsX == OneBits)
        {
            return OneBits;
        }

        if (absX > InfBits || absY > InfBits)
        {
            return QuietNanBits;
        }

        var xNeg = IsNeg(bitsX);
        var yNeg = IsNeg(bitsY);
        var (yIsInt, yIsOdd) = ClassifyInteger(absY);
        var negResult = xNeg && yIsOdd;
        var sign = negResult ? SignMask : UInt128.Zero;
        if (TryHandlePowSpecial(absX, absY, xNeg, yNeg, yIsInt, sign, out var special))
        {
            return special;
        }

        return PowFiniteNonZero(absX, absY, yNeg, negResult, sign);
    }

    internal static UInt128 Sin(UInt128 bits)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude >= InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return bits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        if (TopBit(mantissa, exponent) < TinyLinearExp)
        {
            return bits;
        }

        var negative = IsNeg(bits);
        return ZivRoundSigned(
            precision =>
            {
                var (sinVal, _) = SinCosBigFloat(mantissa, exponent, precision + ExtraGuardBits);
                return negative ? Negate(sinVal) : sinVal;
            },
            DefaultErrorBits);
    }

    internal static UInt128 Cos(UInt128 bits)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude >= InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return OneBits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        if (TopBit(mantissa, exponent) < TinyLinearExp)
        {
            return OneBits;
        }

        return ZivRoundSigned(
            precision =>
            {
                var (_, cosVal) = SinCosBigFloat(mantissa, exponent, precision + ExtraGuardBits);
                return cosVal;
            },
            DefaultErrorBits);
    }

    internal static UInt128 Tan(UInt128 bits)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude >= InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return bits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        if (TopBit(mantissa, exponent) < TinyLinearExp)
        {
            return bits;
        }

        var negative = IsNeg(bits);
        return ZivRoundSigned(
            precision =>
            {
                var work = precision + ExtraGuardBits;
                var (sinVal, cosVal) = SinCosBigFloat(mantissa, exponent, work);
                var result = Divide(sinVal, cosVal, work);
                return negative ? Negate(result) : result;
            },
            DefaultErrorBits);
    }

    internal static UInt128 Asin(UInt128 bits)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits || magnitude > OneBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return bits;
        }

        var sign = bits & SignMask;
        if (magnitude == OneBits)
        {
            return sign | HalfPiRounded();
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        if (TopBit(mantissa, exponent) < TinyLinearExp)
        {
            return bits;
        }

        var xAbs = new BigFloat(mantissa, exponent);
        return ZivRound(IsNeg(bits), precision => AsinPositive(xAbs, precision + ExtraGuardBits), DefaultErrorBits);
    }

    internal static UInt128 Acos(UInt128 bits)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits || magnitude > OneBits)
        {
            return QuietNanBits;
        }

        if (bits == OneBits)
        {
            return UInt128.Zero;
        }

        if (bits == NegativeOneBits)
        {
            return PiRounded();
        }

        if (magnitude == UInt128.Zero)
        {
            return HalfPiRounded();
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        if (TopBit(mantissa, exponent) < TinyOneExp)
        {
            return HalfPiRounded();
        }

        var negative = IsNeg(bits);
        var xAbs = new BigFloat(mantissa, exponent);
        return ZivRound(false, precision => AcosBigFloat(xAbs, negative, precision + ExtraGuardBits), DefaultErrorBits);
    }

    internal static UInt128 Atan(UInt128 bits)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return bits;
        }

        var sign = bits & SignMask;
        if (magnitude == InfBits)
        {
            return sign | HalfPiRounded();
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        var top = TopBit(mantissa, exponent);
        if (top < TinyLinearExp)
        {
            return bits;
        }

        if (top > AtanLargeExp)
        {
            return sign | HalfPiRounded();
        }

        var xAbs = new BigFloat(mantissa, exponent);
        return ZivRound(IsNeg(bits), precision => AtanPositive(xAbs, precision + ExtraGuardBits), DefaultErrorBits);
    }

    internal static UInt128 Sinh(UInt128 bits)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero || magnitude == InfBits)
        {
            return bits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        var top = TopBit(mantissa, exponent);
        var sign = bits & SignMask;
        if (top > ExpOverflowTop)
        {
            return sign | InfBits;
        }

        if (top < TinyLinearExp)
        {
            return bits;
        }

        var xAbs = new BigFloat(mantissa, exponent);
        return ZivRound(IsNeg(bits), precision => SinhPositive(xAbs, precision + ExtraGuardBits), DefaultErrorBits);
    }

    internal static UInt128 Cosh(UInt128 bits)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == InfBits)
        {
            return InfBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return OneBits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        var top = TopBit(mantissa, exponent);
        if (top > ExpOverflowTop)
        {
            return InfBits;
        }

        if (top < TinyLinearExp)
        {
            return OneBits;
        }

        var xAbs = new BigFloat(mantissa, exponent);
        return ZivRound(false, precision => CoshPositive(xAbs, precision + ExtraGuardBits), DefaultErrorBits);
    }

    internal static UInt128 Tanh(UInt128 bits)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return bits;
        }

        var sign = bits & SignMask;
        if (magnitude == InfBits)
        {
            return sign | OneBits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        var top = TopBit(mantissa, exponent);
        if (top > TanhSaturateTop)
        {
            return sign | OneBits;
        }

        if (top < TinyLinearExp)
        {
            return bits;
        }

        var twiceX = new BigFloat(mantissa, exponent + 1);
        return ZivRound(
            IsNeg(bits),
            precision =>
            {
                var work = precision + ExtraGuardBits;
                var exp2m1 = Expm1BigFloat(twiceX, work);
                return Divide(exp2m1, Add(exp2m1, BigTwo, work), work);
            },
            DefaultErrorBits);
    }

    internal static UInt128 Asinh(UInt128 bits)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero || magnitude == InfBits)
        {
            return bits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        var top = TopBit(mantissa, exponent);
        if (top < TinyLinearExp)
        {
            return bits;
        }

        var xAbs = new BigFloat(mantissa, exponent);
        return ZivRound(IsNeg(bits), precision => AsinhPositive(xAbs, top, precision + ExtraGuardBits), DefaultErrorBits);
    }

    internal static UInt128 Acosh(UInt128 bits)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits || IsNeg(bits) || magnitude < OneBits)
        {
            return QuietNanBits;
        }

        if (magnitude == InfBits)
        {
            return InfBits;
        }

        if (magnitude == OneBits)
        {
            return UInt128.Zero;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        var top = TopBit(mantissa, exponent);
        var xAbs = new BigFloat(mantissa, exponent);
        return ZivRound(false, precision => AcoshBigFloat(xAbs, top, precision + ExtraGuardBits), DefaultErrorBits);
    }

    internal static UInt128 Atanh(UInt128 bits)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits || magnitude > OneBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return bits;
        }

        var sign = bits & SignMask;
        if (magnitude == OneBits)
        {
            return sign | InfBits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        if (TopBit(mantissa, exponent) < TinyLinearExp)
        {
            return bits;
        }

        var xAbs = new BigFloat(mantissa, exponent);
        return ZivRound(
            IsNeg(bits),
            precision =>
            {
                var work = precision + ExtraGuardBits;
                var oneMinus = AddExact(BigOne, Negate(xAbs));
                var arg = Divide(new BigFloat(mantissa, exponent + 1), oneMinus, work);
                return ScalePow2(Log1pBigFloat(arg, work), -1);
            },
            DefaultErrorBits);
    }

    internal static UInt128 Hypot(UInt128 bitsX, UInt128 bitsY)
    {
        var absX = bitsX & MagnitudeMask;
        var absY = bitsY & MagnitudeMask;
        if (absX == InfBits || absY == InfBits)
        {
            return InfBits;
        }

        if (absX > InfBits || absY > InfBits)
        {
            return QuietNanBits;
        }

        if (absX == UInt128.Zero)
        {
            return absY;
        }

        if (absY == UInt128.Zero)
        {
            return absX;
        }

        var (mx, ex) = SplitStripped(absX);
        var (my, ey) = SplitStripped(absY);
        var topDiff = (ex + (int)mx.GetBitLength()) - (ey + (int)my.GetBitLength());
        if (topDiff > HypotExponentGapLimit)
        {
            return absX;
        }

        if (topDiff < -HypotExponentGapLimit)
        {
            return absY;
        }

        var minExp = Math.Min(ex, ey);
        var sx = mx << (ex - minExp);
        var sy = my << (ey - minExp);
        return SqrtBits((sx * sx) + (sy * sy), minExp * Two);
    }

    private static bool TryHandlePowSpecial(
        UInt128 absX, UInt128 absY, bool xNeg, bool yNeg, bool yIsInt, UInt128 sign, out UInt128 result)
    {
        if (absY == InfBits)
        {
            if (absX == OneBits)
            {
                result = OneBits;
                return true;
            }

            if (absX == InfBits)
            {
                result = yNeg ? UInt128.Zero : InfBits;
                return true;
            }

            result = (absX > OneBits) != yNeg ? InfBits : UInt128.Zero;
            return true;
        }

        if (absX == InfBits)
        {
            result = sign | (yNeg ? UInt128.Zero : InfBits);
            return true;
        }

        if (absX == UInt128.Zero)
        {
            result = sign | (yNeg ? InfBits : UInt128.Zero);
            return true;
        }

        if (xNeg && !yIsInt)
        {
            result = QuietNanBits;
            return true;
        }

        if (absX == OneBits)
        {
            result = sign | OneBits;
            return true;
        }

        result = UInt128.Zero;
        return false;
    }

    private static UInt128 PowFiniteNonZero(UInt128 absX, UInt128 absY, bool yNeg, bool negResult, UInt128 sign)
    {
        var (mx, ex) = SplitStripped(absX);
        var (my, ey) = SplitStripped(absY);
        while (ey < 0 && (ex & 1) == 0 && TryExactSqrt(mx, out var root))
        {
            mx = root;
            // UGG override: UGG7001
            // Why: taking the exact square root of mx * 2^ex halves the even exponent ex.
            ex >>= 1;
            ey++;
        }

        if (mx.IsOne && TryPowPowerOfTwo(ex, my, ey, yNeg, sign, out var pow2Result))
        {
            return pow2Result;
        }

        if (!yNeg && my.IsOne && ey == HalfPowerExponent)
        {
            return sign | SqrtBits(mx, ex);
        }

        if (ey >= 0 && ey <= PowExactIntMaxShift && (int)my.GetBitLength() + ey <= PowExactIntMaxBitLength)
        {
            var n = (int)(my << ey);
            if (n <= PowExactIntBound)
            {
                return PowExactInt(mx, ex, n, yNeg, negResult, sign);
            }
        }

        var xVal = new BigFloat(mx, ex);
        var yVal = new BigFloat(yNeg ? -my : my, ey);
        return PowGeneral(xVal, yVal, negResult, sign);
    }

    private static bool TryPowPowerOfTwo(int ex, BigInteger my, int ey, bool yNeg, UInt128 sign, out UInt128 result)
    {
        var signedMy = yNeg ? -my : my;
        if (ey >= 0)
        {
            if (ey > Pow2MaxExactShift)
            {
                result = sign | (ex * signedMy.Sign > 0 ? InfBits : UInt128.Zero);
                return true;
            }

            var power = (BigInteger)ex * signedMy;
            result = sign | Pow2FromBigInteger(power << ey);
            return true;
        }

        var denomShift = -ey;
        if (denomShift <= Pow2MaxExactShift && (ex & ((1 << denomShift) - 1)) == 0)
        {
            result = sign | Pow2FromBigInteger((BigInteger)(ex >> denomShift) * signedMy);
            return true;
        }

        result = UInt128.Zero;
        return false;
    }

    private static UInt128 Pow2FromBigInteger(BigInteger exponent)
    {
        if (exponent >= Exp2MaxInt)
        {
            return InfBits;
        }

        return exponent <= HalfMinSubnormalExp ? UInt128.Zero : Pow2Exact((int)exponent);
    }

    private static UInt128 PowExactInt(BigInteger mx, int ex, int count, bool yNeg, bool negResult, UInt128 sign)
    {
        var bitLen = (long)mx.GetBitLength();
        if (!yNeg)
        {
            if (count * (ex + bitLen - 1) > PowIntLogHighBound)
            {
                return sign | InfBits;
            }

            if (count * (ex + bitLen) < PowIntLogLowBound)
            {
                return sign;
            }

            return Round(negResult, BigInteger.Pow(mx, count), ex * count, sticky: false);
        }

        if (-count * (ex + bitLen) > PowIntLogHighBound)
        {
            return sign | InfBits;
        }

        if (-count * (ex + bitLen - 1) < PowIntLogLowBound)
        {
            return sign;
        }

        return RoundReciprocal(negResult, BigInteger.Pow(mx, count), ex * count);
    }

    private static UInt128 PowGeneral(BigFloat xVal, BigFloat yVal, bool negResult, UInt128 sign)
    {
        var precision = InitialPrecision;
        while (true)
        {
            var work = precision + PowExtraGuardBits;
            var product = Multiply(yVal, LnBigFloat(xVal, work), work);
            var top = TopBit(BigInteger.Abs(product.Mantissa), product.Exponent);
            if (top > ExpOverflowTop)
            {
                return product.Mantissa.Sign < 0 ? sign : sign | InfBits;
            }

            if (top < TinyOneExp)
            {
                return sign | OneBits;
            }

            if (TryRound(negResult, ExpBigFloat(product, work), PowErrorBits, out var rounded))
            {
                return rounded;
            }

            precision *= Two;
        }
    }

    private static BigFloat AsinPositive(BigFloat xAbs, int precision)
    {
        var oneMinusX2 = Multiply(AddExact(BigOne, Negate(xAbs)), AddExact(BigOne, xAbs), precision);
        var arg = Divide(xAbs, SqrtBigFloat(oneMinusX2, precision), precision);
        return AtanPositive(arg, precision);
    }

    private static BigFloat AcosBigFloat(BigFloat xAbs, bool negative, int precision)
    {
        if (negative)
        {
            return Add(GetHalfPi(precision), AsinPositive(xAbs, precision), precision);
        }

        var oneMinusX2 = Multiply(AddExact(BigOne, Negate(xAbs)), AddExact(BigOne, xAbs), precision);
        var arg = Divide(SqrtBigFloat(oneMinusX2, precision), xAbs, precision);
        return AtanPositive(arg, precision);
    }

    private static BigFloat SinhPositive(BigFloat xAbs, int precision)
    {
        if (CompareWithInt(xAbs, precision) >= 0)
        {
            return ExpBigFloat(Add(xAbs, Negate(GetLn2(precision)), precision), precision);
        }

        var expm1 = Expm1BigFloat(xAbs, precision);
        var sum = Add(expm1, Divide(expm1, Add(BigOne, expm1, precision), precision), precision);
        return ScalePow2(sum, -1);
    }

    private static BigFloat CoshPositive(BigFloat xAbs, int precision)
    {
        if (CompareWithInt(xAbs, precision) >= 0)
        {
            return ExpBigFloat(Add(xAbs, Negate(GetLn2(precision)), precision), precision);
        }

        var expVal = ExpBigFloat(xAbs, precision);
        var sum = Add(expVal, Divide(BigOne, expVal, precision), precision);
        return ScalePow2(sum, -1);
    }

    private static BigFloat AsinhPositive(BigFloat xAbs, int top, int precision)
    {
        if (top > (precision / Two) + HalfPrecisionOffset)
        {
            return Add(LnBigFloat(xAbs, precision), GetLn2(precision), precision);
        }

        var xSquared = Multiply(xAbs, xAbs, precision);
        var root = SqrtBigFloat(Add(BigOne, xSquared, precision), precision);
        var arg = Add(xAbs, Divide(xSquared, Add(BigOne, root, precision), precision), precision);
        return Log1pBigFloat(arg, precision);
    }

    private static BigFloat AcoshBigFloat(BigFloat xAbs, int top, int precision)
    {
        if (top > (precision / Two) + HalfPrecisionOffset)
        {
            return Add(LnBigFloat(xAbs, precision), GetLn2(precision), precision);
        }

        var diff = AddExact(xAbs, BigNegativeOne);
        var plusOne = AddExact(xAbs, BigOne);
        var arg = Add(diff, SqrtBigFloat(Multiply(diff, plusOne, precision), precision), precision);
        return Log1pBigFloat(arg, precision);
    }

    private static BigFloat Exp2BigFloat(BigFloat input, int precision)
    {
        var n = RoundToInt(input);
        var frac = Add(input, new BigFloat(new BigInteger(-n), 0), precision);
        var reduced = Multiply(frac, GetLn2(precision), precision);
        var expFrac = ExpReduced(reduced, precision);
        return ScalePow2(expFrac, n);
    }

    private static BigFloat ExpBigFloat(BigFloat input, int precision)
    {
        var ln2 = GetLn2(precision);
        var n = RoundToInt(Divide(input, ln2, QuotientPrecision));
        var reduced = Add(input, new BigFloat(-n * ln2.Mantissa, ln2.Exponent), precision);
        var expFrac = ExpReduced(reduced, precision);
        return ScalePow2(expFrac, n);
    }

    private static BigFloat ExpReduced(BigFloat reduced, int precision)
    {
        var u = Expm1Small(ScalePow2(reduced, -ExpHalvingCount), precision);
        for (var i = 0; i < ExpHalvingCount; i++)
        {
            u = Add(ScalePow2(u, 1), Multiply(u, u, precision), precision);
        }

        return Add(BigOne, u, precision);
    }

    private static BigFloat Expm1BigFloat(BigFloat input, int precision)
    {
        if (input.Mantissa.IsZero)
        {
            return input;
        }

        return CompareAbsPow2(input, Expm1SmallExp) < 0
            ? Expm1Small(input, precision)
            : Add(ExpBigFloat(input, precision), BigNegativeOne, precision);
    }

    private static BigFloat Expm1Small(BigFloat input, int precision)
    {
        if (input.Mantissa.IsZero)
        {
            return input;
        }

        var term = Normalize(input, precision);
        var sum = term;
        var topSum = TopBit(BigInteger.Abs(sum.Mantissa), sum.Exponent);
        var n = 1;
        while (!term.Mantissa.IsZero)
        {
            n++;
            term = Divide(Multiply(term, input, precision), new BigFloat(new BigInteger(n), 0), precision);
            if (term.Mantissa.IsZero || TopBit(BigInteger.Abs(term.Mantissa), term.Exponent) < topSum - precision - SeriesStopMargin)
            {
                break;
            }

            sum = Add(sum, term, precision);
        }

        return sum;
    }

    private static BigFloat LnBigFloat(BigFloat input, int precision)
    {
        var bitLen = (int)input.Mantissa.GetBitLength();
        var k = input.Exponent + bitLen - 1;
        BigInteger unit;
        if (bitLen >= Two && input.Mantissa > (new BigInteger(Three) << (bitLen - Two)))
        {
            k++;
            unit = BigInteger.One << bitLen;
        }
        else
        {
            unit = BigInteger.One << (bitLen - 1);
        }

        var ln2 = GetLn2(precision);
        var expPart = new BigFloat(k * ln2.Mantissa, ln2.Exponent);
        var numerator = input.Mantissa - unit;
        if (numerator.IsZero)
        {
            return expPart;
        }

        var z = Divide(new BigFloat(numerator, 0), new BigFloat(input.Mantissa + unit, 0), precision);
        return Add(expPart, ScalePow2(AtanhSeries(z, precision), 1), precision);
    }

    private static BigFloat Log1pBigFloat(BigFloat input, int precision)
    {
        if (input.Mantissa.IsZero)
        {
            return input;
        }

        if (CompareAbsPow2(input, Log1pSmallExp) < 0)
        {
            var z = Divide(input, Add(BigTwo, input, precision), precision);
            return ScalePow2(AtanhSeries(z, precision), 1);
        }

        return LnBigFloat(Add(BigOne, input, precision), precision);
    }

    private static BigFloat AtanhSeries(BigFloat z, int precision)
    {
        if (z.Mantissa.IsZero)
        {
            return z;
        }

        var zSquared = Multiply(z, z, precision);
        var power = Normalize(z, precision);
        var sum = power;
        var topSum = TopBit(BigInteger.Abs(sum.Mantissa), sum.Exponent);
        var n = 1;
        while (!power.Mantissa.IsZero)
        {
            power = Multiply(power, zSquared, precision);
            if (power.Mantissa.IsZero || TopBit(BigInteger.Abs(power.Mantissa), power.Exponent) < topSum - precision - SeriesStopMargin)
            {
                break;
            }

            n += Two;
            sum = Add(sum, Divide(power, new BigFloat(new BigInteger(n), 0), precision), precision);
        }

        return sum;
    }

    private static (BigFloat Sin, BigFloat Cos) SinCosBigFloat(BigInteger xMag, int xExp, int precision)
    {
        var (quadrant, reduced, remNeg) = ReduceHalfPi(xMag, xExp, precision);
        var (sinR, cosR) = SinCosReduced(reduced, precision);
        if (remNeg)
        {
            sinR = Negate(sinR);
        }

        return quadrant switch
        {
            0 => (sinR, cosR),
            QuadrantOne => (cosR, Negate(sinR)),
            Two => (Negate(sinR), Negate(cosR)),
            _ => (Negate(cosR), sinR),
        };
    }

    private static (int Quadrant, BigFloat ReducedAbs, bool Negative) ReduceHalfPi(BigInteger xMag, int xExp, int precision)
    {
        var mag = Math.Max(0, TopBit(xMag, xExp));
        var piBits = precision + mag + TrigReductionGuardBits;
        while (true)
        {
            var piValue = GetPi(piBits);
            var shift = xExp + piBits + 1;
            var numerator = shift >= 0 ? xMag << shift : xMag;
            var denominator = shift >= 0 ? piValue : piValue << -shift;
            var quotient = BigInteger.DivRem(numerator, denominator, out var remainder);
            var twiceRem = remainder << 1;
            if (twiceRem > denominator || (twiceRem == denominator && !quotient.IsEven))
            {
                quotient += BigInteger.One;
                remainder -= denominator;
            }

            var absRem = BigInteger.Abs(remainder);
            var remBits = (int)absRem.GetBitLength();
            if (!remainder.IsZero && remBits >= mag + precision + TrigMinRemainingBits)
            {
                return ((int)(quotient & Three), Normalize(new BigFloat(absRem, -(piBits + 1)), precision), remainder.Sign < 0);
            }

            piBits += remainder.IsZero
                ? precision + TrigMinRemainingBits
                : mag + precision + TrigMinRemainingBits + TrigReductionPadding - remBits;
        }
    }

    private static (BigFloat Sin, BigFloat Cos) SinCosReduced(BigFloat angle, int precision)
    {
        if (angle.Mantissa.IsZero)
        {
            return (angle, BigOne);
        }

        var angleSquared = Multiply(angle, angle, precision);
        var sinVal = SinSeries(angle, angleSquared, precision);
        var cosVal = CosSeries(angleSquared, precision);
        return (sinVal, cosVal);
    }

    private static BigFloat SinSeries(BigFloat angle, BigFloat angleSquared, int precision)
    {
        var term = angle;
        var sum = term;
        var topSum = TopBit(BigInteger.Abs(sum.Mantissa), sum.Exponent);
        var i = 1;
        while (!term.Mantissa.IsZero)
        {
            var divisor = new BigInteger(i + 1) * new BigInteger(i + Two);
            term = Divide(Multiply(term, angleSquared, precision), new BigFloat(divisor, 0), precision);
            if (term.Mantissa.IsZero || TopBit(BigInteger.Abs(term.Mantissa), term.Exponent) < topSum - precision - SeriesStopMargin)
            {
                break;
            }

            term = Negate(term);
            i += Two;
            sum = Add(sum, term, precision);
        }

        return sum;
    }

    private static BigFloat CosSeries(BigFloat angleSquared, int precision)
    {
        var term = BigOne;
        var sum = term;
        var i = 0;
        while (!term.Mantissa.IsZero)
        {
            var divisor = new BigInteger(i + 1) * new BigInteger(i + Two);
            term = Divide(Multiply(term, angleSquared, precision), new BigFloat(divisor, 0), precision);
            if (term.Mantissa.IsZero || TopBit(BigInteger.Abs(term.Mantissa), term.Exponent) < -precision - SeriesStopMargin)
            {
                break;
            }

            term = Negate(term);
            i += Two;
            sum = Add(sum, term, precision);
        }

        return sum;
    }

    private static BigFloat AtanPositive(BigFloat input, int precision)
    {
        var invert = CompareAbsPow2(input, 0) > 0;
        var value = invert ? Divide(BigOne, input, precision) : input;
        var halvings = 0;
        while (CompareAbsPow2(value, -AtanHalvingShift) > 0)
        {
            var root = SqrtBigFloat(Add(BigOne, Multiply(value, value, precision), precision), precision);
            value = Divide(value, Add(BigOne, root, precision), precision);
            halvings++;
        }

        var result = ScalePow2(AtanSeries(value, precision), halvings);
        return invert ? Add(GetHalfPi(precision), Negate(result), precision) : result;
    }

    private static BigFloat AtanSeries(BigFloat value, int precision)
    {
        var squared = Multiply(value, value, precision);
        var power = value;
        var sum = power;
        var topSum = TopBit(BigInteger.Abs(sum.Mantissa), sum.Exponent);
        var n = 1;
        var negate = false;
        while (!power.Mantissa.IsZero)
        {
            power = Multiply(power, squared, precision);
            if (power.Mantissa.IsZero || TopBit(BigInteger.Abs(power.Mantissa), power.Exponent) < topSum - precision - SeriesStopMargin)
            {
                break;
            }

            n += Two;
            negate = !negate;
            var term = Divide(power, new BigFloat(new BigInteger(n), 0), precision);
            sum = Add(sum, negate ? Negate(term) : term, precision);
        }

        return sum;
    }

    private static UInt128 ZivRound(bool negative, Func<int, BigFloat> compute, int errorBits)
    {
        var precision = InitialPrecision;
        while (true)
        {
            if (TryRound(negative, compute(precision), errorBits, out var rounded))
            {
                return rounded;
            }

            precision *= Two;
        }
    }

    private static UInt128 ZivRoundSigned(Func<int, BigFloat> compute, int errorBits)
    {
        var precision = InitialPrecision;
        while (true)
        {
            var value = compute(precision);
            if (TryRound(value.Mantissa.Sign < 0, value, errorBits, out var rounded))
            {
                return rounded;
            }

            precision *= Two;
        }
    }

    private static bool TryRound(bool negative, BigFloat value, int errorBits, out UInt128 result)
    {
        var magnitude = BigInteger.Abs(value.Mantissa);
        var error = BigInteger.One << errorBits;
        var low = magnitude > error ? magnitude - error : BigInteger.Zero;
        var high = magnitude + error;
        var roundedLow = Round(negative, low, value.Exponent, sticky: false);
        var roundedHigh = Round(negative, high, value.Exponent, sticky: false);
        if (roundedLow == roundedHigh)
        {
            result = roundedLow;
            return true;
        }

        result = UInt128.Zero;
        return false;
    }

    private static UInt128 RoundReciprocal(bool negative, BigInteger denominator, int exponent)
    {
        var shift = (int)denominator.GetBitLength() + PrecisionBits + DivisionGuardBits;
        var quotient = BigInteger.DivRem(BigInteger.One << shift, denominator, out var remainder);
        return Round(negative, quotient, -exponent - shift, !remainder.IsZero);
    }

    private static UInt128 SqrtBits(BigInteger mantissa, int exponent)
    {
        if (mantissa.IsZero)
        {
            return UInt128.Zero;
        }

        var need = Math.Max(0, (Two * PrecisionBits) + SqrtGuardBits - (int)mantissa.GetBitLength());
        if (((exponent - need) & 1) != 0)
        {
            need++;
        }

        var scaled = mantissa << need;
        var root = BigIntSqrt(scaled);
        return Round(false, root, (exponent - need) >> 1, root * root != scaled);
    }

    private static bool TryExactSqrt(BigInteger value, out BigInteger root)
    {
        root = BigIntSqrt(value);
        return root * root == value;
    }

    private static UInt128 PiRounded() =>
        Round(false, GetPi(InitialPrecision), -InitialPrecision, sticky: true);

    private static UInt128 HalfPiRounded() =>
        Round(false, GetPi(InitialPrecision), -(InitialPrecision + 1), sticky: true);

    private static BigFloat GetHalfPi(int precision) =>
        new(GetPi(precision), -(precision + 1));

    private static BigInteger GetPi(int bits)
    {
        var current = Volatile.Read(ref _cachedPi);
        if (current.Bits >= bits)
        {
            return current.Value >> (current.Bits - bits);
        }

        var target = Math.Max(bits, InitialPiBits);
        var guarded = target + ConstantGuardBits;
        var value = ((MachinPrimaryScale * AtanInverse(MachinPrimaryDivisor, guarded))
            - (MachinSecondaryScale * AtanInverse(MachinSecondaryDivisor, guarded))) >> ConstantGuardBits;
        Volatile.Write(ref _cachedPi, new CachedConstant(target, value));
        return value >> (target - bits);
    }

    private static BigFloat GetLn2(int precision)
    {
        var current = Volatile.Read(ref _cachedLn2);
        if (current.Bits >= precision)
        {
            return new BigFloat(current.Value >> (current.Bits - precision), -precision);
        }

        var guarded = precision + ConstantGuardBits;
        var value = (Two * AtanhInverse(Ln2AtanhDivisor, guarded)) >> ConstantGuardBits;
        Volatile.Write(ref _cachedLn2, new CachedConstant(precision, value));
        return new BigFloat(value, -precision);
    }

    private static BigFloat GetLn10(int precision)
    {
        var current = Volatile.Read(ref _cachedLn10);
        if (current.Bits >= precision)
        {
            return new BigFloat(current.Value >> (current.Bits - precision), -precision);
        }

        var guarded = precision + ConstantGuardBits;
        var value = ((Ln2ScaleForLn10 * AtanhInverse(Ln2AtanhDivisor, guarded))
            + (Two * AtanhInverse(Ln10AtanhDivisor, guarded))) >> ConstantGuardBits;
        Volatile.Write(ref _cachedLn10, new CachedConstant(precision, value));
        return new BigFloat(value, -precision);
    }

    private static BigInteger AtanInverse(int divisor, int fractionBits)
    {
        var term = (BigInteger.One << fractionBits) / divisor;
        var sum = term;
        var divisorSquared = divisor * divisor;
        var n = 1;
        var negate = false;
        while (!term.IsZero)
        {
            term /= divisorSquared;
            n += Two;
            negate = !negate;
            var step = term / n;
            sum = negate ? sum - step : sum + step;
        }

        return sum;
    }

    private static BigInteger AtanhInverse(int divisor, int fractionBits)
    {
        var term = (BigInteger.One << fractionBits) / divisor;
        var sum = term;
        var divisorSquared = divisor * divisor;
        var n = 1;
        while (!term.IsZero)
        {
            term /= divisorSquared;
            n += Two;
            sum += term / n;
        }

        return sum;
    }

    private static BigFloat Normalize(BigFloat value, int maxBits)
    {
        if (value.Mantissa.IsZero)
        {
            return new BigFloat(BigInteger.Zero, 0);
        }

        var bitLength = (int)BigInteger.Abs(value.Mantissa).GetBitLength();
        if (bitLength <= maxBits)
        {
            return value;
        }

        var drop = bitLength - maxBits;
        return new BigFloat(value.Mantissa >> drop, value.Exponent + drop);
    }

    private static BigFloat AddExact(BigFloat left, BigFloat right)
    {
        if (left.Mantissa.IsZero)
        {
            return right;
        }

        if (right.Mantissa.IsZero)
        {
            return left;
        }

        return left.Exponent >= right.Exponent
            ? new BigFloat((left.Mantissa << (left.Exponent - right.Exponent)) + right.Mantissa, right.Exponent)
            : new BigFloat(left.Mantissa + (right.Mantissa << (right.Exponent - left.Exponent)), left.Exponent);
    }

    private static BigFloat Add(BigFloat left, BigFloat right, int precision)
    {
        if (left.Mantissa.IsZero)
        {
            return Normalize(right, precision);
        }

        if (right.Mantissa.IsZero)
        {
            return Normalize(left, precision);
        }

        var leftTop = left.Exponent + (int)BigInteger.Abs(left.Mantissa).GetBitLength();
        var rightTop = right.Exponent + (int)BigInteger.Abs(right.Mantissa).GetBitLength();
        if (leftTop - rightTop > precision + AddDropMargin)
        {
            return Normalize(left, precision);
        }

        if (rightTop - leftTop > precision + AddDropMargin)
        {
            return Normalize(right, precision);
        }

        return Normalize(AddExact(left, right), precision);
    }

    private static BigFloat Multiply(BigFloat left, BigFloat right, int precision) =>
        left.Mantissa.IsZero || right.Mantissa.IsZero
            ? new BigFloat(BigInteger.Zero, 0)
            : Normalize(new BigFloat(left.Mantissa * right.Mantissa, left.Exponent + right.Exponent), precision);

    private static BigFloat Divide(BigFloat left, BigFloat right, int precision)
    {
        if (left.Mantissa.IsZero)
        {
            return new BigFloat(BigInteger.Zero, 0);
        }

        var negative = (left.Mantissa.Sign < 0) != (right.Mantissa.Sign < 0);
        var absLeft = BigInteger.Abs(left.Mantissa);
        var absRight = BigInteger.Abs(right.Mantissa);
        var shift = precision + (int)absRight.GetBitLength() - (int)absLeft.GetBitLength() + DivisionGuardBits;
        var quotient = shift >= 0 ? (absLeft << shift) / absRight : absLeft / (absRight << -shift);
        return Normalize(new BigFloat(negative ? -quotient : quotient, left.Exponent - right.Exponent - shift), precision);
    }

    private static BigFloat SqrtBigFloat(BigFloat value, int precision)
    {
        if (value.Mantissa.Sign <= 0)
        {
            return new BigFloat(BigInteger.Zero, 0);
        }

        var need = Math.Max(0, (Two * precision) - (int)value.Mantissa.GetBitLength() + SqrtGuardBits);
        if (((value.Exponent - need) & 1) != 0)
        {
            need++;
        }

        return Normalize(new BigFloat(BigIntSqrt(value.Mantissa << need), (value.Exponent - need) >> 1), precision);
    }

    private static BigFloat Negate(BigFloat value) => new(-value.Mantissa, value.Exponent);

    private static BigFloat ScalePow2(BigFloat value, int shift) =>
        value.Mantissa.IsZero ? value : new BigFloat(value.Mantissa, value.Exponent + shift);

    private static int CompareAbsPow2(BigFloat value, int power)
    {
        if (value.Mantissa.IsZero)
        {
            return -1;
        }

        var magnitude = BigInteger.Abs(value.Mantissa);
        var top = TopBit(magnitude, value.Exponent);
        if (top != power)
        {
            return top > power ? 1 : -1;
        }

        return magnitude.CompareTo(BigInteger.One << (power - value.Exponent));
    }

    private static int CompareWithInt(BigFloat value, int target)
    {
        var right = new BigFloat(new BigInteger(target), 0);
        return AddExact(value, Negate(right)).Mantissa.Sign;
    }

    private static int RoundToInt(BigFloat value)
    {
        if (value.Mantissa.IsZero)
        {
            return 0;
        }

        var negative = value.Mantissa.Sign < 0;
        var magnitude = BigInteger.Abs(value.Mantissa);
        if (value.Exponent >= 0)
        {
            var shifted = (int)(magnitude << value.Exponent);
            return negative ? -shifted : shifted;
        }

        var shift = -value.Exponent;
        var bitLen = (int)magnitude.GetBitLength();
        if (shift > bitLen)
        {
            return 0;
        }

        var rounded = shift == bitLen ? 0 : (int)(magnitude >> shift);
        if ((magnitude & (BigInteger.One << (shift - 1))) != 0)
        {
            rounded++;
        }

        return negative ? -rounded : rounded;
    }

    private static UInt128 Pow2Exact(int exponent)
    {
        if (exponent >= Exp2MaxInt)
        {
            return InfBits;
        }

        if (exponent < MinSubnormalExp)
        {
            return UInt128.Zero;
        }

        return exponent < MinNormalExp
            ? UInt128.One << (exponent - MinSubnormalExp)
            : (UInt128)(exponent + ExponentBias) << FractionBits;
    }

    private static (bool IsInteger, bool IsOdd) ClassifyInteger(UInt128 magnitude)
    {
        if (magnitude >= InfBits)
        {
            return (false, false);
        }

        if (magnitude == UInt128.Zero)
        {
            return (true, false);
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        return (exponent >= 0, exponent == 0 && !mantissa.IsEven);
    }

    // The finite magnitude as an odd integer times a power of two.
    private static BigFloat SplitStripped(UInt128 magnitude)
    {
        var (_, significand, exponent) = UnpackFinite(magnitude);
        var trailingZeros = (int)UInt128.TrailingZeroCount(significand);
        return new BigFloat(significand >> trailingZeros, exponent + trailingZeros);
    }

    private static int TopBit(BigInteger magnitude, int exponent) =>
        exponent + (int)magnitude.GetBitLength() - 1;

    private readonly record struct BigFloat(BigInteger Mantissa, int Exponent);

    private sealed class CachedConstant(int bits, BigInteger value)
    {
        internal int Bits { get; } = bits;

        internal BigInteger Value { get; } = value;
    }
}
