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

    internal static UInt128 Exp(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude >= Pow2Exact(ExpOverflowTop + 1))
        {
            return IsNeg(bits) ? UInt128.Zero : InfBits;
        }

        if (magnitude < Pow2Exact(TinyOneExp))
        {
            return Beside(OneBits, IsNeg(bits), toOdd && magnitude != UInt128.Zero);
        }

        var input = SignedValue(bits);
        return ZivRound(false, work => ExpBigFloat(input, work), toOdd);
    }

    internal static UInt128 Exp2(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude >= Pow2Exact(Exp2OverflowTop + 1))
        {
            return IsNeg(bits) ? UInt128.Zero : InfBits;
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        if (magnitude != UInt128.Zero && exponent >= 0)
        {
            var exactInt = (int)(mantissa << exponent);
            return Pow2Exact(IsNeg(bits) ? -exactInt : exactInt);
        }

        if (magnitude < Pow2Exact(TinyOneExp))
        {
            return Beside(OneBits, IsNeg(bits), toOdd && magnitude != UInt128.Zero);
        }

        var input = SignedValue(bits);
        return ZivRound(false, work => Exp2BigFloat(input, work), toOdd);
    }

    internal static UInt128 Exp10(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude >= Pow2Exact(Exp10OverflowTop + 1))
        {
            return IsNeg(bits) ? UInt128.Zero : InfBits;
        }

        // Here |x| < 2^14, so an integer fits in an int.
        var (mantissa, exponent) = SplitStripped(magnitude);
        if (magnitude != UInt128.Zero && exponent >= 0 && (int)(mantissa << exponent) <= Exp10ExactIntBound)
        {
            var power = BigInteger.Pow(BigTen, (int)(mantissa << exponent));
            return IsNeg(bits) ? RoundReciprocal(false, power, 0, toOdd) : Finish(false, power, 0, sticky: false, toOdd);
        }

        if (magnitude < Pow2Exact(TinyExp10Exp))
        {
            return Beside(OneBits, IsNeg(bits), toOdd && magnitude != UInt128.Zero);
        }

        var input = SignedValue(bits);
        return ZivRound(false, work => ExpBigFloat(Multiply(input, GetLn10(work), work), work), toOdd);
    }

    internal static UInt128 Expm1(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude < Pow2Exact(TinyOneExp))
        {
            return Beside(bits, IsNeg(bits), toOdd && magnitude != UInt128.Zero);
        }

        if (!IsNeg(bits) && magnitude >= Pow2Exact(ExpOverflowTop + 1))
        {
            return InfBits;
        }

        if (IsNeg(bits) && magnitude >= Pow2Exact(Expm1NegSaturateTop + 1))
        {
            return Beside(NegativeOneBits, smaller: true, toOdd && magnitude != InfBits);
        }

        var input = SignedValue(bits);
        return ZivRound(false, work => Expm1BigFloat(input, work), toOdd);
    }

    internal static UInt128 Log(UInt128 bits, bool toOdd = false) => Logarithm(bits, static (_, _) => null, LnBigFloat, toOdd);

    internal static UInt128 Log2(UInt128 bits, bool toOdd = false) =>
        Logarithm(
            bits,
            static (mantissa, exponent) => mantissa.IsOne ? FromInt64(exponent) : null,
            static (input, work) => Divide(LnBigFloat(input, work), GetLn2(work), work),
            toOdd);

    internal static UInt128 Log10(UInt128 bits, bool toOdd = false) =>
        Logarithm(
            bits,
            static (mantissa, exponent) =>
                exponent >= 0 && exponent <= Log10ExactMaxPower && mantissa == BigInteger.Pow(BigFive, exponent)
                    ? FromInt64(exponent)
                    : null,
            static (input, work) => Divide(LnBigFloat(input, work), GetLn10(work), work),
            toOdd);

    internal static UInt128 Log1p(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude < Pow2Exact(TinyOneExp))
        {
            return Beside(bits, !IsNeg(bits), toOdd && magnitude != UInt128.Zero);
        }

        if (IsNeg(bits) && magnitude >= OneBits)
        {
            return magnitude == OneBits ? NegInfBits : QuietNanBits;
        }

        if (magnitude == InfBits)
        {
            return InfBits;
        }

        var input = SignedValue(bits);
        return ZivRound(false, work => Log1pBigFloat(input, work), toOdd);
    }

    internal static UInt128 Pow(UInt128 bitsX, UInt128 bitsY, bool toOdd = false)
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
        return PowSpecial(absX, absY, xNeg, yNeg, yIsInt, sign) ?? PowFiniteNonZero(absX, absY, yNeg, negResult, sign, toOdd);
    }

    internal static UInt128 Sin(UInt128 bits, bool toOdd = false) =>
        (bits & MagnitudeMask) == InfBits
            ? QuietNanBits
            : Odd(bits, smaller: true, static (x, work) => SinCosBigFloat(x.Mantissa, x.Exponent, work).Sin, toOdd);

    internal static UInt128 Cos(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude >= InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude < Pow2Exact(TinyLinearExp))
        {
            return Beside(OneBits, smaller: true, toOdd && magnitude != UInt128.Zero);
        }

        var x = SplitStripped(magnitude);
        return ZivRound(false, work => SinCosBigFloat(x.Mantissa, x.Exponent, work).Cos, toOdd);
    }

    internal static UInt128 Tan(UInt128 bits, bool toOdd = false) =>
        (bits & MagnitudeMask) == InfBits
            ? QuietNanBits
            : Odd(
                bits,
                smaller: false,
                static (x, work) =>
                {
                    var (sinVal, cosVal) = SinCosBigFloat(x.Mantissa, x.Exponent, work);
                    return Divide(sinVal, cosVal, work);
                },
                toOdd);

    internal static UInt128 Asin(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > OneBits)
        {
            return QuietNanBits;
        }

        return magnitude == OneBits ? (bits & SignMask) | HalfPiRounded(toOdd) : Odd(bits, smaller: false, AsinPositive, toOdd);
    }

    internal static UInt128 Acos(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > OneBits)
        {
            return QuietNanBits;
        }

        if (bits == OneBits)
        {
            return UInt128.Zero;
        }

        if (bits == NegativeOneBits)
        {
            return PiRounded(toOdd);
        }

        if (magnitude < Pow2Exact(TinyOneExp))
        {
            return HalfPiRounded(toOdd);
        }

        var negative = IsNeg(bits);
        var xAbs = SplitStripped(magnitude);
        return ZivRound(false, work => AcosBigFloat(xAbs, negative, work), toOdd);
    }

    internal static UInt128 Atan(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        return magnitude >= Pow2Exact(AtanLargeExp + 1) && magnitude <= InfBits
            ? (bits & SignMask) | HalfPiRounded(toOdd)
            : Odd(bits, smaller: true, AtanPositive, toOdd);
    }

    internal static UInt128 Sinh(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        return magnitude >= Pow2Exact(ExpOverflowTop + 1) && magnitude <= InfBits
            ? (bits & SignMask) | InfBits
            : Odd(bits, smaller: false, SinhPositive, toOdd);
    }

    internal static UInt128 Cosh(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude >= Pow2Exact(ExpOverflowTop + 1))
        {
            return InfBits;
        }

        if (magnitude < Pow2Exact(TinyLinearExp))
        {
            return Beside(OneBits, smaller: false, toOdd && magnitude != UInt128.Zero);
        }

        var xAbs = SplitStripped(magnitude);
        return ZivRound(false, work => CoshPositive(xAbs, work), toOdd);
    }

    internal static UInt128 Tanh(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        return magnitude >= Pow2Exact(TanhSaturateTop + 1) && magnitude <= InfBits
            ? (bits & SignMask) | Beside(OneBits, smaller: true, toOdd && magnitude != InfBits)
            : Odd(
                bits,
                smaller: true,
                static (x, work) =>
                {
                    var exp2m1 = Expm1BigFloat(ScalePow2(x, 1), work);
                    return Divide(exp2m1, Add(exp2m1, BigTwo, work), work);
                },
                toOdd);
    }

    internal static UInt128 Asinh(UInt128 bits, bool toOdd = false) =>
        (bits & MagnitudeMask) == InfBits
            ? bits
            : Odd(bits, smaller: true, static (x, work) => AsinhPositive(x, TopBit(x), work), toOdd);

    internal static UInt128 Acosh(UInt128 bits, bool toOdd = false)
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

        var xAbs = SplitStripped(magnitude);
        var top = TopBit(xAbs);
        return ZivRound(false, work => AcoshBigFloat(xAbs, top, work), toOdd);
    }

    internal static UInt128 Atanh(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > OneBits)
        {
            return QuietNanBits;
        }

        return magnitude == OneBits
            ? (bits & SignMask) | InfBits
            : Odd(
                bits,
                smaller: false,
                static (x, work) =>
                {
                    var arg = Divide(ScalePow2(x, 1), AddExact(BigOne, Negate(x)), work);
                    return ScalePow2(Log1pBigFloat(arg, work), -1);
                },
                toOdd);
    }

    internal static UInt128 SinPi(UInt128 bits, bool toOdd = false)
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
        if (exponent >= 0)
        {
            return bits & SignMask;
        }

        // A half-integer: one where the odd mantissa is 1 modulo 4, minus one where it is 3.
        if (exponent == HalfPowerExponent)
        {
            return IsNeg(bits) == ((mantissa & Two) != 0) ? OneBits : NegativeOneBits;
        }

        return ZivRound(IsNeg(bits), work => SinCosPiBigFloat(mantissa, exponent, work).Sin, toOdd);
    }

    internal static UInt128 CosPi(UInt128 bits, bool toOdd = false)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude >= InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude < Pow2Exact(TinyLinearExp))
        {
            return Beside(OneBits, smaller: true, toOdd && magnitude != UInt128.Zero);
        }

        var (mantissa, exponent) = SplitStripped(magnitude);
        if (exponent >= 0)
        {
            return exponent == 0 ? NegativeOneBits : OneBits;
        }

        return exponent == HalfPowerExponent
            ? UInt128.Zero
            : ZivRound(false, work => SinCosPiBigFloat(mantissa, exponent, work).Cos, toOdd);
    }

    // Both arguments are finite and nonzero.
    internal static UInt128 Atan2(UInt128 bitsY, UInt128 bitsX, bool toOdd = false)
    {
        var yAbs = SplitStripped(bitsY & MagnitudeMask);
        var xAbs = SplitStripped(bitsX & MagnitudeMask);
        var xNeg = IsNeg(bitsX);
        return ZivRound(
            IsNeg(bitsY),
            work =>
            {
                var angle = AtanPositive(Divide(yAbs, xAbs, work), work);
                return xNeg ? Add(new BigFloat(GetPi(work), -work), Negate(angle), work) : angle;
            },
            toOdd);
    }

    // Log, Log2 and Log10: the same special values and exact one; only the exact powers and the quotient differ.
    private static UInt128 Logarithm(
        UInt128 bits,
        Func<BigInteger, int, UInt128?> exact,
        Func<BigFloat, int, BigFloat> compute,
        bool toOdd)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude == UInt128.Zero)
        {
            return NegInfBits;
        }

        if (IsNeg(bits))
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

        var input = SplitStripped(magnitude);
        return exact(input.Mantissa, input.Exponent) ?? ZivRound(false, work => compute(input, work), toOdd);
    }

    // NaN gives the canonical NaN and everything below 2^-60, zero included, the argument itself; to odd, a nonzero one goes to the side of the
    // argument where the function lies (smaller: nearer zero). Otherwise the result for |x| takes the sign of x.
    private static UInt128 Odd(UInt128 bits, bool smaller, Func<BigFloat, int, BigFloat> compute, bool toOdd)
    {
        var magnitude = bits & MagnitudeMask;
        if (magnitude > InfBits)
        {
            return QuietNanBits;
        }

        if (magnitude < Pow2Exact(TinyLinearExp))
        {
            return Beside(bits, smaller, toOdd && magnitude != UInt128.Zero);
        }

        var x = SplitStripped(magnitude);
        return ZivRound(IsNeg(bits), work => compute(x, work), toOdd);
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
        var topDiff = TopBit(new BigFloat(mx, ex)) - TopBit(new BigFloat(my, ey));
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

    private static UInt128? PowSpecial(UInt128 absX, UInt128 absY, bool xNeg, bool yNeg, bool yIsInt, UInt128 sign)
    {
        if (absY == InfBits)
        {
            if (absX == OneBits)
            {
                return OneBits;
            }

            return (absX > OneBits) != yNeg ? InfBits : UInt128.Zero;
        }

        if (absX == InfBits || absX == UInt128.Zero)
        {
            return sign | ((absX == InfBits) != yNeg ? InfBits : UInt128.Zero);
        }

        if (xNeg && !yIsInt)
        {
            return QuietNanBits;
        }

        return absX == OneBits ? sign | OneBits : null;
    }

    private static UInt128 PowFiniteNonZero(UInt128 absX, UInt128 absY, bool yNeg, bool negResult, UInt128 sign, bool toOdd)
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
            return sign | SqrtBits(mx, ex, toOdd);
        }

        if (ey >= 0 && ey <= PowExactIntMaxShift && (int)my.GetBitLength() + ey <= PowExactIntMaxBitLength)
        {
            var n = (int)(my << ey);
            if (n <= PowExactIntBound)
            {
                return PowExactInt(mx, ex, n, yNeg, negResult, sign, toOdd);
            }
        }

        var xVal = new BigFloat(mx, ex);
        var yVal = new BigFloat(yNeg ? -my : my, ey);
        return PowGeneral(xVal, yVal, negResult, sign, toOdd);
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

    private static UInt128 Pow2FromBigInteger(BigInteger exponent) =>
        Pow2Exact((int)BigInteger.Clamp(exponent, HalfMinSubnormalExp, Exp2MaxInt));

    private static UInt128 PowExactInt(BigInteger mx, int ex, int count, bool yNeg, bool negResult, UInt128 sign, bool toOdd)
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

            return Finish(negResult, BigInteger.Pow(mx, count), ex * count, sticky: false, toOdd);
        }

        if (-count * (ex + bitLen) > PowIntLogHighBound)
        {
            return sign | InfBits;
        }

        if (-count * (ex + bitLen - 1) < PowIntLogLowBound)
        {
            return sign;
        }

        return RoundReciprocal(negResult, BigInteger.Pow(mx, count), ex * count, toOdd);
    }

    private static UInt128 PowGeneral(BigFloat xVal, BigFloat yVal, bool negResult, UInt128 sign, bool toOdd)
    {
        var precision = InitialPrecision;
        while (true)
        {
            var work = precision + PowExtraGuardBits;
            var product = Multiply(yVal, LnBigFloat(xVal, work), work);
            var top = TopBit(product);
            if (top > ExpOverflowTop)
            {
                return product.Mantissa.Sign < 0 ? sign : sign | InfBits;
            }

            if (top < TinyOneExp)
            {
                return sign | Beside(OneBits, product.Mantissa.Sign < 0, toOdd);
            }

            if (TryRound(negResult, ExpBigFloat(product, work), PowErrorBits, toOdd, out var rounded))
            {
                return rounded;
            }

            precision *= Two;
        }
    }

    private static BigFloat AsinPositive(BigFloat xAbs, int precision)
    {
        var arg = Divide(xAbs, SqrtOneMinusSquare(xAbs, precision), precision);
        return AtanPositive(arg, precision);
    }

    private static BigFloat AcosBigFloat(BigFloat xAbs, bool negative, int precision)
    {
        if (negative)
        {
            return Add(GetHalfPi(precision), AsinPositive(xAbs, precision), precision);
        }

        var arg = Divide(SqrtOneMinusSquare(xAbs, precision), xAbs, precision);
        return AtanPositive(arg, precision);
    }

    private static BigFloat SqrtOneMinusSquare(BigFloat x, int precision) =>
        SqrtBigFloat(Multiply(AddExact(BigOne, Negate(x)), AddExact(BigOne, x), precision), precision);

    private static BigFloat SinhPositive(BigFloat xAbs, int precision)
    {
        if (AddExact(xAbs, new BigFloat(-precision, 0)).Mantissa.Sign >= 0)
        {
            return ExpBigFloat(Add(xAbs, Negate(GetLn2(precision)), precision), precision);
        }

        var expm1 = Expm1BigFloat(xAbs, precision);
        var sum = Add(expm1, Divide(expm1, Add(BigOne, expm1, precision), precision), precision);
        return ScalePow2(sum, -1);
    }

    private static BigFloat CoshPositive(BigFloat xAbs, int precision)
    {
        if (AddExact(xAbs, new BigFloat(-precision, 0)).Mantissa.Sign >= 0)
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
        var floor = TopBit(sum) - precision - SeriesStopMargin;
        var n = 1;
        while (!term.Mantissa.IsZero)
        {
            n++;
            term = Divide(Multiply(term, input, precision), new BigFloat(new BigInteger(n), 0), precision);
            if (term.Mantissa.IsZero || TopBit(term) < floor)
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
        return Add(expPart, ScalePow2(OddPowerSeries(z, alternating: false, precision), 1), precision);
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
            return ScalePow2(OddPowerSeries(z, alternating: false, precision), 1);
        }

        return LnBigFloat(Add(BigOne, input, precision), precision);
    }

    private static (BigFloat Sin, BigFloat Cos) SinCosBigFloat(BigInteger xMag, int xExp, int precision)
    {
        var (quadrant, reduced, remNeg) = ReduceHalfPi(xMag, xExp, precision);
        var (sinR, cosR) = SinCosReduced(reduced, precision);
        if (remNeg)
        {
            sinR = Negate(sinR);
        }

        return Rotate(quadrant, sinR, cosR);
    }

    // Sine and cosine of the angle plus quadrant quarter turns.
    private static (BigFloat Sin, BigFloat Cos) Rotate(int quadrant, BigFloat sin, BigFloat cos) =>
        quadrant switch
        {
            0 => (sin, cos),
            QuadrantOne => (cos, Negate(sin)),
            Two => (Negate(sin), Negate(cos)),
            _ => (Negate(cos), sin),
        };

    // Sine and cosine of pi * xMag * 2^xExp for odd xMag and xExp <= -2: reduced modulo 2 to the nearest half exactly, on integers.
    private static (BigFloat Sin, BigFloat Cos) SinCosPiBigFloat(BigInteger xMag, int xExp, int precision)
    {
        var halfShift = -xExp - 1;
        var residue = xMag & ((BigInteger.One << (halfShift + Two)) - BigInteger.One);
        var halves = (residue + (BigInteger.One << (halfShift - 1))) >> halfShift;
        var offset = residue - (halves << halfShift);
        var angle = Normalize(new BigFloat(GetPi(precision) * BigInteger.Abs(offset), xExp - precision), precision);
        var (sin, cos) = SinCosReduced(angle, precision);
        return Rotate((int)(halves & Three), offset.Sign < 0 ? Negate(sin) : sin, cos);
    }

    private static (int Quadrant, BigFloat ReducedAbs, bool Negative) ReduceHalfPi(BigInteger xMag, int xExp, int precision)
    {
        var mag = Math.Max(0, TopBit(new BigFloat(xMag, xExp)));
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
        var sinVal = FactorialSeries(angle, angleSquared, 1, precision);
        var cosVal = FactorialSeries(BigOne, angleSquared, 0, precision);
        return (sinVal, cosVal);
    }

    // The alternating series first - first x^2 / ((order+1)(order+2)) + ...: the sine from the angle (order 1), the cosine from one (order 0).
    private static BigFloat FactorialSeries(BigFloat first, BigFloat squared, int order, int precision)
    {
        var term = first;
        var sum = term;
        var floor = TopBit(sum) - precision - SeriesStopMargin;
        while (!term.Mantissa.IsZero)
        {
            var divisor = new BigInteger(order + 1) * new BigInteger(order + Two);
            term = Divide(Multiply(term, squared, precision), new BigFloat(divisor, 0), precision);
            if (term.Mantissa.IsZero || TopBit(term) < floor)
            {
                break;
            }

            term = Negate(term);
            order += Two;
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

        var result = ScalePow2(OddPowerSeries(value, alternating: true, precision), halvings);
        return invert ? Add(GetHalfPi(precision), Negate(result), precision) : result;
    }

    // The sum of value^n / n over the odd n: atanh, or atan with alternating signs.
    private static BigFloat OddPowerSeries(BigFloat value, bool alternating, int precision)
    {
        var squared = Multiply(value, value, precision);
        var power = Normalize(value, precision);
        var sum = power;
        var floor = TopBit(sum) - precision - SeriesStopMargin;
        var n = 1;
        var negate = false;
        while (!power.Mantissa.IsZero)
        {
            power = Multiply(power, squared, precision);
            if (power.Mantissa.IsZero || TopBit(power) < floor)
            {
                break;
            }

            n += Two;
            negate = alternating && !negate;
            var term = Divide(power, new BigFloat(new BigInteger(n), 0), precision);
            sum = Add(sum, negate ? Negate(term) : term, precision);
        }

        return sum;
    }

    // Every computed result is rounded here: to nearest, or to odd at the same 113 bits, which then narrows to a correctly rounded double.
    // A magnitude with sticky set has more than 113 bits.
    private static UInt128 Finish(bool negative, BigInteger magnitude, long exponent, bool sticky, bool toOdd)
    {
        if (!toOdd)
        {
            return Round(negative, magnitude, exponent, sticky);
        }

        var quantum = Math.Max(exponent + magnitude.GetBitLength() - PrecisionBits, MinSubnormalExp);
        var shift = (int)(quantum - exponent);
        var kept = shift >= 0 ? magnitude >> shift : magnitude << -shift;
        if (sticky || (kept << shift) != magnitude)
        {
            kept |= BigInteger.One;
        }

        return Round(negative, kept, quantum, sticky: false);
    }

    // The result to odd when it lies strictly beside value, nearer zero if smaller; value itself when not asked for.
    private static UInt128 Beside(UInt128 value, bool smaller, bool toOdd)
    {
        if (!toOdd)
        {
            return value;
        }

        return (smaller ? value - UInt128.One : value) | UInt128.One;
    }

    // Doubles the precision until both ends of the error bracket round to the same bits; negate flips the sign of the value.
    private static UInt128 ZivRound(bool negate, Func<int, BigFloat> compute, bool toOdd)
    {
        var precision = InitialPrecision;
        while (true)
        {
            var value = compute(precision + ExtraGuardBits);
            if (TryRound((value.Mantissa.Sign < 0) != negate, value, DefaultErrorBits, toOdd, out var rounded))
            {
                return rounded;
            }

            precision *= Two;
        }
    }

    // Both roundings are monotonic, so equal bits at both ends hold for every value between them.
    private static bool TryRound(bool negative, BigFloat value, int errorBits, bool toOdd, out UInt128 result)
    {
        var magnitude = BigInteger.Abs(value.Mantissa);
        var error = BigInteger.One << errorBits;
        var low = magnitude > error ? magnitude - error : BigInteger.Zero;
        var high = magnitude + error;
        var roundedLow = Finish(negative, low, value.Exponent, sticky: false, toOdd);
        var roundedHigh = Finish(negative, high, value.Exponent, sticky: false, toOdd);
        if (roundedLow == roundedHigh)
        {
            result = roundedLow;
            return true;
        }

        result = UInt128.Zero;
        return false;
    }

    private static UInt128 RoundReciprocal(bool negative, BigInteger denominator, int exponent, bool toOdd)
    {
        var shift = (int)denominator.GetBitLength() + PrecisionBits + DivisionGuardBits;
        var quotient = BigInteger.DivRem(BigInteger.One << shift, denominator, out var remainder);
        return Finish(negative, quotient, -exponent - shift, !remainder.IsZero, toOdd);
    }

    private static UInt128 SqrtBits(BigInteger mantissa, int exponent, bool toOdd = false)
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
        return Finish(false, root, (exponent - need) >> 1, root * root != scaled, toOdd);
    }

    private static bool TryExactSqrt(BigInteger value, out BigInteger root)
    {
        root = BigIntSqrt(value);
        return root * root == value;
    }

    private static UInt128 PiRounded(bool toOdd) =>
        Finish(false, GetPi(InitialPrecision), -InitialPrecision, sticky: true, toOdd);

    private static UInt128 HalfPiRounded(bool toOdd) =>
        Finish(false, GetPi(InitialPrecision), -(InitialPrecision + 1), sticky: true, toOdd);

    private static BigFloat GetHalfPi(int precision) =>
        new(GetPi(precision), -(precision + 1));

    private static BigInteger GetPi(int bits) =>
        Cached(ref _cachedPi, bits, Math.Max(bits, InitialPiBits), static guarded =>
            (MachinPrimaryScale * InverseSeries(MachinPrimaryDivisor, guarded, alternating: true))
            - (MachinSecondaryScale * InverseSeries(MachinSecondaryDivisor, guarded, alternating: true)));

    private static BigFloat GetLn2(int precision) =>
        new(Cached(ref _cachedLn2, precision, precision, static guarded =>
            Two * InverseSeries(Ln2AtanhDivisor, guarded, alternating: false)), -precision);

    private static BigFloat GetLn10(int precision) =>
        new(Cached(ref _cachedLn10, precision, precision, static guarded =>
            (Ln2ScaleForLn10 * InverseSeries(Ln2AtanhDivisor, guarded, alternating: false))
            + (Two * InverseSeries(Ln10AtanhDivisor, guarded, alternating: false))), -precision);

    // A constant in fixed point with at least the asked bits; a new one is computed to target bits plus guard bits.
    private static BigInteger Cached(ref CachedConstant cache, int bits, int target, Func<int, BigInteger> compute)
    {
        var current = Volatile.Read(ref cache);
        if (current.Bits >= bits)
        {
            return current.Value >> (current.Bits - bits);
        }

        var value = compute(target + ConstantGuardBits) >> ConstantGuardBits;
        Volatile.Write(ref cache, new CachedConstant(target, value));
        return value >> (target - bits);
    }

    // atanh(1 / divisor), or atan(1 / divisor) with alternating signs, in fixed point.
    private static BigInteger InverseSeries(int divisor, int fractionBits, bool alternating)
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
            negate = alternating && !negate;
            var step = term / n;
            sum = negate ? sum - step : sum + step;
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

        var leftTop = TopBit(left);
        var rightTop = TopBit(right);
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
        var top = TopBit(value);
        if (top != power)
        {
            return top > power ? 1 : -1;
        }

        return magnitude.CompareTo(BigInteger.One << (power - value.Exponent));
    }

    // Nearest integer, halves away from zero.
    private static int RoundToInt(BigFloat value)
    {
        var magnitude = BigInteger.Abs(value.Mantissa);
        var rounded = (int)(value.Exponent >= 0
            ? magnitude << value.Exponent
            : (magnitude + (BigInteger.One << (-value.Exponent - 1))) >> -value.Exponent);
        return value.Mantissa.Sign < 0 ? -rounded : rounded;
    }

    private static BigFloat SignedValue(UInt128 bits)
    {
        var value = SplitStripped(bits & MagnitudeMask);
        return IsNeg(bits) ? Negate(value) : value;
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

    private static int TopBit(BigFloat value) =>
        value.Exponent + (int)BigInteger.Abs(value.Mantissa).GetBitLength() - 1;

    private readonly record struct BigFloat(BigInteger Mantissa, int Exponent);

    private sealed class CachedConstant(int bits, BigInteger value)
    {
        internal int Bits { get; } = bits;

        internal BigInteger Value { get; } = value;
    }
}
