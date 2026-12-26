using System.Numerics;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Software IEEE 754 binary128 arithmetic, rounding, remainder, and conversion routines using UInt128 and BigInteger.</summary>
internal static class Float128Operations
{
    // UGG override: UGG7001
    // Why: these are the fixed IEEE 754 binary128 format constants (1 sign, 15 exponent, 112 fraction bits), exponent mask, and half-minimum-subnormal underflow cutoff; .NET has no binary128 type to read them from.
    internal const int
        FractionBits = 112,
        PrecisionBits = FractionBits + 1,
        ExponentBits = 15,
        ExponentBias = 16383,
        MinNormalExp = -16382,
        MaxNormalExp = 16383,
        MinSubnormalExp = MinNormalExp - FractionBits,
        HalfMinSubnormalExp = MinSubnormalExp - 1,
        ExponentMask = (1 << ExponentBits) - 1;

    // UGG override: UGG7001
    // Why: these are the fixed binary16 and bfloat16 format bounds used for single-step narrowing conversions without intermediate float/double rounding.
    private const int
        HalfFractionBits = 10,
        HalfExponentBits = 5,
        HalfMinNormalExp = -14,
        HalfMaxNormalExp = 15,
        BFloat16FractionBits = 7,
        BFloat16ExponentBits = 8,
        BFloat16MinNormalExp = -126,
        BFloat16MaxNormalExp = 127;

    private const int BitsPerUInt64 = sizeof(ulong) * 8;

    // UGG override: UGG7001
    // Why: these guard counts ensure at least 116 quotient bits and 121 square-root bits before rounding with a sticky bit to binary128's 113-bit significand.
    private const int
        SqrtExtraBits = 120,
        DivExtraBits = 3;

    private static readonly int BitsPerUInt128 = Unsafe.SizeOf<UInt128>() * 8;
    private static readonly UInt128 SignMask = UInt128.One << (FractionBits + ExponentBits);
    private static readonly UInt128 MagnitudeMask = SignMask - UInt128.One;
    private static readonly UInt128 FractionMask = (UInt128.One << FractionBits) - UInt128.One;
    private static readonly UInt128 HiddenBit = UInt128.One << FractionBits;
    private static readonly UInt128 InfBits = (UInt128)ExponentMask << FractionBits;
    private static readonly UInt128 NegInfBits = SignMask | InfBits;
    private static readonly UInt128 QuietNanBits = InfBits | (UInt128.One << (FractionBits - 1));
    private static readonly UInt128 OneBits = (UInt128)ExponentBias << FractionBits;
    private static readonly UInt128 NegZeroBits = SignMask;
    private static readonly BigInteger UInt64Mask = ulong.MaxValue;

    private enum IntRoundMode
    {
        Ceil,
        Floor,
        Trunc,
        NearestEven,
        NearestAway,
    }

    internal static bool IsNeg(UInt128 bits) => (bits & SignMask) != UInt128.Zero;

    internal static bool IsNan(UInt128 bits) => (bits & MagnitudeMask) > InfBits;

    internal static bool IsInf(UInt128 bits) => (bits & MagnitudeMask) == InfBits;

    internal static bool IsZero(UInt128 bits) => (bits & MagnitudeMask) == UInt128.Zero;

    internal static bool IsFinite(UInt128 bits) => (bits & MagnitudeMask) < InfBits;

    internal static UInt128 Negate(UInt128 bits) => bits ^ SignMask;

    internal static UInt128 Fabs(UInt128 bits) => bits & MagnitudeMask;

    internal static UInt128 Copysign(UInt128 x, UInt128 y) => (x & MagnitudeMask) | (y & SignMask);

    internal static UInt128 One => OneBits;

    internal static bool EqualsDotNet(UInt128 left, UInt128 right)
    {
        if (IsNan(left) && IsNan(right))
        {
            return true;
        }

        if (IsZero(left) && IsZero(right))
        {
            return true;
        }

        return left == right;
    }

    internal static int GetHashCodeDotNet(UInt128 bits)
    {
        if (IsNan(bits))
        {
            return QuietNanBits.GetHashCode();
        }

        if (IsZero(bits))
        {
            return UInt128.Zero.GetHashCode();
        }

        return bits.GetHashCode();
    }

    internal static int CompareOrdered(UInt128 left, UInt128 right)
    {
        if (IsZero(left) && IsZero(right))
        {
            return 0;
        }

        var leftNeg = IsNeg(left);
        var rightNeg = IsNeg(right);
        if (leftNeg != rightNeg)
        {
            return leftNeg ? -1 : 1;
        }

        var leftMag = left & MagnitudeMask;
        var rightMag = right & MagnitudeMask;
        if (leftMag == rightMag)
        {
            return 0;
        }

        if (leftNeg)
        {
            return leftMag > rightMag ? -1 : 1;
        }

        return leftMag < rightMag ? -1 : 1;
    }

    internal static UInt128 FromInt64(long value)
    {
        if (value < 0)
        {
            return FromUInt128(negative: true, unchecked(0UL - (ulong)value));
        }

        return FromUInt128(negative: false, (ulong)value);
    }

    internal static UInt128 FromUInt64(ulong value) => FromUInt128(negative: false, value);

    internal static UInt128 FromInt128(Int128 value)
    {
        var raw = (UInt128)value;
        if (Int128.IsNegative(value))
        {
            return FromUInt128(negative: true, unchecked(UInt128.Zero - raw));
        }

        return FromUInt128(negative: false, raw);
    }

    internal static UInt128 FromUInt128(bool negative, UInt128 magnitude)
    {
        var sign = negative ? SignMask : UInt128.Zero;
        if (magnitude == UInt128.Zero)
        {
            return sign;
        }

        var bitLen = BitsPerUInt128 - (int)UInt128.LeadingZeroCount(magnitude);
        var field = (ulong)(ExponentBias + bitLen - 1);
        if (bitLen <= PrecisionBits)
        {
            var exactMantissa = (magnitude << (PrecisionBits - bitLen)) & FractionMask;
            return sign | ((UInt128)field << FractionBits) | exactMantissa;
        }

        var shift = bitLen - PrecisionBits;
        var kept = magnitude >> shift;
        var half = ((magnitude >> (shift - 1)) & UInt128.One) != UInt128.Zero;
        var rest = (magnitude & ((UInt128.One << (shift - 1)) - UInt128.One)) != UInt128.Zero;
        if (half && (rest || (kept & UInt128.One) != UInt128.Zero))
        {
            kept++;
        }

        if (kept == (UInt128.One << PrecisionBits))
        {
            field++;
            kept = HiddenBit;
        }

        return sign | ((UInt128)field << FractionBits) | (kept & FractionMask);
    }

    internal static UInt128 FromDouble(double value)
    {
        if (double.IsNaN(value))
        {
            return QuietNanBits;
        }

        var negative = double.IsNegative(value);
        if (double.IsInfinity(value))
        {
            return negative ? NegInfBits : InfBits;
        }

        var (_, sig, exp) = ExactRounding.Split(value);
        if (sig == 0UL)
        {
            return negative ? NegZeroBits : UInt128.Zero;
        }

        var bitLen = BitsPerUInt64 - BitOperations.LeadingZeroCount(sig);
        var field = (ulong)(ExponentBias + exp + bitLen - 1);
        var mantissa = ((UInt128)sig << (PrecisionBits - bitLen)) & FractionMask;
        return (negative ? SignMask : UInt128.Zero) | ((UInt128)field << FractionBits) | mantissa;
    }

    internal static double ToDouble(UInt128 bits)
    {
        if (IsNan(bits))
        {
            return double.NaN;
        }

        var negative = IsNeg(bits);
        if (IsInf(bits))
        {
            return negative ? double.NegativeInfinity : double.PositiveInfinity;
        }

        var (_, sig, exp) = UnpackFinite(bits);
        return ExactRounding.ToDouble(negative, sig, exp, sticky: false, ExactRounding.Mode.NearestEven);
    }

    internal static float ToSingle(UInt128 bits)
    {
        if (IsNan(bits))
        {
            return float.NaN;
        }

        var negative = IsNeg(bits);
        if (IsInf(bits))
        {
            return negative ? float.NegativeInfinity : float.PositiveInfinity;
        }

        var (_, sig, exp) = UnpackFinite(bits);
        return ExactRounding.ToSingle(negative, sig, exp, sticky: false, ExactRounding.Mode.NearestEven);
    }

    internal static Half ToHalf(UInt128 bits)
    {
        if (IsNan(bits))
        {
            return Half.NaN;
        }

        var rounded = RoundToSmallFloat(bits, HalfFractionBits, HalfExponentBits, HalfMinNormalExp, HalfMaxNormalExp);
        return BitConverter.UInt16BitsToHalf(rounded);
    }

    internal static BFloat16 ToBFloat16(UInt128 bits)
    {
        if (IsNan(bits))
        {
            return new BFloat16(SmallFloatRounding.BFloat16CanonicalNan);
        }

        var rounded = RoundToSmallFloat(bits, BFloat16FractionBits, BFloat16ExponentBits, BFloat16MinNormalExp, BFloat16MaxNormalExp);
        return new BFloat16(rounded);
    }

    internal static Int128 ToInt128(UInt128 bits)
    {
        if (IsNan(bits) || IsZero(bits))
        {
            return Int128.Zero;
        }

        var negative = IsNeg(bits);
        if (IsInf(bits))
        {
            return negative ? Int128.MinValue : Int128.MaxValue;
        }

        var (_, sig, exp) = UnpackFinite(bits);
        var bitLen = BitsPerUInt128 - (int)UInt128.LeadingZeroCount(sig);
        var msbExp = exp + bitLen - 1;
        if (msbExp < 0)
        {
            return Int128.Zero;
        }

        if (msbExp >= BitsPerUInt128 - 1)
        {
            return negative ? Int128.MinValue : Int128.MaxValue;
        }

        var magnitude = exp >= 0 ? sig << exp : sig >> -exp;
        return negative ? unchecked(-(Int128)magnitude) : (Int128)magnitude;
    }

    internal static UInt128 ToUInt128(UInt128 bits)
    {
        if (IsNan(bits) || IsZero(bits) || IsNeg(bits))
        {
            return UInt128.Zero;
        }

        if (IsInf(bits))
        {
            return UInt128.MaxValue;
        }

        var (_, sig, exp) = UnpackFinite(bits);
        var bitLen = BitsPerUInt128 - (int)UInt128.LeadingZeroCount(sig);
        var msbExp = exp + bitLen - 1;
        if (msbExp < 0)
        {
            return UInt128.Zero;
        }

        if (msbExp >= BitsPerUInt128)
        {
            return UInt128.MaxValue;
        }

        return exp >= 0 ? sig << exp : sig >> -exp;
    }

    internal static long ToSignedClamped(UInt128 bits, long min, long max)
    {
        var value = ToInt128(bits);
        if (value < min)
        {
            return min;
        }

        if (value > max)
        {
            return max;
        }

        return (long)value;
    }

    internal static ulong ToUnsignedClamped(UInt128 bits, ulong max)
    {
        var value = ToUInt128(bits);
        return value > max ? max : (ulong)value;
    }

    internal static UInt128 Add(UInt128 x, UInt128 y)
    {
        if (IsNan(x) || IsNan(y))
        {
            return QuietNanBits;
        }

        if (IsInf(x))
        {
            return IsInf(y) && x != y ? QuietNanBits : x;
        }

        if (IsInf(y))
        {
            return y;
        }

        var (sx, mx, ex) = UnpackFinite(x);
        var (sy, my, ey) = UnpackFinite(y);
        if (mx == UInt128.Zero && my == UInt128.Zero)
        {
            return sx && sy ? NegZeroBits : UInt128.Zero;
        }

        var baseExp = Math.Min(ex, ey);
        var termX = UInt128ToBig(mx) << (ex - baseExp);
        if (sx)
        {
            termX = -termX;
        }

        var termY = UInt128ToBig(my) << (ey - baseExp);
        if (sy)
        {
            termY = -termY;
        }

        var sum = termX + termY;
        if (sum.IsZero)
        {
            return UInt128.Zero;
        }

        return Round(sum.Sign < 0, BigInteger.Abs(sum), baseExp, sticky: false);
    }

    internal static UInt128 Sub(UInt128 x, UInt128 y) => Add(x, Negate(y));

    internal static UInt128 Mul(UInt128 x, UInt128 y)
    {
        var neg = IsNeg(x) ^ IsNeg(y);
        if (IsNan(x) || IsNan(y))
        {
            return QuietNanBits;
        }

        if (IsInf(x) || IsInf(y))
        {
            return IsZero(x) || IsZero(y) ? QuietNanBits : (neg ? NegInfBits : InfBits);
        }

        var (_, mx, ex) = UnpackFinite(x);
        var (_, my, ey) = UnpackFinite(y);
        if (mx == UInt128.Zero || my == UInt128.Zero)
        {
            return neg ? NegZeroBits : UInt128.Zero;
        }

        var product = UInt128ToBig(mx) * UInt128ToBig(my);
        return Round(neg, product, (long)ex + ey, sticky: false);
    }

    internal static UInt128 Div(UInt128 x, UInt128 y)
    {
        var neg = IsNeg(x) ^ IsNeg(y);
        if (IsNan(x) || IsNan(y) || (IsInf(x) && IsInf(y)) || (IsZero(x) && IsZero(y)))
        {
            return QuietNanBits;
        }

        if (IsInf(x) || IsZero(y))
        {
            return neg ? NegInfBits : InfBits;
        }

        if (IsInf(y) || IsZero(x))
        {
            return neg ? NegZeroBits : UInt128.Zero;
        }

        var (_, mx, ex) = UnpackFinite(x);
        var (_, my, ey) = UnpackFinite(y);
        var num = UInt128ToBig(mx);
        var den = UInt128ToBig(my);
        var shift = (int)Math.Max(0L, den.GetBitLength() - num.GetBitLength() + PrecisionBits + DivExtraBits);
        var quotient = BigInteger.DivRem(num << shift, den, out var remainder);
        return Round(neg, quotient, (long)ex - ey - shift, sticky: !remainder.IsZero);
    }

    internal static UInt128 Sqrt(UInt128 x)
    {
        if (IsNan(x))
        {
            return QuietNanBits;
        }

        if (IsZero(x))
        {
            return x;
        }

        if (IsNeg(x))
        {
            return QuietNanBits;
        }

        if (IsInf(x))
        {
            return x;
        }

        var (_, mx, ex) = UnpackFinite(x);
        var parity = ex & 1;
        var scaled = (UInt128ToBig(mx) << parity) << (2 * SqrtExtraBits);
        var root = BigIntSqrt(scaled);
        var exact = root * root == scaled;
        return Round(negative: false, root, ((ex - parity) / 2) - SqrtExtraBits, sticky: !exact);
    }

    internal static UInt128 Fma(UInt128 x, UInt128 y, UInt128 z)
    {
        var prodNeg = IsNeg(x) ^ IsNeg(y);
        if (IsNan(x) || IsNan(y) || IsNan(z))
        {
            return QuietNanBits;
        }

        if (IsInf(x) || IsInf(y))
        {
            if (IsZero(x) || IsZero(y) || (IsInf(z) && IsNeg(z) != prodNeg))
            {
                return QuietNanBits;
            }

            return prodNeg ? NegInfBits : InfBits;
        }

        if (IsInf(z))
        {
            return z;
        }

        return FmaFinite(x, y, z, prodNeg);
    }

    internal static UInt128 Fmod(UInt128 x, UInt128 y) => RemainderCore(x, y, nearestEven: false);

    internal static UInt128 Remainder(UInt128 x, UInt128 y) => RemainderCore(x, y, nearestEven: true);

    internal static UInt128 Fmax(UInt128 x, UInt128 y)
    {
        if (IsNan(x))
        {
            return IsNan(y) ? QuietNanBits : y;
        }

        if (IsNan(y))
        {
            return x;
        }

        if (IsZero(x) && IsZero(y))
        {
            return x & y;
        }

        return CompareOrdered(x, y) > 0 ? x : y;
    }

    internal static UInt128 Fmin(UInt128 x, UInt128 y)
    {
        if (IsNan(x))
        {
            return IsNan(y) ? QuietNanBits : y;
        }

        if (IsNan(y))
        {
            return x;
        }

        if (IsZero(x) && IsZero(y))
        {
            return x | y;
        }

        return CompareOrdered(x, y) < 0 ? x : y;
    }

    internal static UInt128 Fdim(UInt128 x, UInt128 y)
    {
        if (IsNan(x) || IsNan(y))
        {
            return QuietNanBits;
        }

        return CompareOrdered(x, y) > 0 ? Sub(x, y) : UInt128.Zero;
    }

    internal static UInt128 Ceil(UInt128 x) => RoundToIntegral(x, IntRoundMode.Ceil);

    internal static UInt128 Floor(UInt128 x) => RoundToIntegral(x, IntRoundMode.Floor);

    internal static UInt128 Trunc(UInt128 x) => RoundToIntegral(x, IntRoundMode.Trunc);

    internal static UInt128 Rint(UInt128 x) => RoundToIntegral(x, IntRoundMode.NearestEven);

    internal static UInt128 RoundAway(UInt128 x) => RoundToIntegral(x, IntRoundMode.NearestAway);

    internal static UInt128 Frexp(UInt128 x, out int nptr)
    {
        if (IsNan(x) || IsInf(x) || IsZero(x))
        {
            nptr = 0;
            return x;
        }

        var (negative, sig, exp) = UnpackFinite(x);
        var bitLen = BitsPerUInt128 - (int)UInt128.LeadingZeroCount(sig);
        nptr = exp + bitLen;
        var mantissa = (sig << (PrecisionBits - bitLen)) & FractionMask;
        return (negative ? SignMask : UInt128.Zero) | ((UInt128)(ExponentBias - 1) << FractionBits) | mantissa;
    }

    internal static UInt128 Ldexp(UInt128 x, int exp)
    {
        if (IsNan(x) || IsInf(x) || IsZero(x))
        {
            return x;
        }

        var (negative, sig, curExp) = UnpackFinite(x);
        var bitLen = BitsPerUInt128 - (int)UInt128.LeadingZeroCount(sig);
        var newExp = (long)curExp + exp;
        var msbExp = newExp + bitLen - 1;
        if (msbExp > MaxNormalExp)
        {
            return negative ? NegInfBits : InfBits;
        }

        if (msbExp < HalfMinSubnormalExp)
        {
            return negative ? NegZeroBits : UInt128.Zero;
        }

        return Round(negative, UInt128ToBig(sig), newExp, sticky: false);
    }

    internal static UInt128 Modf(UInt128 x, out UInt128 iptr)
    {
        if (IsNan(x))
        {
            iptr = QuietNanBits;
            return QuietNanBits;
        }

        if (IsInf(x))
        {
            iptr = x;
            return x & SignMask;
        }

        iptr = Trunc(x);
        if ((x & MagnitudeMask) == (iptr & MagnitudeMask))
        {
            return x & SignMask;
        }

        return Sub(x, iptr);
    }

    internal static int Ilogb(UInt128 x)
    {
        if (IsNan(x) || IsZero(x))
        {
            return int.MinValue;
        }

        if (IsInf(x))
        {
            return int.MaxValue;
        }

        var (_, sig, exp) = UnpackFinite(x);
        var bitLen = BitsPerUInt128 - (int)UInt128.LeadingZeroCount(sig);
        return exp + bitLen - 1;
    }

    internal static int Isnan(UInt128 x) => IsNan(x) ? 1 : 0;

    internal static int Isunordered(UInt128 x, UInt128 y) => IsNan(x) || IsNan(y) ? 1 : 0;

    private static (bool Negative, UInt128 Significand, int Exponent) UnpackFinite(UInt128 bits)
    {
        var expField = (int)((bits >> FractionBits) & (uint)ExponentMask);
        var frac = bits & FractionMask;
        if (expField == 0)
        {
            return (IsNeg(bits), frac, MinSubnormalExp);
        }

        return (IsNeg(bits), frac | HiddenBit, MinSubnormalExp + expField - 1);
    }

    private static UInt128 FmaFinite(UInt128 x, UInt128 y, UInt128 z, bool prodNeg)
    {
        var (_, mx, ex) = UnpackFinite(x);
        var (_, my, ey) = UnpackFinite(y);
        var (sz, mz, ez) = UnpackFinite(z);
        if (mx == UInt128.Zero || my == UInt128.Zero)
        {
            if (mz == UInt128.Zero)
            {
                return prodNeg && sz ? NegZeroBits : UInt128.Zero;
            }

            return z;
        }

        var prod = UInt128ToBig(mx) * UInt128ToBig(my);
        var prodExp = (long)ex + ey;
        if (mz == UInt128.Zero)
        {
            return Round(prodNeg, prod, prodExp, sticky: false);
        }

        var baseExp = Math.Min(prodExp, ez);
        var alignedProd = prod << (int)(prodExp - baseExp);
        if (prodNeg)
        {
            alignedProd = -alignedProd;
        }

        var alignedZ = UInt128ToBig(mz) << (int)(ez - baseExp);
        if (sz)
        {
            alignedZ = -alignedZ;
        }

        var sum = alignedProd + alignedZ;
        if (sum.IsZero)
        {
            return UInt128.Zero;
        }

        return Round(sum.Sign < 0, BigInteger.Abs(sum), baseExp, sticky: false);
    }

    private static UInt128 RemainderCore(UInt128 x, UInt128 y, bool nearestEven)
    {
        if (IsNan(x) || IsNan(y) || IsInf(x) || IsZero(y))
        {
            return QuietNanBits;
        }

        if (IsInf(y) || IsZero(x))
        {
            return x;
        }

        var (sx, mx, ex) = UnpackFinite(x);
        var (_, my, ey) = UnpackFinite(y);
        var baseExp = Math.Min(ex, ey);
        var a = UInt128ToBig(mx) << (ex - baseExp);
        var b = UInt128ToBig(my) << (ey - baseExp);
        var quotient = BigInteger.DivRem(a, b, out var remainder);
        var resNeg = sx;
        if (nearestEven && !remainder.IsZero)
        {
            var twoRem = remainder << 1;
            if (twoRem > b || (twoRem == b && !quotient.IsEven))
            {
                remainder = b - remainder;
                resNeg = !sx;
            }
        }

        return Round(resNeg, remainder, baseExp, sticky: false);
    }

    private static UInt128 RoundToIntegral(UInt128 x, IntRoundMode mode)
    {
        if (IsNan(x))
        {
            return QuietNanBits;
        }

        if (!IsFinite(x) || IsZero(x))
        {
            return x;
        }

        var (negative, sig, exp) = UnpackFinite(x);
        if (exp >= 0)
        {
            return x;
        }

        var fracBits = -exp;
        var bitLen = BitsPerUInt128 - (int)UInt128.LeadingZeroCount(sig);
        if (fracBits > bitLen)
        {
            return RoundTinyToIntegral(negative, mode);
        }

        var intPart = sig >> fracBits;
        var frac = sig & ((UInt128.One << fracBits) - UInt128.One);
        if (frac == UInt128.Zero)
        {
            return x;
        }

        var halfBit = UInt128.One << (fracBits - 1);
        if (ShouldIncrementIntegral(negative, intPart, frac, halfBit, mode))
        {
            intPart++;
        }

        return PackExactIntegral(negative, intPart);
    }

    private static UInt128 RoundTinyToIntegral(bool negative, IntRoundMode mode)
    {
        if (mode == IntRoundMode.Ceil && !negative)
        {
            return OneBits;
        }

        if (mode == IntRoundMode.Floor && negative)
        {
            return SignMask | OneBits;
        }

        return negative ? NegZeroBits : UInt128.Zero;
    }

    private static bool ShouldIncrementIntegral(bool negative, UInt128 intPart, UInt128 frac, UInt128 halfBit, IntRoundMode mode) =>
        mode switch
        {
            IntRoundMode.Ceil => !negative,
            IntRoundMode.Floor => negative,
            IntRoundMode.NearestEven => frac > halfBit || (frac == halfBit && (intPart & UInt128.One) != UInt128.Zero),
            IntRoundMode.NearestAway => frac >= halfBit,
            _ => false,
        };

    private static UInt128 PackExactIntegral(bool negative, UInt128 intPart)
    {
        var sign = negative ? SignMask : UInt128.Zero;
        if (intPart == UInt128.Zero)
        {
            return sign;
        }

        var intBitLen = BitsPerUInt128 - (int)UInt128.LeadingZeroCount(intPart);
        var field = (ulong)(ExponentBias + intBitLen - 1);
        var mantissa = (intPart << (PrecisionBits - intBitLen)) & FractionMask;
        return sign | ((UInt128)field << FractionBits) | mantissa;
    }

    private static ushort RoundToSmallFloat(UInt128 bits, int fractionBits, int exponentBits, int minNormalExp, int maxNormalExp)
    {
        var sign = IsNeg(bits) ? (ushort)(1 << (fractionBits + exponentBits)) : (ushort)0;
        var infBits = (ushort)(((1 << exponentBits) - 1) << fractionBits);
        if (IsInf(bits))
        {
            return (ushort)(sign | infBits);
        }

        var (_, sig, exp) = UnpackFinite(bits);
        if (sig == UInt128.Zero)
        {
            return sign;
        }

        var bitLen = BitsPerUInt128 - (int)UInt128.LeadingZeroCount(sig);
        var msbExp = exp + bitLen - 1;
        if (msbExp > maxNormalExp)
        {
            return (ushort)(sign | infBits);
        }

        var minSubnormalExp = minNormalExp - fractionBits;
        var quantum = Math.Max(msbExp - fractionBits, minSubnormalExp);
        var shift = quantum - exp;
        if (shift > bitLen)
        {
            return sign;
        }

        var kept = (int)(sig >> shift);
        var half = ((sig >> (shift - 1)) & UInt128.One) != UInt128.Zero;
        var rest = (sig & ((UInt128.One << (shift - 1)) - UInt128.One)) != UInt128.Zero;
        if (half && (rest || (kept & 1) != 0))
        {
            kept++;
        }

        var result = ((quantum - minSubnormalExp) << fractionBits) + kept;
        if (result >= infBits)
        {
            return (ushort)(sign | infBits);
        }

        return (ushort)(sign | result);
    }

    private static UInt128 Round(bool negative, BigInteger significand, long exponent, bool sticky)
    {
        var sign = negative ? SignMask : UInt128.Zero;
        if (significand.IsZero && !sticky)
        {
            return sign;
        }

        var bitLength = significand.GetBitLength();
        var msbExp = exponent + bitLength - 1;
        if (msbExp > MaxNormalExp)
        {
            return negative ? NegInfBits : InfBits;
        }

        var quantum = Math.Max(msbExp - FractionBits, MinSubnormalExp);
        var shift = quantum - exponent;
        if (shift > bitLength)
        {
            return sign;
        }

        var (kept, half, rest) = ShiftForRounding(significand, shift, sticky);
        if (half && (rest || (kept & UInt128.One) != UInt128.Zero))
        {
            kept++;
        }

        var field = (ulong)(quantum - MinSubnormalExp);
        if (field < (ulong)ExponentMask)
        {
            var packed = ((UInt128)field << FractionBits) + kept;
            if (packed < InfBits)
            {
                return sign | packed;
            }
        }

        return negative ? NegInfBits : InfBits;
    }

    private static (UInt128 Kept, bool Half, bool HasRest) ShiftForRounding(BigInteger significand, long shift, bool sticky)
    {
        if (shift <= 0)
        {
            return (BigToUInt128(significand << (int)(-shift)), false, sticky);
        }

        var intShift = (int)shift;
        var guard = significand >> (intShift - 1);
        var kept = BigToUInt128(guard >> 1);
        var half = !guard.IsEven;
        var lowMask = (BigInteger.One << (intShift - 1)) - BigInteger.One;
        var rest = sticky || !(significand & lowMask).IsZero;
        return (kept, half, rest);
    }

    private static BigInteger BigIntSqrt(BigInteger value)
    {
        if (value <= BigInteger.One)
        {
            return value;
        }

        var estimate = BigInteger.One << (int)((value.GetBitLength() + 1) / 2);
        while (true)
        {
            var next = (estimate + (value / estimate)) >> 1;
            if (next >= estimate)
            {
                return estimate;
            }

            estimate = next;
        }
    }

    private static BigInteger UInt128ToBig(UInt128 value) =>
        (new BigInteger((ulong)(value >> BitsPerUInt64)) << BitsPerUInt64) | new BigInteger((ulong)value);

    private static UInt128 BigToUInt128(BigInteger value) =>
        new((ulong)((value >> BitsPerUInt64) & UInt64Mask), (ulong)(value & UInt64Mask));
}
