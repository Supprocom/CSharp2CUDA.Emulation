using System.Numerics;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Exact arbitrary-precision floating-point accumulator using <see cref="BigInteger"/> for single-rounded sums, products, and casts.</summary>
internal struct TileExact
{
    // UGG override: UGG7001
    // Why: these are the fixed IEEE 754 and CUDA small-float format parameters (precision, minimum subnormal exponent, fraction bits, infinity bit pattern).
    private const int
        DoublePrecision = 53,
        DoubleMinSubnormalExp = -1074,
        DoubleFractionBits = 52,
        FloatPrecision = 24,
        FloatMinSubnormalExp = -149,
        FloatFractionBits = 23,
        HalfPrecision = 11,
        HalfMinSubnormalExp = -24,
        HalfFractionBits = 10,
        BFloat16Precision = 8,
        BFloat16MinSubnormalExp = -133,
        BFloat16FractionBits = 7,
        Tf32MinSubnormalExp = -136,
        Tf32Shift = 13;

    private const ulong DoubleInfBits = 0x7FF0000000000000UL;
    private const ulong DoubleSignBit = 0x8000000000000000UL;
    private const ulong FloatInfBits = 0x7F800000UL;
    private const ulong FloatSignBit = 0x80000000UL;
    private const ulong HalfInfBits = 0x7C00UL;
    private const ulong HalfSignBit = 0x8000UL;
    private const ulong BFloat16InfBits = 0x7F80UL;
    private const ulong BFloat16SignBit = 0x8000UL;
    private const ushort BFloat16NanBits = 0x7FC0;
    private const ushort BFloat16PosInfBits = 0x7F80;
    private const ushort BFloat16NegInfBits = 0xFF80;
    private const ushort HalfSignBits = 0x8000;
    private const ushort BFloat16MagMask = 0x7FFF;
    private const ushort BFloat16MinNormal = 0x0080;
    private const uint FloatSignBits = 0x80000000U;
    private const uint FloatMagMask = 0x7FFFFFFFU;
    private const uint Tf32MinNormal = 0x00800000U;
    private const ulong Tf32SignBit = 1UL << 18;

    private BigInteger _sum;
    private int _exponent;
    private bool _hasValue;
    private bool _hasNegZero;
    private bool _hasPosZero;
    private bool _hasPosInf;
    private bool _hasNegInf;
    private bool _hasNan;

    internal void Add(double value)
    {
        if (double.IsNaN(value))
        {
            _hasNan = true;
            return;
        }

        if (double.IsPositiveInfinity(value))
        {
            _hasPosInf = true;
            return;
        }

        if (double.IsNegativeInfinity(value))
        {
            _hasNegInf = true;
            return;
        }

        var (negative, sig, exp) = ExactRounding.Split(value);
        if (sig == 0)
        {
            if (negative)
            {
                _hasNegZero = true;
            }
            else
            {
                _hasPosZero = true;
            }

            return;
        }

        AddScaled(negative, sig, exp);
    }

    internal void AddProduct(double left, double right)
    {
        var quick = left * right;
        if (double.IsNaN(quick))
        {
            _hasNan = true;
            return;
        }

        if (double.IsInfinity(left) || double.IsInfinity(right))
        {
            if (double.IsPositiveInfinity(quick))
            {
                _hasPosInf = true;
            }
            else
            {
                _hasNegInf = true;
            }

            return;
        }

        var a = ExactRounding.Split(left);
        var b = ExactRounding.Split(right);
        var negative = a.Negative != b.Negative;
        if (a.Significand == 0 || b.Significand == 0)
        {
            if (negative)
            {
                _hasNegZero = true;
            }
            else
            {
                _hasPosZero = true;
            }

            return;
        }

        AddScaled(negative, (UInt128)a.Significand * b.Significand, a.Exponent + b.Exponent);
    }

    internal readonly double ToDouble(rounding_mode mode, bool saturate = false)
    {
        if (TrySpecial(out var special))
        {
            return special;
        }

        if (!_hasValue || _sum.IsZero)
        {
            return ZeroResult(mode);
        }

        var bits = RoundToBinaryBits(
            _sum.Sign < 0,
            BigInteger.Abs(_sum),
            _exponent,
            DoublePrecision,
            DoubleMinSubnormalExp,
            DoubleFractionBits,
            DoubleInfBits,
            DoubleSignBit,
            mode,
            saturate);
        return BitConverter.UInt64BitsToDouble(bits);
    }

    internal readonly float ToSingle(rounding_mode mode, bool saturate = false)
    {
        if (TrySpecial(out var special))
        {
            return (float)special;
        }

        if (!_hasValue || _sum.IsZero)
        {
            return (float)ZeroResult(mode);
        }

        var bits = RoundToBinaryBits(
            _sum.Sign < 0,
            BigInteger.Abs(_sum),
            _exponent,
            FloatPrecision,
            FloatMinSubnormalExp,
            FloatFractionBits,
            FloatInfBits,
            FloatSignBit,
            mode,
            saturate);
        return BitConverter.UInt32BitsToSingle((uint)bits);
    }

    internal readonly Half ToHalf(rounding_mode mode, bool saturate = false)
    {
        if (TrySpecial(out var special))
        {
            return double.IsNaN(special)
                ? Half.NaN
                : double.IsPositiveInfinity(special)
                    ? Half.PositiveInfinity
                    : Half.NegativeInfinity;
        }

        if (!_hasValue || _sum.IsZero)
        {
            var z = ZeroResult(mode);
            return BitConverter.UInt16BitsToHalf(double.IsNegative(z) ? HalfSignBits : (ushort)0);
        }

        var bits = RoundToBinaryBits(
            _sum.Sign < 0,
            BigInteger.Abs(_sum),
            _exponent,
            HalfPrecision,
            HalfMinSubnormalExp,
            HalfFractionBits,
            HalfInfBits,
            HalfSignBit,
            mode,
            saturate);
        return BitConverter.UInt16BitsToHalf((ushort)bits);
    }

    internal readonly BFloat16 ToBFloat16(rounding_mode mode, bool saturate = false)
    {
        if (TrySpecial(out var special))
        {
            return double.IsNaN(special)
                ? new BFloat16(BFloat16NanBits)
                : double.IsPositiveInfinity(special)
                    ? new BFloat16(BFloat16PosInfBits)
                    : new BFloat16(BFloat16NegInfBits);
        }

        if (!_hasValue || _sum.IsZero)
        {
            var z = ZeroResult(mode);
            return new BFloat16(double.IsNegative(z) ? HalfSignBits : (ushort)0);
        }

        var bits = RoundToBinaryBits(
            _sum.Sign < 0,
            BigInteger.Abs(_sum),
            _exponent,
            BFloat16Precision,
            BFloat16MinSubnormalExp,
            BFloat16FractionBits,
            BFloat16InfBits,
            BFloat16SignBit,
            mode,
            saturate);
        return new BFloat16((ushort)bits);
    }

    internal readonly Tf32 ToTf32(rounding_mode mode, bool saturate = false)
    {
        if (TrySpecial(out var special))
        {
            return new Tf32((float)special);
        }

        if (!_hasValue || _sum.IsZero)
        {
            var z = ZeroResult(mode);
            return Unsafe.BitCast<uint, Tf32>(double.IsNegative(z) ? FloatSignBits : 0U);
        }

        var bits = RoundToBinaryBits(
            _sum.Sign < 0,
            BigInteger.Abs(_sum),
            _exponent,
            HalfPrecision,
            Tf32MinSubnormalExp,
            HalfFractionBits,
            FloatInfBits >> Tf32Shift,
            Tf32SignBit,
            mode,
            saturate);
        return Unsafe.BitCast<uint, Tf32>((uint)bits << Tf32Shift);
    }

    internal static ulong RoundToBinaryBits(
        bool negative,
        BigInteger magnitude,
        int exponent,
        int precision,
        int minSubnormalExp,
        int fractionBits,
        ulong infBits,
        ulong signBitMask,
        rounding_mode mode,
        bool saturate)
    {
        var signBit = negative ? signBitMask : 0UL;
        if (magnitude.IsZero)
        {
            return signBit;
        }

        var bitLen = (int)magnitude.GetBitLength();
        var quantum = Math.Max(exponent + bitLen - precision, minSubnormalExp);
        var shift = quantum - exponent;
        BigInteger kept;
        bool half;
        bool rest;
        if (shift <= 0)
        {
            (kept, half, rest) = (magnitude << -shift, false, false);
        }
        else
        {
            var guard = magnitude >> (shift - 1);
            kept = guard >> 1;
            half = !guard.IsEven;
            rest = (magnitude & ((BigInteger.One << (shift - 1)) - 1)) != 0;
        }

        if (ShouldRoundAway(negative, half, rest, kept, mode))
        {
            kept += 1;
        }

        var field = quantum - minSubnormalExp;
        if (field < (long)(infBits >> fractionBits))
        {
            var combined = ((ulong)field << fractionBits) + (ulong)kept;
            if (combined < infBits)
            {
                return signBit | combined;
            }
        }

        if (saturate)
        {
            return signBit | (infBits - 1);
        }

        var toInf = mode is rounding_mode.round_ties_to_even
                or rounding_mode.round_ties_to_away
                or rounding_mode.round_approximate
                or rounding_mode.round_full
            || mode == (negative ? rounding_mode.round_toward_negative : rounding_mode.round_toward_positive);
        return signBit | (toInf ? infBits : infBits - 1);
    }

    internal void AddScaledProduct(double a, double scaleA, double b, double scaleB)
    {
        var quick = a * scaleA * b * scaleB;
        if (double.IsNaN(quick))
        {
            _hasNan = true;
            return;
        }

        if (double.IsInfinity(a) || double.IsInfinity(scaleA) || double.IsInfinity(b) || double.IsInfinity(scaleB))
        {
            if (double.IsPositiveInfinity(quick))
            {
                _hasPosInf = true;
            }
            else
            {
                _hasNegInf = true;
            }

            return;
        }

        var sa = ExactRounding.Split(a);
        var ssa = ExactRounding.Split(scaleA);
        var sb = ExactRounding.Split(b);
        var ssb = ExactRounding.Split(scaleB);
        var negative = sa.Negative ^ ssa.Negative ^ sb.Negative ^ ssb.Negative;
        if (sa.Significand == 0 || ssa.Significand == 0 || sb.Significand == 0 || ssb.Significand == 0)
        {
            if (negative)
            {
                _hasNegZero = true;
            }
            else
            {
                _hasPosZero = true;
            }

            return;
        }

        var mag = (BigInteger)sa.Significand * ssa.Significand * sb.Significand * ssb.Significand;
        AddScaledBig(negative, mag, sa.Exponent + ssa.Exponent + sb.Exponent + ssb.Exponent);
    }

    internal static T FlushSubnormal<T>(T value, subnormals_rounding_mode subnormals)
    {
        if (subnormals != subnormals_rounding_mode.round_subnormals_to_zero)
        {
            return value;
        }

        if (typeof(T) == typeof(double))
        {
            var d = Unsafe.As<T, double>(ref value);
            var r = double.IsSubnormal(d) ? (double.IsNegative(d) ? -0.0 : 0.0) : d;
            return Unsafe.As<double, T>(ref r);
        }

        if (typeof(T) == typeof(float))
        {
            var f = Unsafe.As<T, float>(ref value);
            var r = float.IsSubnormal(f) ? (float.IsNegative(f) ? -0.0f : 0.0f) : f;
            return Unsafe.As<float, T>(ref r);
        }

        if (typeof(T) == typeof(Half))
        {
            var h = Unsafe.As<T, Half>(ref value);
            var r = Half.IsSubnormal(h) ? (Half.IsNegative(h) ? Half.NegativeZero : Half.Zero) : h;
            return Unsafe.As<Half, T>(ref r);
        }

        if (typeof(T) == typeof(BFloat16))
        {
            var bf = Unsafe.As<T, BFloat16>(ref value);
            var mag = bf.Bits & BFloat16MagMask;
            if (mag != 0 && mag < BFloat16MinNormal)
            {
                var r = new BFloat16((ushort)(bf.Bits & HalfSignBits));
                return Unsafe.As<BFloat16, T>(ref r);
            }
        }

        if (typeof(T) == typeof(Tf32))
        {
            var tf = Unsafe.As<T, Tf32>(ref value);
            var mag = tf._bits & FloatMagMask;
            if (mag != 0 && mag < Tf32MinNormal)
            {
                var r = Unsafe.BitCast<uint, Tf32>(tf._bits & FloatSignBits);
                return Unsafe.As<Tf32, T>(ref r);
            }
        }

        return value;
    }

    private void AddScaled(bool negative, UInt128 magnitude, int exp) =>
        AddScaledBig(negative, (BigInteger)magnitude, exp);

    private void AddScaledBig(bool negative, BigInteger magnitude, int exp)
    {
        var term = negative ? -magnitude : magnitude;
        if (!_hasValue)
        {
            _sum = term;
            _exponent = exp;
            _hasValue = true;
            return;
        }

        if (exp >= _exponent)
        {
            _sum += term << (exp - _exponent);
        }
        else
        {
            _sum = (_sum << (_exponent - exp)) + term;
            _exponent = exp;
        }
    }

    private readonly bool TrySpecial(out double result)
    {
        if (_hasNan || (_hasPosInf && _hasNegInf))
        {
            result = double.NaN;
            return true;
        }

        if (_hasPosInf)
        {
            result = double.PositiveInfinity;
            return true;
        }

        if (_hasNegInf)
        {
            result = double.NegativeInfinity;
            return true;
        }

        result = 0.0;
        return false;
    }

    private readonly double ZeroResult(rounding_mode mode)
    {
        if (!_hasValue)
        {
            return _hasNegZero && !_hasPosZero ? -0.0 : 0.0;
        }

        return mode == rounding_mode.round_toward_negative ? -0.0 : 0.0;
    }

    private static bool ShouldRoundAway(bool negative, bool half, bool rest, BigInteger kept, rounding_mode mode) =>
        mode switch
        {
            rounding_mode.round_ties_to_away => half,
            rounding_mode.round_toward_positive => !negative && (half || rest),
            rounding_mode.round_toward_negative => negative && (half || rest),
            rounding_mode.round_toward_zero => false,
            _ => half && (rest || !kept.IsEven),
        };
}
