using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

internal static class TileCast
{
    // The one rule for converting a tile element: "scalar conversion" of the CUDA Tile C++ API Reference.
    internal static TDst Convert<TSrc, TDst>(TSrc value, rounding_mode? rounding = null)
    {
        if (typeof(TSrc) == typeof(TDst))
        {
            return As<TSrc, TDst>(value);
        }

        if (typeof(TDst) == typeof(bool))
        {
            var b = Numbers<TSrc>.Of.IsFloat
                ? Numbers<TSrc>.Of.ToDouble(value) != 0.0
                : !EqualityComparer<TSrc>.Default.Equals(value, default);
            return As<bool, TDst>(b);
        }

        var mode = rounding ?? DefaultRounding<TDst>();
        if (Numbers<TDst>.Of.IsSmallFloat)
        {
            return ConvertToSmallFloat<TSrc, TDst>(value, ToCudaRoundMode(mode));
        }

        if (Numbers<TDst>.Of.IsFloat)
        {
            return ConvertToBinaryFloat<TSrc, TDst>(value, mode);
        }

        return ConvertToInteger<TSrc, TDst>(value);
    }

    private static rounding_mode DefaultRounding<TDst>() =>
        typeof(TDst) == typeof(Fp8E8M0) ? rounding_mode.round_toward_positive : rounding_mode.round_ties_to_even;

    internal static void ValidateRounding<TSrc, TDst>(rounding_mode rounding)
    {
        if (!Numbers<TSrc>.Of.IsFloat || !Numbers<TDst>.Of.IsFloat || !SupportsRounding<TSrc, TDst>(rounding))
        {
            throw new ArgumentException($"element_cast from {typeof(TSrc).Name} to {typeof(TDst).Name} has no such rounding mode.", nameof(rounding));
        }
    }

    internal static void ValidateSaturation<TSrc, TDst>(saturation_mode saturation)
    {
        if (saturation is not (saturation_mode.saturate_none or saturation_mode.saturate_finite)
            || !IsBasicFloat<TSrc>()
            || !(Numbers<TDst>.Of.IsInteger || typeof(TDst) == typeof(bool)))
        {
            throw new ArgumentException($"element_cast from {typeof(TSrc).Name} to {typeof(TDst).Name} has no saturation mode.", nameof(saturation));
        }
    }

    // The reference's support matrix: the first row that matches decides.
    private static bool SupportsRounding<TSrc, TDst>(rounding_mode rounding)
    {
        var even = rounding == rounding_mode.round_ties_to_even;
        var zero = rounding == rounding_mode.round_toward_zero;
        var directed = rounding is rounding_mode.round_toward_negative or rounding_mode.round_toward_positive;
        var away = rounding == rounding_mode.round_ties_to_away;
        if (typeof(TDst) == typeof(Fp8E8M0))
        {
            return zero || rounding == rounding_mode.round_toward_positive;
        }

        if (typeof(TDst) == typeof(Fp8E4M3) || typeof(TDst) == typeof(Fp8E5M2) || typeof(TDst) == typeof(Fp8UE5M3) || typeof(TDst) == typeof(Fp4E2M1))
        {
            return even;
        }

        if (IsNonNarrowing<TSrc, TDst>())
        {
            return even || zero || directed || away;
        }

        if (typeof(TSrc) == typeof(double) && typeof(TDst) == typeof(float))
        {
            return even || zero || directed;
        }

        return typeof(TSrc) == typeof(float) && typeof(TDst) == typeof(Tf32)
            ? even || zero || away
            : even || zero;
    }

    // The reference's floating-point conversion ranks, for the destinations that reach this row of the matrix.
    private static bool IsNonNarrowing<TSrc, TDst>()
    {
        if (typeof(TSrc) == typeof(TDst) || typeof(TDst) == typeof(double))
        {
            return true;
        }

        if (typeof(TDst) == typeof(float))
        {
            return typeof(TSrc) != typeof(double);
        }

        if (typeof(TDst) == typeof(Tf32))
        {
            return typeof(TSrc) != typeof(double) && typeof(TSrc) != typeof(float);
        }

        var belowHalf = typeof(TSrc) == typeof(Fp8E4M3) || typeof(TSrc) == typeof(Fp8E5M2) || typeof(TSrc) == typeof(Fp4E2M1);
        if (typeof(TDst) == typeof(BFloat16))
        {
            return belowHalf || typeof(TSrc) == typeof(Fp8E8M0) || typeof(TSrc) == typeof(Fp8UE5M3);
        }

        return typeof(TDst) == typeof(Half) && belowHalf;
    }

    private static bool IsBasicFloat<T>() =>
        typeof(T) == typeof(double)
        || typeof(T) == typeof(float)
        || typeof(T) == typeof(Half)
        || typeof(T) == typeof(BFloat16);

    private const int HalfWordShift = 32;
    private const double TwoPow32 = 4294967296.0;

    private static cudaRoundMode ToCudaRoundMode(rounding_mode mode) =>
        mode switch
        {
            rounding_mode.round_toward_zero => cudaRoundMode.cudaRoundZero,
            rounding_mode.round_toward_negative => cudaRoundMode.cudaRoundMinInf,
            rounding_mode.round_toward_positive => cudaRoundMode.cudaRoundPosInf,
            _ => cudaRoundMode.cudaRoundNearest,
        };

    // A number outside the range of these formats takes the nearest finite value, so the encoders always saturate.
    private static TDst ConvertToSmallFloat<TSrc, TDst>(TSrc value, cudaRoundMode mode)
    {
        // A 64-bit integer would be rounded twice through a double.
        if (typeof(TDst) == typeof(Fp8E8M0) && typeof(TSrc) == typeof(long))
        {
            return Unsafe.BitCast<byte, TDst>(SmallFloatEncoding.EncodeInt64ToE8M0(As<TSrc, long>(value), true, mode));
        }

        if (typeof(TDst) == typeof(Fp8E8M0) && typeof(TSrc) == typeof(ulong))
        {
            return Unsafe.BitCast<byte, TDst>(SmallFloatEncoding.EncodeUInt64ToE8M0(As<TSrc, ulong>(value), true, mode));
        }

        return Numbers<TDst>.Of.Encode(Numbers<TSrc>.Of.ToDouble(value), mode);
    }

    private static TDst ConvertToBinaryFloat<TSrc, TDst>(TSrc value, rounding_mode mode)
    {
        var exact = default(ExactSum);
        if (typeof(TSrc) == typeof(long))
        {
            var v = As<TSrc, long>(value);
            exact = ExactFromInt128(v);
        }
        else if (typeof(TSrc) == typeof(ulong))
        {
            var v = As<TSrc, ulong>(value);
            exact = ExactFromUInt64(v);
        }
        else
        {
            exact.Add(Numbers<TSrc>.Of.ToDouble(value));
        }

        return Numbers<TDst>.Of.Round(exact, mode);
    }

    private static ExactSum ExactFromInt128(long value)
    {
        var exact = default(ExactSum);
        if (value == 0)
        {
            exact.Add(0.0);
            return exact;
        }

        var mag = value < 0 ? unchecked(0UL - (ulong)value) : (ulong)value;
        var hi = (double)(mag >> HalfWordShift) * TwoPow32;
        var lo = (double)(uint)mag;
        exact.Add(value < 0 ? -hi : hi);
        exact.Add(value < 0 ? -lo : lo);
        return exact;
    }

    private static ExactSum ExactFromUInt64(ulong value)
    {
        var exact = default(ExactSum);
        if (value == 0)
        {
            exact.Add(0.0);
            return exact;
        }

        exact.Add((double)(value >> HalfWordShift) * TwoPow32);
        exact.Add((double)(uint)value);
        return exact;
    }

    private static TDst ConvertToInteger<TSrc, TDst>(TSrc value)
    {
        if (!Numbers<TSrc>.Of.IsFloat)
        {
            return Numbers<TDst>.Of.WriteRawBits((ulong)(Numbers<TSrc>.Of.ToBigInteger(value) & ulong.MaxValue));
        }

        var d = Numbers<TSrc>.Of.ToDouble(value);
        var v = double.IsNaN(d) ? BigInteger.Zero
            : double.IsPositiveInfinity(d) ? ulong.MaxValue
            : double.IsNegativeInfinity(d) ? long.MinValue
            : new BigInteger(Math.Truncate(d));

        return Numbers<TDst>.Of.Saturate(v);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TTo As<TFrom, TTo>(TFrom value) =>
        value is TTo result ? result : throw new UnreachableException($"Expected {typeof(TTo).Name}.");
}
