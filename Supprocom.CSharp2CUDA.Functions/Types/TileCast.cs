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
            var b = TileArithmetic.IsFloatType<TSrc>()
                ? TileArithmetic.ToDouble(value) != 0.0
                : !EqualityComparer<TSrc>.Default.Equals(value, TileArithmetic.ZeroUnchecked<TSrc>());
            return As<bool, TDst>(b);
        }

        var mode = rounding ?? DefaultRounding<TDst>();
        if (IsSmallFloat<TDst>())
        {
            return ConvertToSmallFloat<TSrc, TDst>(value, ToCudaRoundMode(mode));
        }

        if (TileArithmetic.IsFloatType<TDst>())
        {
            return ConvertToBinaryFloat<TSrc, TDst>(value, mode);
        }

        return ConvertToInteger<TSrc, TDst>(value);
    }

    private static rounding_mode DefaultRounding<TDst>() =>
        typeof(TDst) == typeof(Fp8E8M0) ? rounding_mode.round_toward_positive : rounding_mode.round_ties_to_even;

    internal static void ValidateRounding<TSrc, TDst>(rounding_mode rounding)
    {
        if (!TileArithmetic.IsFloatType<TSrc>() || !TileArithmetic.IsFloatType<TDst>() || !SupportsRounding<TSrc, TDst>(rounding))
        {
            throw new ArgumentException($"element_cast from {typeof(TSrc).Name} to {typeof(TDst).Name} has no such rounding mode.", nameof(rounding));
        }
    }

    internal static void ValidateSaturation<TSrc, TDst>(saturation_mode saturation)
    {
        if (saturation is not (saturation_mode.saturate_none or saturation_mode.saturate_finite)
            || !IsBasicFloat<TSrc>()
            || !IsIntegral<TDst>())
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

    internal static bool IsBasicFloat<T>() =>
        typeof(T) == typeof(double)
        || typeof(T) == typeof(float)
        || typeof(T) == typeof(Half)
        || typeof(T) == typeof(BFloat16);

    internal static bool IsIntegral<T>() =>
        typeof(T) == typeof(bool)
        || typeof(T) == typeof(sbyte)
        || typeof(T) == typeof(byte)
        || typeof(T) == typeof(short)
        || typeof(T) == typeof(ushort)
        || typeof(T) == typeof(int)
        || typeof(T) == typeof(uint)
        || typeof(T) == typeof(long)
        || typeof(T) == typeof(ulong);

    private const int
        BoolBits = 1,
        Fp4Bits = 4,
        Fp6Bits = 6,
        BitsPerByte = 8,
        HalfWordShift = 32;

    private const double TwoPow32 = 4294967296.0;
    private const ulong NibbleMask = 0x0FUL;
    private const ulong SixBitMask = 0x3FUL;

    internal static int BitWidth<T>()
    {
        if (typeof(T) == typeof(bool))
        {
            return BoolBits;
        }

        if (typeof(T) == typeof(Fp4E2M1))
        {
            return Fp4Bits;
        }

        if (typeof(T) == typeof(Fp6E2M3) || typeof(T) == typeof(Fp6E3M2))
        {
            return Fp6Bits;
        }

        return Unsafe.SizeOf<T>() * BitsPerByte;
    }

    internal static ulong ReadRawBits<T>(T value) =>
        value switch
        {
            Fp4E2M1 v => v._bits,
            Fp6E2M3 v => v._bits,
            Fp6E3M2 v => v._bits,
            Fp8E4M3 v => v._bits,
            Fp8E5M2 v => v._bits,
            Fp8UE5M3 v => v._bits,
            Fp8E8M0 v => v._bits,
            bool v => v ? 1UL : 0UL,
            byte v => v,
            sbyte v => (byte)v,
            ushort v => v,
            short v => (ushort)v,
            Half v => BitConverter.HalfToUInt16Bits(v),
            BFloat16 v => v.Bits,
            uint v => v,
            int v => (uint)v,
            float v => BitConverter.SingleToUInt32Bits(v),
            Tf32 v => v._bits,
            ulong v => v,
            long v => (ulong)v,
            double v => BitConverter.DoubleToUInt64Bits(v),
            _ => throw new NotSupportedException($"repack is not supported for element type {typeof(T).Name}."),
        };

    internal static T WriteRawBits<T>(ulong bits)
    {
        if (typeof(T) == typeof(bool)) return As<bool, T>(bits != 0UL);
        if (typeof(T) == typeof(byte)) return As<byte, T>(unchecked((byte)bits));
        if (typeof(T) == typeof(sbyte)) return As<sbyte, T>(unchecked((sbyte)bits));
        if (typeof(T) == typeof(ushort)) return As<ushort, T>(unchecked((ushort)bits));
        if (typeof(T) == typeof(short)) return As<short, T>(unchecked((short)bits));
        if (typeof(T) == typeof(Half)) return As<Half, T>(BitConverter.UInt16BitsToHalf(unchecked((ushort)bits)));
        if (typeof(T) == typeof(BFloat16)) return As<BFloat16, T>(new BFloat16(unchecked((ushort)bits)));
        if (typeof(T) == typeof(uint)) return As<uint, T>(unchecked((uint)bits));
        if (typeof(T) == typeof(int)) return As<int, T>(unchecked((int)bits));
        if (typeof(T) == typeof(float)) return As<float, T>(BitConverter.UInt32BitsToSingle(unchecked((uint)bits)));
        if (typeof(T) == typeof(Tf32)) return As<Tf32, T>(Unsafe.BitCast<uint, Tf32>(unchecked((uint)bits)));
        if (typeof(T) == typeof(ulong)) return As<ulong, T>(bits);
        if (typeof(T) == typeof(long)) return As<long, T>(unchecked((long)bits));
        if (typeof(T) == typeof(double)) return As<double, T>(BitConverter.UInt64BitsToDouble(bits));
        if (typeof(T) == typeof(Fp4E2M1)) return Unsafe.BitCast<byte, T>((byte)(bits & NibbleMask));
        if (typeof(T) == typeof(Fp6E2M3) || typeof(T) == typeof(Fp6E3M2)) return Unsafe.BitCast<byte, T>((byte)(bits & SixBitMask));
        if (typeof(T) == typeof(Fp8E4M3) || typeof(T) == typeof(Fp8E5M2) || typeof(T) == typeof(Fp8UE5M3) || typeof(T) == typeof(Fp8E8M0))
        {
            return Unsafe.BitCast<byte, T>(unchecked((byte)bits));
        }

        throw new NotSupportedException($"Element type {typeof(T).Name} is not supported.");
    }

    private static bool IsSmallFloat<T>() =>
        typeof(T) == typeof(Fp8E4M3)
        || typeof(T) == typeof(Fp8E5M2)
        || typeof(T) == typeof(Fp8UE5M3)
        || typeof(T) == typeof(Fp8E8M0)
        || typeof(T) == typeof(Fp6E2M3)
        || typeof(T) == typeof(Fp6E3M2)
        || typeof(T) == typeof(Fp4E2M1);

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
        if (typeof(TDst) == typeof(Fp8E8M0))
        {
            // A 64-bit integer would be rounded twice through a double.
            var e8m0 = typeof(TSrc) == typeof(long) ? SmallFloatEncoding.EncodeInt64ToE8M0(As<TSrc, long>(value), true, mode)
                : typeof(TSrc) == typeof(ulong) ? SmallFloatEncoding.EncodeUInt64ToE8M0(As<TSrc, ulong>(value), true, mode)
                : SmallFloatEncoding.EncodeDoubleToE8M0(TileArithmetic.ToDouble(value), true, mode);
            return Unsafe.BitCast<byte, TDst>(e8m0);
        }

        var format = typeof(TDst) == typeof(Fp8E4M3) ? SmallFloatEncoding.E4M3
            : typeof(TDst) == typeof(Fp8E5M2) ? SmallFloatEncoding.E5M2
            : typeof(TDst) == typeof(Fp8UE5M3) ? SmallFloatEncoding.UE5M3
            : typeof(TDst) == typeof(Fp6E2M3) ? SmallFloatEncoding.E2M3
            : typeof(TDst) == typeof(Fp6E3M2) ? SmallFloatEncoding.E3M2
            : SmallFloatEncoding.E2M1;
        return Unsafe.BitCast<byte, TDst>(SmallFloatEncoding.EncodeDouble(format, TileArithmetic.ToDouble(value), true, mode));
    }

    private static TDst ConvertToBinaryFloat<TSrc, TDst>(TSrc value, rounding_mode mode)
    {
        var exact = default(TileExact);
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
            exact.Add(TileArithmetic.ToDouble(value));
        }

        if (typeof(TDst) == typeof(double)) return As<double, TDst>(exact.ToDouble(mode));
        if (typeof(TDst) == typeof(float)) return As<float, TDst>(exact.ToSingle(mode));
        if (typeof(TDst) == typeof(Half)) return As<Half, TDst>(exact.ToHalf(mode));
        if (typeof(TDst) == typeof(BFloat16)) return As<BFloat16, TDst>(exact.ToBFloat16(mode));
        return As<Tf32, TDst>(exact.ToTf32(mode));
    }

    private static TileExact ExactFromInt128(long value)
    {
        var exact = default(TileExact);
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

    private static TileExact ExactFromUInt64(ulong value)
    {
        var exact = default(TileExact);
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
        if (!TileArithmetic.IsFloatType<TSrc>())
        {
            return WriteRawBits<TDst>((ulong)(ToBigInteger(value) & ulong.MaxValue));
        }

        var d = TileArithmetic.ToDouble(value);
        var v = double.IsNaN(d) ? BigInteger.Zero
            : double.IsPositiveInfinity(d) ? ulong.MaxValue
            : double.IsNegativeInfinity(d) ? long.MinValue
            : new BigInteger(Math.Truncate(d));

        if (typeof(TDst) == typeof(sbyte)) return As<sbyte, TDst>((sbyte)Clamp(v, sbyte.MinValue, sbyte.MaxValue));
        if (typeof(TDst) == typeof(byte)) return As<byte, TDst>((byte)Clamp(v, byte.MinValue, byte.MaxValue));
        if (typeof(TDst) == typeof(short)) return As<short, TDst>((short)Clamp(v, short.MinValue, short.MaxValue));
        if (typeof(TDst) == typeof(ushort)) return As<ushort, TDst>((ushort)Clamp(v, ushort.MinValue, ushort.MaxValue));
        if (typeof(TDst) == typeof(int)) return As<int, TDst>((int)Clamp(v, int.MinValue, int.MaxValue));
        if (typeof(TDst) == typeof(uint)) return As<uint, TDst>((uint)Clamp(v, uint.MinValue, uint.MaxValue));
        if (typeof(TDst) == typeof(long)) return As<long, TDst>((long)Clamp(v, long.MinValue, long.MaxValue));
        if (typeof(TDst) == typeof(ulong)) return As<ulong, TDst>((ulong)Clamp(v, ulong.MinValue, ulong.MaxValue));
        throw new NotSupportedException($"element_cast target type {typeof(TDst).Name} is not supported.");
    }

    private static BigInteger ToBigInteger<TSrc>(TSrc value)
    {
        if (typeof(TSrc) == typeof(sbyte)) return As<TSrc, sbyte>(value);
        if (typeof(TSrc) == typeof(byte)) return As<TSrc, byte>(value);
        if (typeof(TSrc) == typeof(short)) return As<TSrc, short>(value);
        if (typeof(TSrc) == typeof(ushort)) return As<TSrc, ushort>(value);
        if (typeof(TSrc) == typeof(int)) return As<TSrc, int>(value);
        if (typeof(TSrc) == typeof(uint)) return As<TSrc, uint>(value);
        if (typeof(TSrc) == typeof(long)) return As<TSrc, long>(value);
        if (typeof(TSrc) == typeof(ulong)) return As<TSrc, ulong>(value);
        if (typeof(TSrc) == typeof(bool)) return As<TSrc, bool>(value) ? BigInteger.One : BigInteger.Zero;
        throw new NotSupportedException($"element_cast source type {typeof(TSrc).Name} is not supported.");
    }

    private static BigInteger Clamp(BigInteger value, BigInteger min, BigInteger max) =>
        value < min ? min : value > max ? max : value;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TTo As<TFrom, TTo>(TFrom value) =>
        value is TTo result ? result : throw new UnreachableException($"Expected {typeof(TTo).Name}.");
}
