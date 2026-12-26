using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

internal static class TileCast
{
    internal static TDst Convert<TSrc, TDst>(TSrc value, rounding_mode rounding, saturation_mode saturation)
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

        var saturate = saturation == saturation_mode.saturate_finite;
        var mode = ToCudaRoundMode(rounding);
        if (IsSmallFloat<TDst>())
        {
            return ConvertToSmallFloat<TDst>(TileArithmetic.ToDouble(value), mode, saturate);
        }

        if (TileArithmetic.IsFloatType<TDst>())
        {
            return ConvertToBinaryFloat<TSrc, TDst>(value, rounding, saturate);
        }

        return ConvertToInteger<TSrc, TDst>(value, rounding);
    }

    private const int
        Fp4Bits = 4,
        Fp6Bits = 6,
        BitsPerByte = 8,
        HalfWordShift = 32;

    private const double TwoPow32 = 4294967296.0;
    private const ulong NibbleMask = 0x0FUL;
    private const ulong SixBitMask = 0x3FUL;

    internal static int BitWidth<T>()
    {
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

    internal static T WriteRawBits<T>(ulong bits) =>
        As<object, T>(WriteRawBoxed<T>(bits));

    private static object WriteRawBoxed<T>(ulong bits) =>
        TryWriteRawSmallFloat<T>(bits)
        ?? (typeof(T) == typeof(byte) ? (byte)bits
            : typeof(T) == typeof(sbyte) ? unchecked((sbyte)bits)
            : typeof(T) == typeof(ushort) ? (ushort)bits
            : typeof(T) == typeof(short) ? unchecked((short)bits)
            : typeof(T) == typeof(Half) ? BitConverter.UInt16BitsToHalf((ushort)bits)
            : typeof(T) == typeof(BFloat16) ? new BFloat16((ushort)bits)
            : typeof(T) == typeof(uint) ? (uint)bits
            : typeof(T) == typeof(int) ? unchecked((int)bits)
            : typeof(T) == typeof(float) ? BitConverter.UInt32BitsToSingle((uint)bits)
            : typeof(T) == typeof(Tf32) ? Unsafe.BitCast<uint, Tf32>((uint)bits)
            : typeof(T) == typeof(ulong) ? bits
            : typeof(T) == typeof(long) ? unchecked((long)bits)
            : typeof(T) == typeof(double) ? BitConverter.UInt64BitsToDouble(bits)
            : throw new NotSupportedException($"repack is not supported for element type {typeof(T).Name}."));

    private static object? TryWriteRawSmallFloat<T>(ulong bits)
    {
        if (typeof(T) == typeof(Fp4E2M1)) return Unsafe.BitCast<byte, Fp4E2M1>((byte)(bits & NibbleMask));
        if (typeof(T) == typeof(Fp6E2M3)) return Unsafe.BitCast<byte, Fp6E2M3>((byte)(bits & SixBitMask));
        if (typeof(T) == typeof(Fp6E3M2)) return Unsafe.BitCast<byte, Fp6E3M2>((byte)(bits & SixBitMask));
        if (typeof(T) == typeof(Fp8E4M3)) return Unsafe.BitCast<byte, Fp8E4M3>((byte)bits);
        if (typeof(T) == typeof(Fp8E5M2)) return Unsafe.BitCast<byte, Fp8E5M2>((byte)bits);
        if (typeof(T) == typeof(Fp8UE5M3)) return Unsafe.BitCast<byte, Fp8UE5M3>((byte)bits);
        if (typeof(T) == typeof(Fp8E8M0)) return Unsafe.BitCast<byte, Fp8E8M0>((byte)bits);
        return null;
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

    private static TDst ConvertToSmallFloat<TDst>(double value, cudaRoundMode mode, bool saturate)
    {
        if (typeof(TDst) == typeof(Fp8E4M3)) return Unsafe.BitCast<byte, TDst>(SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E4M3, value, saturate, mode));
        if (typeof(TDst) == typeof(Fp8E5M2)) return Unsafe.BitCast<byte, TDst>(SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E5M2, value, saturate, mode));
        if (typeof(TDst) == typeof(Fp8UE5M3)) return Unsafe.BitCast<byte, TDst>(SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, value, saturate, mode));
        if (typeof(TDst) == typeof(Fp8E8M0)) return Unsafe.BitCast<byte, TDst>(SmallFloatEncoding.EncodeDoubleToE8M0(value, saturate, mode));
        if (typeof(TDst) == typeof(Fp6E2M3)) return Unsafe.BitCast<byte, TDst>(SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M3, value, saturate, mode));
        if (typeof(TDst) == typeof(Fp6E3M2)) return Unsafe.BitCast<byte, TDst>(SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E3M2, value, saturate, mode));
        return Unsafe.BitCast<byte, TDst>(SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, value, saturate, mode));
    }

    private static TDst ConvertToBinaryFloat<TSrc, TDst>(TSrc value, rounding_mode mode, bool saturate)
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

        if (typeof(TDst) == typeof(double)) return As<double, TDst>(exact.ToDouble(mode, saturate));
        if (typeof(TDst) == typeof(float)) return As<float, TDst>(exact.ToSingle(mode, saturate));
        if (typeof(TDst) == typeof(Half)) return As<Half, TDst>(exact.ToHalf(mode, saturate));
        if (typeof(TDst) == typeof(BFloat16)) return As<BFloat16, TDst>(exact.ToBFloat16(mode, saturate));
        return As<Tf32, TDst>(exact.ToTf32(mode, saturate));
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

    private static TDst ConvertToInteger<TSrc, TDst>(TSrc value, rounding_mode mode)
    {
        var v = TileArithmetic.IsFloatType<TSrc>()
            ? RoundFloatToIntegral(TileArithmetic.ToDouble(value), mode)
            : ToBigInteger(value);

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

    private static BigInteger RoundFloatToIntegral(double value, rounding_mode mode)
    {
        if (double.IsNaN(value))
        {
            return BigInteger.Zero;
        }

        if (double.IsPositiveInfinity(value))
        {
            return (BigInteger)ulong.MaxValue;
        }

        if (double.IsNegativeInfinity(value))
        {
            return (BigInteger)long.MinValue;
        }

        var rounded = mode switch
        {
            rounding_mode.round_toward_zero => Math.Truncate(value),
            rounding_mode.round_toward_negative => Math.Floor(value),
            rounding_mode.round_toward_positive => Math.Ceiling(value),
            rounding_mode.round_ties_to_away => Math.Round(value, MidpointRounding.AwayFromZero),
            _ => Math.Round(value, MidpointRounding.ToEven),
        };
        return new BigInteger(rounded);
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
