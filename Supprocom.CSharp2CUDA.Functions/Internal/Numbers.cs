using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

internal static class Numbers
{
    private const int BitsPerByte = 8;

    // One line per type: reflection would not survive trimming.
    internal static object? Create(Type type) =>
        type == typeof(int) ? new IntegerNumbers<int>()
        : type == typeof(uint) ? new IntegerNumbers<uint>()
        : type == typeof(long) ? new IntegerNumbers<long>()
        : type == typeof(ulong) ? new IntegerNumbers<ulong>()
        : type == typeof(short) ? new IntegerNumbers<short>()
        : type == typeof(ushort) ? new IntegerNumbers<ushort>()
        : type == typeof(sbyte) ? new IntegerNumbers<sbyte>()
        : type == typeof(byte) ? new IntegerNumbers<byte>()
        : type == typeof(float) ? new FloatNumbers<float>(BinaryFormat.Single)
        : type == typeof(double) ? new FloatNumbers<double>(BinaryFormat.Double)
        : type == typeof(Half) ? new FloatNumbers<Half>(BinaryFormat.Half)
        : type == typeof(BFloat16) ? new BFloat16Numbers()
        : type == typeof(Tf32) ? new Tf32Numbers()
        : type == typeof(bool) ? new BoolNumbers()
        : type == typeof(Fp8E4M3) ? new SmallFloatNumbers<Fp8E4M3>(BinaryFormat.E4M3)
        : type == typeof(Fp8E5M2) ? new SmallFloatNumbers<Fp8E5M2>(BinaryFormat.E5M2)
        : type == typeof(Fp8UE5M3) ? new SmallFloatNumbers<Fp8UE5M3>(BinaryFormat.UE5M3)
        : type == typeof(Fp8E8M0) ? new E8M0Numbers()
        : type == typeof(Fp6E2M3) ? new SmallFloatNumbers<Fp6E2M3>(BinaryFormat.E2M3)
        : type == typeof(Fp6E3M2) ? new SmallFloatNumbers<Fp6E3M2>(BinaryFormat.E3M2)
        : type == typeof(Fp4E2M1) ? new SmallFloatNumbers<Fp4E2M1>(BinaryFormat.E2M1)
        : null;

    internal sealed class IntegerNumbers<TInteger> : Numbers<TInteger>
        where TInteger : unmanaged, IBinaryInteger<TInteger>, IMinMaxValue<TInteger>
    {
        internal override bool IsInteger => true;

        internal override int BitWidth => Unsafe.SizeOf<TInteger>() * BitsPerByte;

        internal override double ToDouble(TInteger value) => double.CreateTruncating(value);

        internal override TInteger Add(TInteger a, TInteger b) => a + b;

        internal override TInteger Sub(TInteger a, TInteger b) => a - b;

        internal override TInteger Mul(TInteger a, TInteger b) => a * b;

        internal override TInteger MulHi(TInteger a, TInteger b) =>
            TInteger.CreateTruncating((Unsigned(a) * Unsigned(b)) >> BitWidth);

        internal override TInteger Div(TInteger a, TInteger b) => Overflows(a, b) ? a : a / b;

        internal override TInteger Mod(TInteger a, TInteger b) => Overflows(a, b) ? TInteger.Zero : a % b;

        internal override TInteger FloorDiv(TInteger a, TInteger b)
        {
            var q = Div(a, b);
            return (a > TInteger.Zero) != (b > TInteger.Zero) && Mod(a, b) != TInteger.Zero ? q - TInteger.One : q;
        }

        internal override TInteger CeilDiv(TInteger a, TInteger b)
        {
            var q = Div(a, b);
            return (a > TInteger.Zero) == (b > TInteger.Zero) && Mod(a, b) != TInteger.Zero ? q + TInteger.One : q;
        }

        internal override TInteger Negate(TInteger a) => TInteger.Zero - a;

        internal override TInteger One() => TInteger.One;

        internal override TInteger FromIndex(int index) => TInteger.CreateChecked(index);

        internal override int Compare(TInteger a, TInteger b) => a.CompareTo(b);

        internal override TInteger Bits(TInteger a, TInteger b, TileArithmetic.BitOpKind kind) =>
            kind switch
            {
                TileArithmetic.BitOpKind.And => a & b,
                TileArithmetic.BitOpKind.Or => a | b,
                _ => a ^ b,
            };

        internal override BigInteger ToBigInteger(TInteger value) => BigInteger.CreateTruncating(value);

        internal override TInteger Saturate(BigInteger value) => TInteger.CreateSaturating(value);

        internal override TInteger Plus(TInteger a, TInteger b) => a + b;

        internal override TInteger Min(TInteger a, TInteger b) => a < b ? a : b;

        internal override TInteger Max(TInteger a, TInteger b) => a > b ? a : b;

        internal override TInteger Zero() => TInteger.Zero;

        internal override TInteger AllOnes() => ~TInteger.Zero;

        internal override TInteger MaxValue() => TInteger.MaxValue;

        internal override TInteger MinValue() => TInteger.MinValue;

        private UInt128 Unsigned(TInteger value) => UInt128.CreateTruncating(value) & ((UInt128.One << BitWidth) - UInt128.One);

        // The minimum value of a signed type divided by -1 does not fit the type.
        private static bool Overflows(TInteger a, TInteger b) =>
            TInteger.IsNegative(b) && b == ~TInteger.Zero && a == TInteger.MinValue;
    }

    // All floating-point types. The restricted ones (Tf32 and the small floats) only convert, move and take part in mma.
    internal abstract class FloatingNumbers<T> : Numbers<T>
    {
        internal override bool IsFloat => true;

        internal override bool Equal(T a, T b) => throw Unsupported("==");

        internal override bool IsNan(T value) => double.IsNaN(ToDouble(value));

        internal override bool IsInf(T value) => double.IsInfinity(ToDouble(value));
    }

    // The formats that exact rounding describes.
    internal abstract class BinaryNumbers<T>(BinaryFormat format) : FloatingNumbers<T>
    {
        private readonly BinaryFormat _format = format;

        internal override int BitWidth => Unsafe.SizeOf<T>() * BitsPerByte;

        internal override T Round(ExactSum exact, rounding_mode mode) => WriteRawBits(exact.ToBits(_format, mode));
    }

    // The types that the reference calls basic: they calculate, and they compare as the same number in double.
    internal abstract class BasicNumbers<T>(BinaryFormat format) : BinaryNumbers<T>(format)
    {
        internal override bool IsBasicFloat => true;

        internal override T Mod(T a, T b) => FromDouble(ToDouble(a) % ToDouble(b));

        internal override bool Equal(T a, T b) => ToDouble(a) == ToDouble(b);

        internal override bool Less(T a, T b) => ToDouble(a) < ToDouble(b);

        internal override bool LessOrEqual(T a, T b) => ToDouble(a) <= ToDouble(b);

        internal override bool Greater(T a, T b) => ToDouble(a) > ToDouble(b);

        internal override bool GreaterOrEqual(T a, T b) => ToDouble(a) >= ToDouble(b);
    }

    internal sealed class FloatNumbers<TFloat>(BinaryFormat format) : BasicNumbers<TFloat>(format)
        where TFloat : unmanaged, IBinaryFloatingPointIeee754<TFloat>
    {
        internal override double ToDouble(TFloat value) => double.CreateTruncating(value);

        internal override TFloat FromDouble(double value) => TFloat.CreateTruncating(value);

        internal override float ToSingle(TFloat value) => float.CreateTruncating(value);

        internal override TFloat FromSingle(float value) => TFloat.CreateTruncating(value);

        internal override TFloat Add(TFloat a, TFloat b) => a + b;

        internal override TFloat Sub(TFloat a, TFloat b) => a - b;

        internal override TFloat Mul(TFloat a, TFloat b) => a * b;

        internal override TFloat Div(TFloat a, TFloat b) => a / b;

        internal override TFloat Negate(TFloat a) => -a;

        internal override TFloat Plus(TFloat a, TFloat b) => a + b;

        // The second operand wins when either is NaN and between -0 and +0.
        internal override TFloat Min(TFloat a, TFloat b) => a < b ? a : b;

        internal override TFloat Max(TFloat a, TFloat b) => a > b ? a : b;

        internal override TFloat Zero() => TFloat.Zero;

        internal override TFloat MaxValue() => TFloat.PositiveInfinity;

        internal override TFloat MinValue() => TFloat.NegativeInfinity;
    }

    internal sealed class BFloat16Numbers() : BasicNumbers<BFloat16>(BinaryFormat.BFloat16)
    {
        internal override double ToDouble(BFloat16 value) => value.ToSingle();

        internal override BFloat16 FromDouble(double value) => (BFloat16)value;

        internal override float ToSingle(BFloat16 value) => value.ToSingle();

        internal override BFloat16 FromSingle(float value) => BFloat16.FromSingle(value);

        internal override BFloat16 Add(BFloat16 a, BFloat16 b) => a + b;

        internal override BFloat16 Sub(BFloat16 a, BFloat16 b) => a - b;

        internal override BFloat16 Mul(BFloat16 a, BFloat16 b) => a * b;

        internal override BFloat16 Div(BFloat16 a, BFloat16 b) => a / b;

        internal override BFloat16 Negate(BFloat16 a) => -a;
    }

    internal sealed class Tf32Numbers() : BinaryNumbers<Tf32>(BinaryFormat.Tf32)
    {
        internal override double ToDouble(Tf32 value) => (float)value;

        internal override Tf32 FromDouble(double value) => new(value);

        // TF32 bits sit above the low end of a binary32 word, and NaN and infinity take their own path.
        internal override Tf32 Round(ExactSum exact, rounding_mode mode) => exact.ToTf32(mode);
    }

    // The formats of 8 bits and fewer; they keep their subnormals.
    internal sealed class SmallFloatNumbers<T>(BinaryFormat format) : FloatingNumbers<T>
    {
        private readonly BinaryFormat _format = format;

        internal override bool IsSmallFloat => true;

        internal override int BitWidth => _format.BitWidth;

        internal override double ToDouble(T value) =>
            _format.Decode(Unsafe.BitCast<T, byte>(value));

        internal override T FromDouble(double value) => Encode(value, cudaRoundMode.cudaRoundNearest);

        internal override T Encode(double value, cudaRoundMode mode) =>
            Unsafe.BitCast<byte, T>(SmallFloatEncoding.EncodeDouble(_format, value, true, mode));
    }

    // Fp8E8M0 holds a power of two only; it has its own codes and rounds upward by default.
    internal sealed class E8M0Numbers : FloatingNumbers<Fp8E8M0>
    {
        internal override bool IsSmallFloat => true;

        internal override int BitWidth => BitsPerByte;

        internal override double ToDouble(Fp8E8M0 value) => SmallFloatEncoding.DecodeE8M0ToDouble(value._bits);

        internal override Fp8E8M0 FromDouble(double value) => Encode(value, cudaRoundMode.cudaRoundPosInf);

        internal override Fp8E8M0 Encode(double value, cudaRoundMode mode) =>
            Unsafe.BitCast<byte, Fp8E8M0>(SmallFloatEncoding.EncodeDoubleToE8M0(value, true, mode));
    }

    internal sealed class BoolNumbers : Numbers<bool>
    {
        internal override int BitWidth => 1;

        internal override double ToDouble(bool value) => value ? 1.0 : 0.0;

        internal override ulong ReadRawBits(bool value) => value ? 1UL : 0UL;

        internal override bool WriteRawBits(ulong bits) => bits != 0UL;

        internal override bool One() => true;

        internal override int Compare(bool a, bool b) => a.CompareTo(b);

        internal override bool Bits(bool a, bool b, TileArithmetic.BitOpKind kind) =>
            kind switch
            {
                TileArithmetic.BitOpKind.And => a && b,
                TileArithmetic.BitOpKind.Or => a || b,
                _ => a ^ b,
            };

        internal override BigInteger ToBigInteger(bool value) => value ? BigInteger.One : BigInteger.Zero;
    }
}

/// <summary>The operations on one element type; this class serves the types without operations of their own.</summary>
internal class Numbers<T>
{
    private const int BitsPerByte = 8;

    internal static readonly Numbers<T> Of = (Numbers<T>?)Numbers.Create(typeof(T)) ?? new Numbers<T>();

    // Bitwise operations of cooperative groups accept integers only.
    internal virtual bool IsInteger => false;

    internal virtual bool IsFloat => false;

    internal virtual bool IsBasicFloat => false;

    // The reference's arithmetic_tile.
    internal bool IsArithmetic => IsInteger || IsBasicFloat || typeof(T) == typeof(bool);

    internal virtual bool IsSmallFloat => false;

    // The bits of one element in repack; 0 means that the type has no raw bits.
    internal virtual int BitWidth => 0;

    // The width that repack shapes are checked with, before the raw bits are asked for.
    internal int StorageBits => BitWidth != 0 ? BitWidth : Unsafe.SizeOf<T>() * BitsPerByte;

    internal static NotSupportedException Unsupported(string operation) =>
        new($"{operation} is not supported on tiles of {typeof(T).Name}.");

    internal virtual double ToDouble(T value) =>
        throw new NotSupportedException($"Type {typeof(T).Name} is not supported for floating-point tile operations.");

    internal virtual T FromDouble(double value) =>
        throw new NotSupportedException($"Type {typeof(T).Name} is not supported for floating-point tile operations.");

    // The argument and result of the float math functions.
    internal virtual float ToSingle(T value) => (float)ToDouble(value);

    internal virtual T FromSingle(float value) => FromDouble(value);

    // Called for the small floats only.
    internal virtual T Encode(double value, cudaRoundMode mode) =>
        throw new UnreachableException($"Expected a small float, not {typeof(T).Name}.");

    internal virtual T Round(ExactSum exact, rounding_mode mode) => FromDouble(exact.ToDouble(mode));

    // Tiles of pointers compare for equality only.
    internal virtual bool Equal(T a, T b) => EqualityComparer<T>.Default.Equals(a, b);

    internal virtual int Compare(T a, T b) => throw Unsupported("A comparison");

    internal virtual bool Less(T a, T b) => Compare(a, b) < 0;

    internal virtual bool LessOrEqual(T a, T b) => Compare(a, b) <= 0;

    internal virtual bool Greater(T a, T b) => Compare(a, b) > 0;

    internal virtual bool GreaterOrEqual(T a, T b) => Compare(a, b) >= 0;

    internal virtual bool IsNan(T value) => throw Unsupported("isnan");

    internal virtual bool IsInf(T value) => throw Unsupported("isinf");

    internal virtual ulong ReadRawBits(T value)
    {
        if (BitWidth == 0)
        {
            throw new NotSupportedException($"repack is not supported for element type {typeof(T).Name}.");
        }

        return Unsafe.SizeOf<T>() switch
        {
            sizeof(byte) => Unsafe.BitCast<T, byte>(value),
            sizeof(ushort) => Unsafe.BitCast<T, ushort>(value),
            sizeof(uint) => Unsafe.BitCast<T, uint>(value),
            _ => Unsafe.BitCast<T, ulong>(value),
        };
    }

    internal virtual T WriteRawBits(ulong bits)
    {
        if (BitWidth == 0)
        {
            throw new NotSupportedException($"Element type {typeof(T).Name} is not supported.");
        }

        var kept = bits & (ulong.MaxValue >> ((sizeof(ulong) * BitsPerByte) - BitWidth));
        return Unsafe.SizeOf<T>() switch
        {
            sizeof(byte) => Unsafe.BitCast<byte, T>(unchecked((byte)kept)),
            sizeof(ushort) => Unsafe.BitCast<ushort, T>(unchecked((ushort)kept)),
            sizeof(uint) => Unsafe.BitCast<uint, T>(unchecked((uint)kept)),
            _ => Unsafe.BitCast<ulong, T>(kept),
        };
    }

    internal virtual T Add(T a, T b) => throw Unsupported("+");

    internal virtual T Sub(T a, T b) => throw Unsupported("-");

    internal virtual T Mul(T a, T b) => throw Unsupported("*");

    // The upper half of the product of both as unsigned numbers.
    internal virtual T MulHi(T a, T b) =>
        throw new NotSupportedException($"mulhi is only supported on integer types, not {typeof(T).Name}.");

    internal virtual T Div(T a, T b) => throw Unsupported("/");

    internal virtual T Mod(T a, T b) => throw Unsupported("remainder");

    internal virtual T FloorDiv(T a, T b) => throw Unsupported("floordiv");

    internal virtual T CeilDiv(T a, T b) => throw Unsupported("ceildiv");

    internal virtual T Negate(T a) => throw Unsupported("-");

    internal virtual T One() => FromDouble(1.0);

    internal virtual T FromIndex(int index) => throw Unsupported("iota");

    internal virtual T Bits(T a, T b, TileArithmetic.BitOpKind kind) =>
        throw new NotSupportedException($"Bitwise reduction is only supported on integer or bool types, not {typeof(T).Name}.");

    internal virtual BigInteger ToBigInteger(T value) =>
        throw new NotSupportedException($"element_cast source type {typeof(T).Name} is not supported.");

    internal virtual T Saturate(BigInteger value) =>
        throw new NotSupportedException($"element_cast target type {typeof(T).Name} is not supported.");

    internal virtual T Plus(T a, T b) =>
        throw new NotSupportedException($"cooperative_groups::plus is not supported for {typeof(T)}.");

    internal virtual T Min(T a, T b) =>
        throw new NotSupportedException($"cooperative_groups::less is not supported for {typeof(T)}.");

    internal virtual T Max(T a, T b) =>
        throw new NotSupportedException($"cooperative_groups::greater is not supported for {typeof(T)}.");

    internal virtual T Zero() => throw new NotSupportedException($"No zero identity is defined for {typeof(T)}.");

    internal virtual T AllOnes() => throw new NotSupportedException($"No all-ones identity is defined for {typeof(T)}.");

    internal virtual T MaxValue() => throw new NotSupportedException($"No maximum identity is defined for {typeof(T)}.");

    internal virtual T MinValue() => throw new NotSupportedException($"No minimum identity is defined for {typeof(T)}.");
}
