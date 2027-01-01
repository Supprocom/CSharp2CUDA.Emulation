using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

internal static class Numbers
{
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
        : type == typeof(float) ? new FloatNumbers<float>()
        : type == typeof(double) ? new FloatNumbers<double>()
        : type == typeof(Half) ? new FloatNumbers<Half>()
        : type == typeof(BFloat16) ? new BFloat16Numbers()
        : type == typeof(Tf32) ? new Tf32Numbers()
        : type == typeof(bool) ? new BoolNumbers()
        : null;

    internal sealed class IntegerNumbers<TInteger> : Numbers<TInteger>
        where TInteger : unmanaged, IBinaryInteger<TInteger>, IMinMaxValue<TInteger>
    {
        internal override bool IsInteger => true;

        internal override TInteger Add(TInteger a, TInteger b) => a + b;

        internal override TInteger Sub(TInteger a, TInteger b) => a - b;

        internal override TInteger Mul(TInteger a, TInteger b) => a * b;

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

        // Only signed types negate; the others throw as the base does.
        internal override TInteger Negate(TInteger a) => TInteger.IsNegative(TInteger.MinValue) ? TInteger.Zero - a : base.Negate(a);

        internal override TInteger One() => TInteger.One;

        internal override TInteger FromIndex(int index) => TInteger.CreateTruncating(index);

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

        // The minimum value of a signed type divided by -1 does not fit the type.
        private static bool Overflows(TInteger a, TInteger b) =>
            TInteger.IsNegative(b) && b == ~TInteger.Zero && a == TInteger.MinValue;
    }

    internal sealed class FloatNumbers<TFloat> : Numbers<TFloat>
        where TFloat : unmanaged, IBinaryFloatingPointIeee754<TFloat>
    {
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

    internal sealed class BFloat16Numbers : Numbers<BFloat16>
    {
        internal override BFloat16 Add(BFloat16 a, BFloat16 b) => a + b;

        internal override BFloat16 Sub(BFloat16 a, BFloat16 b) => a - b;

        internal override BFloat16 Mul(BFloat16 a, BFloat16 b) => a * b;

        internal override BFloat16 Div(BFloat16 a, BFloat16 b) => a / b;

        internal override BFloat16 Negate(BFloat16 a) => -a;

        internal override BFloat16 FromIndex(int index) => BFloat16.FromSingle(index);
    }

    internal sealed class Tf32Numbers : Numbers<Tf32>
    {
        internal override Tf32 FromIndex(int index) => new(index);
    }

    internal sealed class BoolNumbers : Numbers<bool>
    {
        internal override bool One() => true;

        internal override bool Bits(bool a, bool b, TileArithmetic.BitOpKind kind) =>
            kind switch
            {
                TileArithmetic.BitOpKind.And => a && b,
                TileArithmetic.BitOpKind.Or => a || b,
                _ => a ? !b : b,
            };

        internal override BigInteger ToBigInteger(bool value) => value ? BigInteger.One : BigInteger.Zero;
    }
}

/// <summary>The operations on one element type; this class serves the types without operations of their own.</summary>
internal class Numbers<T>
{
    internal static readonly Numbers<T> Of = (Numbers<T>?)Numbers.Create(typeof(T)) ?? new Numbers<T>();

    // Bitwise operations of cooperative groups accept integers only.
    internal virtual bool IsInteger => false;

    internal virtual T Add(T a, T b) => TileArithmetic.FromDouble<T>(TileArithmetic.ToDouble(a) + TileArithmetic.ToDouble(b));

    internal virtual T Sub(T a, T b) => TileArithmetic.FromDouble<T>(TileArithmetic.ToDouble(a) - TileArithmetic.ToDouble(b));

    internal virtual T Mul(T a, T b) => TileArithmetic.FromDouble<T>(TileArithmetic.ToDouble(a) * TileArithmetic.ToDouble(b));

    internal virtual T Div(T a, T b) => TileArithmetic.FromDouble<T>(TileArithmetic.ToDouble(a) / TileArithmetic.ToDouble(b));

    internal virtual T Mod(T a, T b) => TileArithmetic.FromDouble<T>(TileArithmetic.ToDouble(a) % TileArithmetic.ToDouble(b));

    internal virtual T FloorDiv(T a, T b) =>
        TileArithmetic.FromDouble<T>(Math.Floor(TileArithmetic.ToDouble(a) / TileArithmetic.ToDouble(b)));

    internal virtual T CeilDiv(T a, T b) =>
        TileArithmetic.FromDouble<T>(Math.Ceiling(TileArithmetic.ToDouble(a) / TileArithmetic.ToDouble(b)));

    internal virtual T Negate(T a) => TileArithmetic.FromDouble<T>(-TileArithmetic.ToDouble(a));

    internal virtual T One() => TileArithmetic.FromDouble<T>(1.0);

    internal virtual T FromIndex(int index) => TileArithmetic.FromDouble<T>(index);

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
