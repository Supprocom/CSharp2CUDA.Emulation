using System.Diagnostics;
using Supprocom.CSharp2CUDA.Functions.CoreMath.Double;
using Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

namespace Supprocom.CSharp2CUDA.Functions;

internal static class TileArithmetic
{
    internal enum BitOpKind
    {
        And,
        Or,
        Xor,
    }
    private const int
        ByteBits = 8,
        ShortBits = 16,
        IntBits = 32,
        LongBits = 64;

    // UGG override: UGG7001
    // Why: two's-complement signed division and remainder overflow only when dividing MinValue by -1, and a single-slot array yields default(T) without default!.
    private const int
        SignedOverflowDivisor = -1,
        SingleSlot = 1;

    internal static T ZeroUnchecked<T>() => (new T[SingleSlot])[0];

    internal static T Zero<T>() =>
        typeof(T) == typeof(Fp8E8M0)
            ? throw new InvalidOperationException("Fp8E8M0 has no zero representation; supply an explicit padding value.")
            : ZeroUnchecked<T>();

    internal static T One<T>()
    {
        if (typeof(T) == typeof(sbyte)) return As<sbyte, T>(1);
        if (typeof(T) == typeof(byte)) return As<byte, T>(1);
        if (typeof(T) == typeof(short)) return As<short, T>(1);
        if (typeof(T) == typeof(ushort)) return As<ushort, T>(1);
        if (typeof(T) == typeof(int)) return As<int, T>(1);
        if (typeof(T) == typeof(uint)) return As<uint, T>(1U);
        if (typeof(T) == typeof(long)) return As<long, T>(1L);
        if (typeof(T) == typeof(ulong)) return As<ulong, T>(1UL);
        if (typeof(T) == typeof(float)) return As<float, T>(1.0f);
        if (typeof(T) == typeof(double)) return As<double, T>(1.0);
        if (typeof(T) == typeof(Half)) return As<Half, T>(Half.One);
        if (typeof(T) == typeof(BFloat16)) return As<BFloat16, T>(BFloat16.FromSingle(1.0f));
        if (typeof(T) == typeof(Tf32)) return As<Tf32, T>(new Tf32(1.0f));
        if (typeof(T) == typeof(bool)) return As<bool, T>(true);
        return FromDouble<T>(1.0);
    }

    internal static T FromIndex<T>(int index)
    {
        if (typeof(T) == typeof(sbyte)) return As<sbyte, T>(checked((sbyte)index));
        if (typeof(T) == typeof(byte)) return As<byte, T>(checked((byte)index));
        if (typeof(T) == typeof(short)) return As<short, T>(checked((short)index));
        if (typeof(T) == typeof(ushort)) return As<ushort, T>(checked((ushort)index));
        if (typeof(T) == typeof(int)) return As<int, T>(index);
        if (typeof(T) == typeof(uint)) return As<uint, T>((uint)index);
        if (typeof(T) == typeof(long)) return As<long, T>(index);
        if (typeof(T) == typeof(ulong)) return As<ulong, T>((ulong)index);
        throw Unsupported<T>("iota");
    }

    internal static bool IsFloatType<T>() =>
        typeof(T) == typeof(float)
        || typeof(T) == typeof(double)
        || typeof(T) == typeof(Half)
        || typeof(T) == typeof(BFloat16)
        || typeof(T) == typeof(Tf32)
        || typeof(T) == typeof(Fp8E4M3)
        || typeof(T) == typeof(Fp8E5M2)
        || typeof(T) == typeof(Fp8UE5M3)
        || typeof(T) == typeof(Fp8E8M0)
        || typeof(T) == typeof(Fp6E2M3)
        || typeof(T) == typeof(Fp6E3M2)
        || typeof(T) == typeof(Fp4E2M1);

    internal static double ToDouble<T>(T value) =>
        value switch
        {
            double d => d,
            float f => f,
            Half h => (double)h,
            BFloat16 bf => bf.ToSingle(),
            Tf32 tf => (float)tf,
            Fp8E4M3 e4 => SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E4M3, e4._bits),
            Fp8E5M2 e5 => SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, e5._bits),
            Fp8UE5M3 ue5 => SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, ue5._bits),
            Fp8E8M0 e8 => SmallFloatEncoding.DecodeE8M0ToDouble(e8._bits),
            Fp6E2M3 e23 => SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E2M3, e23._bits),
            Fp6E3M2 e32 => SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E3M2, e32._bits),
            Fp4E2M1 e21 => SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E2M1, e21._bits),
            sbyte sb => sb,
            byte b => b,
            short s => s,
            ushort us => us,
            int i => i,
            uint u => u,
            long l => l,
            ulong ul => ul,
            bool flag => flag ? 1.0 : 0.0,
            _ => throw new NotSupportedException($"Type {typeof(T).Name} is not supported for floating-point tile operations."),
        };

    internal static T FromDouble<T>(double value)
    {
        if (typeof(T) == typeof(double)) return As<double, T>(value);
        if (typeof(T) == typeof(float)) return As<float, T>((float)value);
        if (typeof(T) == typeof(Half)) return As<Half, T>((Half)value);
        if (typeof(T) == typeof(BFloat16)) return As<BFloat16, T>((BFloat16)value);
        if (typeof(T) == typeof(Tf32)) return As<Tf32, T>(new Tf32(value));
        if (typeof(T) == typeof(Fp8E4M3)) return As<Fp8E4M3, T>(new Fp8E4M3(value));
        if (typeof(T) == typeof(Fp8E5M2)) return As<Fp8E5M2, T>(new Fp8E5M2(value));
        if (typeof(T) == typeof(Fp8UE5M3)) return As<Fp8UE5M3, T>(new Fp8UE5M3(value));
        if (typeof(T) == typeof(Fp8E8M0)) return As<Fp8E8M0, T>(new Fp8E8M0(value));
        if (typeof(T) == typeof(Fp6E2M3)) return As<Fp6E2M3, T>(new Fp6E2M3(value));
        if (typeof(T) == typeof(Fp6E3M2)) return As<Fp6E3M2, T>(new Fp6E3M2(value));
        if (typeof(T) == typeof(Fp4E2M1)) return As<Fp4E2M1, T>(new Fp4E2M1(value));
        throw new NotSupportedException($"Type {typeof(T).Name} is not supported for floating-point tile operations.");
    }

    // The reference's arithmetic_tile: integers and the basic floating-point types. The restricted floating-point types
    // (Tf32 and the small floats) only convert, move and take part in mma.
    internal static void RequireArithmetic<T>(string operation)
    {
        if (!TileCast.IsBasicFloat<T>() && !TileCast.IsIntegral<T>())
        {
            throw Unsupported<T>(operation);
        }
    }

    // Sums and products with modes take the basic floating-point types, and only float can flush its subnormals.
    internal static void ValidateModes<T>(rounding_mode rounding, subnormals_rounding_mode subnormals)
    {
        if (!TileCast.IsBasicFloat<T>())
        {
            throw Unsupported<T>("A rounding mode");
        }

        if (rounding is not (rounding_mode.round_ties_to_even or rounding_mode.round_toward_zero
            or rounding_mode.round_toward_negative or rounding_mode.round_toward_positive))
        {
            throw new ArgumentException($"{rounding} is not supported in arithmetic operations.", nameof(rounding));
        }

        if (subnormals != subnormals_rounding_mode.preserve_subnormals
            && (subnormals != subnormals_rounding_mode.round_subnormals_to_zero || typeof(T) != typeof(float)))
        {
            throw new ArgumentException($"{subnormals} is not supported for {typeof(T).Name}.", nameof(subnormals));
        }
    }

    internal static T Add<T>(T a, T b)
    {
        if (typeof(T) == typeof(int)) return As<int, T>(unchecked(As<T, int>(a) + As<T, int>(b)));
        if (typeof(T) == typeof(uint)) return As<uint, T>(unchecked(As<T, uint>(a) + As<T, uint>(b)));
        if (typeof(T) == typeof(long)) return As<long, T>(unchecked(As<T, long>(a) + As<T, long>(b)));
        if (typeof(T) == typeof(ulong)) return As<ulong, T>(unchecked(As<T, ulong>(a) + As<T, ulong>(b)));
        if (typeof(T) == typeof(short)) return As<short, T>(unchecked((short)(As<T, short>(a) + As<T, short>(b))));
        if (typeof(T) == typeof(ushort)) return As<ushort, T>(unchecked((ushort)(As<T, ushort>(a) + As<T, ushort>(b))));
        if (typeof(T) == typeof(sbyte)) return As<sbyte, T>(unchecked((sbyte)(As<T, sbyte>(a) + As<T, sbyte>(b))));
        if (typeof(T) == typeof(byte)) return As<byte, T>(unchecked((byte)(As<T, byte>(a) + As<T, byte>(b))));
        if (typeof(T) == typeof(float)) return As<float, T>(As<T, float>(a) + As<T, float>(b));
        if (typeof(T) == typeof(double)) return As<double, T>(As<T, double>(a) + As<T, double>(b));
        if (typeof(T) == typeof(Half)) return As<Half, T>(As<T, Half>(a) + As<T, Half>(b));
        if (typeof(T) == typeof(BFloat16)) return As<BFloat16, T>(As<T, BFloat16>(a) + As<T, BFloat16>(b));
        throw Unsupported<T>("+");
    }

    internal static T Sub<T>(T a, T b)
    {
        if (typeof(T) == typeof(int)) return As<int, T>(unchecked(As<T, int>(a) - As<T, int>(b)));
        if (typeof(T) == typeof(uint)) return As<uint, T>(unchecked(As<T, uint>(a) - As<T, uint>(b)));
        if (typeof(T) == typeof(long)) return As<long, T>(unchecked(As<T, long>(a) - As<T, long>(b)));
        if (typeof(T) == typeof(ulong)) return As<ulong, T>(unchecked(As<T, ulong>(a) - As<T, ulong>(b)));
        if (typeof(T) == typeof(short)) return As<short, T>(unchecked((short)(As<T, short>(a) - As<T, short>(b))));
        if (typeof(T) == typeof(ushort)) return As<ushort, T>(unchecked((ushort)(As<T, ushort>(a) - As<T, ushort>(b))));
        if (typeof(T) == typeof(sbyte)) return As<sbyte, T>(unchecked((sbyte)(As<T, sbyte>(a) - As<T, sbyte>(b))));
        if (typeof(T) == typeof(byte)) return As<byte, T>(unchecked((byte)(As<T, byte>(a) - As<T, byte>(b))));
        if (typeof(T) == typeof(float)) return As<float, T>(As<T, float>(a) - As<T, float>(b));
        if (typeof(T) == typeof(double)) return As<double, T>(As<T, double>(a) - As<T, double>(b));
        if (typeof(T) == typeof(Half)) return As<Half, T>(As<T, Half>(a) - As<T, Half>(b));
        if (typeof(T) == typeof(BFloat16)) return As<BFloat16, T>(As<T, BFloat16>(a) - As<T, BFloat16>(b));
        throw Unsupported<T>("-");
    }

    internal static T Mul<T>(T a, T b)
    {
        if (typeof(T) == typeof(int)) return As<int, T>(unchecked(As<T, int>(a) * As<T, int>(b)));
        if (typeof(T) == typeof(uint)) return As<uint, T>(unchecked(As<T, uint>(a) * As<T, uint>(b)));
        if (typeof(T) == typeof(long)) return As<long, T>(unchecked(As<T, long>(a) * As<T, long>(b)));
        if (typeof(T) == typeof(ulong)) return As<ulong, T>(unchecked(As<T, ulong>(a) * As<T, ulong>(b)));
        if (typeof(T) == typeof(short)) return As<short, T>(unchecked((short)(As<T, short>(a) * As<T, short>(b))));
        if (typeof(T) == typeof(ushort)) return As<ushort, T>(unchecked((ushort)(As<T, ushort>(a) * As<T, ushort>(b))));
        if (typeof(T) == typeof(sbyte)) return As<sbyte, T>(unchecked((sbyte)(As<T, sbyte>(a) * As<T, sbyte>(b))));
        if (typeof(T) == typeof(byte)) return As<byte, T>(unchecked((byte)(As<T, byte>(a) * As<T, byte>(b))));
        if (typeof(T) == typeof(float)) return As<float, T>(As<T, float>(a) * As<T, float>(b));
        if (typeof(T) == typeof(double)) return As<double, T>(As<T, double>(a) * As<T, double>(b));
        if (typeof(T) == typeof(Half)) return As<Half, T>(As<T, Half>(a) * As<T, Half>(b));
        if (typeof(T) == typeof(BFloat16)) return As<BFloat16, T>(As<T, BFloat16>(a) * As<T, BFloat16>(b));
        throw Unsupported<T>("*");
    }

    internal static T Div<T>(T a, T b)
    {
        if (typeof(T) == typeof(int)) return As<int, T>(DivSigned(As<T, int>(a), As<T, int>(b), int.MinValue));
        if (typeof(T) == typeof(uint)) return As<uint, T>(As<T, uint>(a) / As<T, uint>(b));
        if (typeof(T) == typeof(long)) return As<long, T>(DivSigned64(As<T, long>(a), As<T, long>(b)));
        if (typeof(T) == typeof(ulong)) return As<ulong, T>(As<T, ulong>(a) / As<T, ulong>(b));
        if (typeof(T) == typeof(short)) return As<short, T>(unchecked((short)DivSigned(As<T, short>(a), As<T, short>(b), short.MinValue)));
        if (typeof(T) == typeof(ushort)) return As<ushort, T>((ushort)(As<T, ushort>(a) / As<T, ushort>(b)));
        if (typeof(T) == typeof(sbyte)) return As<sbyte, T>(unchecked((sbyte)DivSigned(As<T, sbyte>(a), As<T, sbyte>(b), sbyte.MinValue)));
        if (typeof(T) == typeof(byte)) return As<byte, T>((byte)(As<T, byte>(a) / As<T, byte>(b)));
        if (typeof(T) == typeof(float)) return As<float, T>(As<T, float>(a) / As<T, float>(b));
        if (typeof(T) == typeof(double)) return As<double, T>(As<T, double>(a) / As<T, double>(b));
        if (typeof(T) == typeof(Half)) return As<Half, T>(As<T, Half>(a) / As<T, Half>(b));
        if (typeof(T) == typeof(BFloat16)) return As<BFloat16, T>(As<T, BFloat16>(a) / As<T, BFloat16>(b));
        throw Unsupported<T>("/");
    }

    internal static T FloorDiv<T>(T a, T b)
    {
        if (typeof(T) == typeof(int)) return As<int, T>((int)FloorDiv64(As<T, int>(a), As<T, int>(b), int.MinValue));
        if (typeof(T) == typeof(long)) return As<long, T>(FloorDiv64(As<T, long>(a), As<T, long>(b), long.MinValue));
        if (typeof(T) == typeof(short)) return As<short, T>(unchecked((short)FloorDiv64(As<T, short>(a), As<T, short>(b), short.MinValue)));
        if (typeof(T) == typeof(sbyte)) return As<sbyte, T>(unchecked((sbyte)FloorDiv64(As<T, sbyte>(a), As<T, sbyte>(b), sbyte.MinValue)));
        if (typeof(T) == typeof(uint) || typeof(T) == typeof(ulong) || typeof(T) == typeof(ushort) || typeof(T) == typeof(byte)) return Div(a, b);
        throw Unsupported<T>("floordiv");
    }

    internal static T CeilDiv<T>(T a, T b)
    {
        if (typeof(T) == typeof(int)) return As<int, T>((int)CeilDiv64(As<T, int>(a), As<T, int>(b), int.MinValue));
        if (typeof(T) == typeof(long)) return As<long, T>(CeilDiv64(As<T, long>(a), As<T, long>(b), long.MinValue));
        if (typeof(T) == typeof(short)) return As<short, T>(unchecked((short)CeilDiv64(As<T, short>(a), As<T, short>(b), short.MinValue)));
        if (typeof(T) == typeof(sbyte)) return As<sbyte, T>(unchecked((sbyte)CeilDiv64(As<T, sbyte>(a), As<T, sbyte>(b), sbyte.MinValue)));
        if (typeof(T) == typeof(uint)) return As<uint, T>((uint)CeilDivU64(As<T, uint>(a), As<T, uint>(b)));
        if (typeof(T) == typeof(ulong)) return As<ulong, T>(CeilDivU64(As<T, ulong>(a), As<T, ulong>(b)));
        if (typeof(T) == typeof(ushort)) return As<ushort, T>((ushort)CeilDivU64(As<T, ushort>(a), As<T, ushort>(b)));
        if (typeof(T) == typeof(byte)) return As<byte, T>((byte)CeilDivU64(As<T, byte>(a), As<T, byte>(b)));
        throw Unsupported<T>("ceildiv");
    }

    internal static T Mod<T>(T a, T b)
    {
        if (typeof(T) == typeof(int)) return As<int, T>(ModSigned(As<T, int>(a), As<T, int>(b), int.MinValue));
        if (typeof(T) == typeof(uint)) return As<uint, T>(As<T, uint>(a) % As<T, uint>(b));
        if (typeof(T) == typeof(long)) return As<long, T>(ModSigned64(As<T, long>(a), As<T, long>(b)));
        if (typeof(T) == typeof(ulong)) return As<ulong, T>(As<T, ulong>(a) % As<T, ulong>(b));
        if (typeof(T) == typeof(short)) return As<short, T>(unchecked((short)ModSigned(As<T, short>(a), As<T, short>(b), short.MinValue)));
        if (typeof(T) == typeof(ushort)) return As<ushort, T>((ushort)(As<T, ushort>(a) % As<T, ushort>(b)));
        if (typeof(T) == typeof(sbyte)) return As<sbyte, T>(unchecked((sbyte)ModSigned(As<T, sbyte>(a), As<T, sbyte>(b), sbyte.MinValue)));
        if (typeof(T) == typeof(byte)) return As<byte, T>((byte)(As<T, byte>(a) % As<T, byte>(b)));
        return TileCast.IsBasicFloat<T>() ? FromDouble<T>(ToDouble(a) % ToDouble(b)) : throw Unsupported<T>("remainder");
    }

    internal static T MulHi<T>(T a, T b)
    {
        if (typeof(T) == typeof(byte)) return As<byte, T>((byte)(((uint)As<T, byte>(a) * As<T, byte>(b)) >> ByteBits));
        if (typeof(T) == typeof(sbyte)) return As<sbyte, T>(unchecked((sbyte)(((uint)(byte)As<T, sbyte>(a) * (byte)As<T, sbyte>(b)) >> ByteBits)));
        if (typeof(T) == typeof(ushort)) return As<ushort, T>((ushort)(((uint)As<T, ushort>(a) * As<T, ushort>(b)) >> ShortBits));
        if (typeof(T) == typeof(short)) return As<short, T>(unchecked((short)(((uint)(ushort)As<T, short>(a) * (ushort)As<T, short>(b)) >> ShortBits)));
        if (typeof(T) == typeof(uint)) return As<uint, T>((uint)(((ulong)As<T, uint>(a) * As<T, uint>(b)) >> IntBits));
        if (typeof(T) == typeof(int)) return As<int, T>(unchecked((int)(((ulong)(uint)As<T, int>(a) * (uint)As<T, int>(b)) >> IntBits)));
        if (typeof(T) == typeof(ulong)) return As<ulong, T>((ulong)(((UInt128)As<T, ulong>(a) * As<T, ulong>(b)) >> LongBits));
        if (typeof(T) == typeof(long)) return As<long, T>(unchecked((long)(((UInt128)(ulong)As<T, long>(a) * (ulong)As<T, long>(b)) >> LongBits)));
        throw new NotSupportedException($"mulhi is only supported on integer types, not {typeof(T).Name}.");
    }

    internal static T Negate<T>(T a)
    {
        if (typeof(T) == typeof(sbyte)) return As<sbyte, T>(unchecked((sbyte)-As<T, sbyte>(a)));
        if (typeof(T) == typeof(short)) return As<short, T>(unchecked((short)-As<T, short>(a)));
        if (typeof(T) == typeof(int)) return As<int, T>(unchecked(-As<T, int>(a)));
        if (typeof(T) == typeof(long)) return As<long, T>(unchecked(-As<T, long>(a)));
        if (typeof(T) == typeof(byte)) return As<byte, T>(unchecked((byte)(0 - As<T, byte>(a))));
        if (typeof(T) == typeof(ushort)) return As<ushort, T>(unchecked((ushort)(0 - As<T, ushort>(a))));
        if (typeof(T) == typeof(uint)) return As<uint, T>(unchecked(0U - As<T, uint>(a)));
        if (typeof(T) == typeof(ulong)) return As<ulong, T>(unchecked(0UL - As<T, ulong>(a)));
        if (typeof(T) == typeof(float)) return As<float, T>(-As<T, float>(a));
        if (typeof(T) == typeof(double)) return As<double, T>(-As<T, double>(a));
        if (typeof(T) == typeof(Half)) return As<Half, T>(-As<T, Half>(a));
        if (typeof(T) == typeof(BFloat16)) return As<BFloat16, T>(-As<T, BFloat16>(a));
        throw Unsupported<T>("-");
    }

    internal static T PowI<T>(T value, int exponent)
    {
        if (!TileCast.IsBasicFloat<T>())
        {
            throw Unsupported<T>("powi");
        }

        var neg = exponent < 0;
        var e = neg ? unchecked((uint)-exponent) : (uint)exponent;
        var acc = One<T>();
        var cur = value;
        while (e != 0U)
        {
            if ((e & 1U) != 0U)
            {
                acc = Mul(acc, cur);
            }

            // UGG override: UGG7001
            // Why: binary exponentiation halves the integer exponent by shifting right by one bit per iteration.
            e >>= 1;
            if (e != 0U)
            {
                cur = Mul(cur, cur);
            }
        }

        return neg ? Div(One<T>(), acc) : acc;
    }

    internal static T ApplyUnaryMath<T>(T x, Func<float, float> singleOp, Func<double, double> doubleOp)
    {
        if (typeof(T) == typeof(double)) return As<double, T>(doubleOp(As<T, double>(x)));
        if (typeof(T) == typeof(float)) return As<float, T>(singleOp(As<T, float>(x)));
        if (typeof(T) == typeof(Half)) return As<Half, T>((Half)singleOp((float)As<T, Half>(x)));
        if (typeof(T) == typeof(BFloat16)) return As<BFloat16, T>(BFloat16.FromSingle(singleOp(As<T, BFloat16>(x).ToSingle())));
        throw Unsupported<T>("A mathematical function");
    }

    internal static T ApplyBinaryMath<T>(T x, T y, Func<float, float, float> singleOp, Func<double, double, double> doubleOp)
    {
        if (typeof(T) == typeof(double)) return As<double, T>(doubleOp(As<T, double>(x), As<T, double>(y)));
        if (typeof(T) == typeof(float)) return As<float, T>(singleOp(As<T, float>(x), As<T, float>(y)));
        if (typeof(T) == typeof(Half)) return As<Half, T>((Half)singleOp((float)As<T, Half>(x), (float)As<T, Half>(y)));
        if (typeof(T) == typeof(BFloat16))
        {
            var r = singleOp(As<T, BFloat16>(x).ToSingle(), As<T, BFloat16>(y).ToSingle());
            return As<BFloat16, T>(BFloat16.FromSingle(r));
        }

        throw Unsupported<T>("A mathematical function");
    }

    internal static bool Equal<T>(T a, T b)
    {
        if (typeof(T) == typeof(float)) return As<T, float>(a) == As<T, float>(b);
        if (typeof(T) == typeof(double)) return As<T, double>(a) == As<T, double>(b);
        if (typeof(T) == typeof(Half)) return As<T, Half>(a) == As<T, Half>(b);
        if (typeof(T) == typeof(BFloat16)) return As<T, BFloat16>(a) == As<T, BFloat16>(b);
        return IsFloatType<T>() ? throw Unsupported<T>("==") : EqualityComparer<T>.Default.Equals(a, b);
    }

    internal static bool LessThan<T>(T a, T b) =>
        IsArithmeticFloat<T>("<") ? ToDouble(a) < ToDouble(b) : Comparer<T>.Default.Compare(a, b) < 0;

    internal static bool LessOrEqual<T>(T a, T b) =>
        IsArithmeticFloat<T>("<=") ? ToDouble(a) <= ToDouble(b) : Comparer<T>.Default.Compare(a, b) <= 0;

    internal static bool GreaterThan<T>(T a, T b) =>
        IsArithmeticFloat<T>(">") ? ToDouble(a) > ToDouble(b) : Comparer<T>.Default.Compare(a, b) > 0;

    internal static bool GreaterOrEqual<T>(T a, T b) =>
        IsArithmeticFloat<T>(">=") ? ToDouble(a) >= ToDouble(b) : Comparer<T>.Default.Compare(a, b) >= 0;

    internal static T MinMax<T>(T a, T b, bool isMax, nan_propagation_mode nanMode)
    {
        if (IsArithmeticFloat<T>(isMax ? "max" : "min"))
        {
            var da = ToDouble(a);
            var db = ToDouble(b);
            var na = double.IsNaN(da);
            var nb = double.IsNaN(db);
            if (na || nb)
            {
                if (nanMode == nan_propagation_mode.propagate_nan || (na && nb))
                {
                    return na ? a : b;
                }

                return na ? b : a;
            }

            if (da == db)
            {
                return isMax
                    ? (double.IsNegative(da) ? b : a)
                    : (double.IsNegative(da) ? a : b);
            }

            return isMax ? (da > db ? a : b) : (da < db ? a : b);
        }

        var cmp = Comparer<T>.Default.Compare(a, b);
        return isMax ? (cmp >= 0 ? a : b) : (cmp <= 0 ? a : b);
    }

    internal static bool IsInf<T>(T value)
    {
        if (typeof(T) == typeof(float)) return float.IsInfinity(As<T, float>(value));
        if (typeof(T) == typeof(double)) return double.IsInfinity(As<T, double>(value));
        if (typeof(T) == typeof(Half)) return Half.IsInfinity(As<T, Half>(value));
        if (typeof(T) == typeof(BFloat16)) return float.IsInfinity(As<T, BFloat16>(value).ToSingle());
        return IsFloatType<T>() ? double.IsInfinity(ToDouble(value)) : throw Unsupported<T>("isinf");
    }

    internal static bool IsNan<T>(T value)
    {
        if (typeof(T) == typeof(float)) return float.IsNaN(As<T, float>(value));
        if (typeof(T) == typeof(double)) return double.IsNaN(As<T, double>(value));
        if (typeof(T) == typeof(Half)) return Half.IsNaN(As<T, Half>(value));
        if (typeof(T) == typeof(BFloat16)) return float.IsNaN(As<T, BFloat16>(value).ToSingle());
        return IsFloatType<T>() ? double.IsNaN(ToDouble(value)) : throw Unsupported<T>("isnan");
    }

    internal static T BitOp<T>(T a, T b, BitOpKind kind)
    {
        if (typeof(T) == typeof(byte)) return As<byte, T>((byte)ApplyBit(As<T, byte>(a), As<T, byte>(b), kind));
        if (typeof(T) == typeof(sbyte)) return As<sbyte, T>(unchecked((sbyte)ApplyBit((ulong)(byte)As<T, sbyte>(a), (ulong)(byte)As<T, sbyte>(b), kind)));
        if (typeof(T) == typeof(ushort)) return As<ushort, T>((ushort)ApplyBit(As<T, ushort>(a), As<T, ushort>(b), kind));
        if (typeof(T) == typeof(short)) return As<short, T>(unchecked((short)ApplyBit((ulong)(ushort)As<T, short>(a), (ulong)(ushort)As<T, short>(b), kind)));
        if (typeof(T) == typeof(uint)) return As<uint, T>((uint)ApplyBit(As<T, uint>(a), As<T, uint>(b), kind));
        if (typeof(T) == typeof(int)) return As<int, T>(unchecked((int)ApplyBit((ulong)(uint)As<T, int>(a), (ulong)(uint)As<T, int>(b), kind)));
        if (typeof(T) == typeof(ulong)) return As<ulong, T>(ApplyBit(As<T, ulong>(a), As<T, ulong>(b), kind));
        if (typeof(T) == typeof(long)) return As<long, T>(unchecked((long)ApplyBit((ulong)As<T, long>(a), (ulong)As<T, long>(b), kind)));
        if (typeof(T) == typeof(bool)) return As<bool, T>(ApplyBit(As<T, bool>(a) ? 1UL : 0UL, As<T, bool>(b) ? 1UL : 0UL, kind) != 0UL);
        throw new NotSupportedException($"Bitwise reduction is only supported on integer or bool types, not {typeof(T).Name}.");
    }

    internal static T RoundExactSum<T>(TileExact exact, rounding_mode mode)
    {
        if (typeof(T) == typeof(double)) return As<double, T>(exact.ToDouble(mode));
        if (typeof(T) == typeof(float)) return As<float, T>(exact.ToSingle(mode));
        if (typeof(T) == typeof(Half)) return As<Half, T>(exact.ToHalf(mode));
        if (typeof(T) == typeof(BFloat16)) return As<BFloat16, T>(exact.ToBFloat16(mode));
        if (typeof(T) == typeof(Tf32)) return As<Tf32, T>(exact.ToTf32(mode));
        return FromDouble<T>(exact.ToDouble(mode));
    }

    internal static float ExpF(float x) => CoreMathExpf.Exp(x);

    internal static double ExpD(double x) => CoreMathExp.Exp(x);

    internal static float Exp2F(float x) => CoreMathExp2f.Exp2(x);

    internal static double Exp2D(double x) => CoreMathExp2.Exp2(x);

    internal static float LogF(float x) => CoreMathLogf.Log(x);

    internal static double LogD(double x) => CoreMathLog.Log(x);

    internal static float Log2F(float x) => CoreMathLog2f.Log2(x);

    internal static double Log2D(double x) => CoreMathLog2.Log2(x);

    internal static float RsqrtF(float x) => CoreMathRsqrtf.Rsqrt(x);

    internal static double RsqrtD(double x) => CoreMathRsqrt.Rsqrt(x);

    internal static float SinF(float x) => CoreMathSinf.Sin(x);

    internal static double SinD(double x) => CoreMathSin.Sin(x);

    internal static float CosF(float x) => CoreMathCosf.Cos(x);

    internal static double CosD(double x) => CoreMathCos.Cos(x);

    internal static float TanF(float x) => CoreMathTanf.Tan(x);

    internal static double TanD(double x) => CoreMathTan.Tan(x);

    internal static float SinhF(float x) => CoreMathSinhf.Sinh(x);

    internal static double SinhD(double x) => CoreMathSinh.Sinh(x);

    internal static float CoshF(float x) => CoreMathCoshf.Cosh(x);

    internal static double CoshD(double x) => CoreMathCosh.Cosh(x);

    internal static float TanhF(float x) => CoreMathTanhf.Tanh(x);

    internal static double TanhD(double x) => CoreMathTanh.Tanh(x);

    internal static float PowF(float x, float y) => CoreMathPowf.Pow(x, y);

    internal static double PowD(double x, double y) => CoreMathPow.Pow(x, y);

    internal static float Atan2F(float y, float x) => CoreMathAtan2f.Atan2(y, x);

    internal static double Atan2D(double y, double x) => CoreMathAtan2.Atan2(y, x);

    private static bool IsArithmeticFloat<T>(string operation)
    {
        RequireArithmetic<T>(operation);
        return TileCast.IsBasicFloat<T>();
    }

    private static NotSupportedException Unsupported<T>(string operation) =>
        new($"{operation} is not supported on tiles of {typeof(T).Name}.");

    private static TTo As<TFrom, TTo>(TFrom value) =>
        value is TTo result ? result : throw new UnreachableException($"Expected {typeof(TTo).Name}.");

    private static int DivSigned(int a, int b, int minValue) =>
        b == 0 ? throw new DivideByZeroException() : a == minValue && b == SignedOverflowDivisor ? minValue : a / b;

    private static long DivSigned64(long a, long b) =>
        b == 0 ? throw new DivideByZeroException() : a == long.MinValue && b == SignedOverflowDivisor ? long.MinValue : a / b;

    private static int ModSigned(int a, int b, int minValue) =>
        b == 0 ? throw new DivideByZeroException() : a == minValue && b == SignedOverflowDivisor ? 0 : a % b;

    private static long ModSigned64(long a, long b) =>
        b == 0 ? throw new DivideByZeroException() : a == long.MinValue && b == SignedOverflowDivisor ? 0 : a % b;

    private static long FloorDiv64(long a, long b, long minValue)
    {
        if (b == 0)
        {
            throw new DivideByZeroException();
        }

        if (a == minValue && b == SignedOverflowDivisor)
        {
            return minValue;
        }

        var q = a / b;
        var r = a % b;
        return r != 0 && (a > 0) != (b > 0) ? q - 1 : q;
    }

    private static long CeilDiv64(long a, long b, long minValue)
    {
        if (b == 0)
        {
            throw new DivideByZeroException();
        }

        if (a == minValue && b == SignedOverflowDivisor)
        {
            return minValue;
        }

        var q = a / b;
        var r = a % b;
        return r != 0 && (a > 0) == (b > 0) ? q + 1 : q;
    }

    private static ulong CeilDivU64(ulong a, ulong b) =>
        b == 0 ? throw new DivideByZeroException() : a == 0 ? 0UL : 1UL + ((a - 1UL) / b);

    private static ulong ApplyBit(ulong a, ulong b, BitOpKind kind) =>
        kind switch
        {
            BitOpKind.And => a & b,
            BitOpKind.Or => a | b,
            _ => a ^ b,
        };
}
