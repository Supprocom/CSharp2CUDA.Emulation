using System.Diagnostics;
using System.Runtime.CompilerServices;
using Supprocom.CSharp2CUDA.Functions.CoreMath.Double;
using Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

namespace Supprocom.CSharp2CUDA.Functions;

internal static class TileArithmetic
{
    // UGG override: UGG7001
    // Why: these are the fixed BFloat16, binary32 and TF32 sign, magnitude and normal-threshold bit patterns.
    private const ushort
        BFloat16SignBits = 0x8000,
        BFloat16MagMask = 0x7FFF,
        BFloat16MinNormal = 0x0080;

    // UGG override: UGG7001
    // Why: these are the fixed TF32 sign, magnitude and normal-threshold bit patterns.
    private const uint
        FloatSignBits = 0x80000000U,
        FloatMagMask = 0x7FFFFFFFU,
        Tf32MinNormal = 0x00800000U;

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
    // Why: a single-slot array yields default(T) without default!.
    private const int SingleSlot = 1;

    internal static T ZeroUnchecked<T>() => (new T[SingleSlot])[0];

    internal static T Zero<T>() =>
        typeof(T) == typeof(Fp8E8M0)
            ? throw new InvalidOperationException("Fp8E8M0 has no zero representation; supply an explicit padding value.")
            : ZeroUnchecked<T>();

    internal static T One<T>() => Numbers<T>.Of.One();

    internal static T FromIndex<T>(int index) => Numbers<T>.Of.FromIndex(index);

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

    internal static T Add<T>(T a, T b) => Numbers<T>.Of.Add(a, b);

    internal static T Sub<T>(T a, T b) => Numbers<T>.Of.Sub(a, b);

    internal static T Mul<T>(T a, T b) => Numbers<T>.Of.Mul(a, b);

    internal static T Div<T>(T a, T b) => Numbers<T>.Of.Div(a, b);

    internal static T FloorDiv<T>(T a, T b) => Numbers<T>.Of.FloorDiv(a, b);

    internal static T CeilDiv<T>(T a, T b) => Numbers<T>.Of.CeilDiv(a, b);

    internal static T Mod<T>(T a, T b) => Numbers<T>.Of.Mod(a, b);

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

    internal static T Negate<T>(T a) => Numbers<T>.Of.Negate(a);

    internal static T PowI<T>(T value, int exponent)
    {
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
        return FromDouble<T>(singleOp((float)ToDouble(x)));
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

        return FromDouble<T>(singleOp((float)ToDouble(x), (float)ToDouble(y)));
    }

    internal static int Compare<T>(T a, T b)
    {
        if (typeof(T) == typeof(float)) return As<T, float>(a).CompareTo(As<T, float>(b));
        if (typeof(T) == typeof(double)) return As<T, double>(a).CompareTo(As<T, double>(b));
        if (typeof(T) == typeof(Half)) return As<T, Half>(a).CompareTo(As<T, Half>(b));
        if (typeof(T) == typeof(BFloat16)) return As<T, BFloat16>(a).ToSingle().CompareTo(As<T, BFloat16>(b).ToSingle());
        if (IsFloatType<T>()) return ToDouble(a).CompareTo(ToDouble(b));
        return Comparer<T>.Default.Compare(a, b);
    }

    internal static bool Equal<T>(T a, T b)
    {
        if (typeof(T) == typeof(float)) return As<T, float>(a) == As<T, float>(b);
        if (typeof(T) == typeof(double)) return As<T, double>(a) == As<T, double>(b);
        if (typeof(T) == typeof(Half)) return As<T, Half>(a) == As<T, Half>(b);
        if (typeof(T) == typeof(BFloat16)) return As<T, BFloat16>(a) == As<T, BFloat16>(b);
        if (IsFloatType<T>()) return ToDouble(a) == ToDouble(b);
        return EqualityComparer<T>.Default.Equals(a, b);
    }

    internal static bool LessThan<T>(T a, T b) =>
        IsFloatType<T>() ? ToDouble(a) < ToDouble(b) : Comparer<T>.Default.Compare(a, b) < 0;

    internal static bool LessOrEqual<T>(T a, T b) =>
        IsFloatType<T>() ? ToDouble(a) <= ToDouble(b) : Comparer<T>.Default.Compare(a, b) <= 0;

    internal static bool GreaterThan<T>(T a, T b) =>
        IsFloatType<T>() ? ToDouble(a) > ToDouble(b) : Comparer<T>.Default.Compare(a, b) > 0;

    internal static bool GreaterOrEqual<T>(T a, T b) =>
        IsFloatType<T>() ? ToDouble(a) >= ToDouble(b) : Comparer<T>.Default.Compare(a, b) >= 0;

    internal static T MinMax<T>(T a, T b, bool isMax, nan_propagation_mode nanMode)
    {
        if (IsFloatType<T>())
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
        return IsFloatType<T>() && double.IsInfinity(ToDouble(value));
    }

    internal static bool IsNan<T>(T value)
    {
        if (typeof(T) == typeof(float)) return float.IsNaN(As<T, float>(value));
        if (typeof(T) == typeof(double)) return double.IsNaN(As<T, double>(value));
        if (typeof(T) == typeof(Half)) return Half.IsNaN(As<T, Half>(value));
        if (typeof(T) == typeof(BFloat16)) return float.IsNaN(As<T, BFloat16>(value).ToSingle());
        return IsFloatType<T>() && double.IsNaN(ToDouble(value));
    }

    internal static T BitOp<T>(T a, T b, BitOpKind kind) => Numbers<T>.Of.Bits(a, b, kind);

    internal static T FlushSubnormal<T>(T value, subnormals_rounding_mode subnormals)
    {
        if (subnormals != subnormals_rounding_mode.round_subnormals_to_zero)
        {
            return value;
        }

        if (typeof(T) == typeof(double) && value is double d)
        {
            var r = double.IsSubnormal(d) ? (double.IsNegative(d) ? -0.0 : 0.0) : d;
            return Unsafe.BitCast<double, T>(r);
        }

        if (typeof(T) == typeof(float) && value is float f)
        {
            var r = float.IsSubnormal(f) ? (float.IsNegative(f) ? -0.0f : 0.0f) : f;
            return Unsafe.BitCast<float, T>(r);
        }

        if (typeof(T) == typeof(Half) && value is Half h)
        {
            var r = Half.IsSubnormal(h) ? (Half.IsNegative(h) ? Half.NegativeZero : Half.Zero) : h;
            return Unsafe.BitCast<Half, T>(r);
        }

        if (typeof(T) == typeof(BFloat16) && value is BFloat16 bf)
        {
            var mag = bf.Bits & BFloat16MagMask;
            if (mag != 0 && mag < BFloat16MinNormal)
            {
                return Unsafe.BitCast<BFloat16, T>(new BFloat16((ushort)(bf.Bits & BFloat16SignBits)));
            }
        }

        if (typeof(T) == typeof(Tf32) && value is Tf32 tf)
        {
            var mag = tf._bits & FloatMagMask;
            if (mag != 0 && mag < Tf32MinNormal)
            {
                return Unsafe.BitCast<Tf32, T>(Unsafe.BitCast<uint, Tf32>(tf._bits & FloatSignBits));
            }
        }

        return value;
    }

    internal static T RoundExactSum<T>(ExactSum exact, rounding_mode mode)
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

    private static TTo As<TFrom, TTo>(TFrom value) =>
        value is TTo result ? result : throw new UnreachableException($"Expected {typeof(TTo).Name}.");
}
