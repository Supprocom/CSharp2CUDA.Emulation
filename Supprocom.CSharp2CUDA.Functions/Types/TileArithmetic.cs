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
    // Why: a single-slot array yields default(T) without default!.
    private const int SingleSlot = 1;

    internal static T ZeroUnchecked<T>() => (new T[SingleSlot])[0];

    internal static T Zero<T>() =>
        typeof(T) == typeof(Fp8E8M0)
            ? throw new InvalidOperationException("Fp8E8M0 has no zero representation; supply an explicit padding value.")
            : ZeroUnchecked<T>();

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

    internal static T PowI<T>(T value, int exponent)
    {
        var neg = exponent < 0;
        var e = neg ? unchecked((uint)-exponent) : (uint)exponent;
        var numbers = Numbers<T>.Of;
        var acc = numbers.One();
        var cur = value;
        while (e != 0U)
        {
            if ((e & 1U) != 0U)
            {
                acc = numbers.Mul(acc, cur);
            }

            // UGG override: UGG7001
            // Why: binary exponentiation halves the integer exponent by shifting right by one bit per iteration.
            e >>= 1;
            if (e != 0U)
            {
                cur = numbers.Mul(cur, cur);
            }
        }

        return neg ? numbers.Div(numbers.One(), acc) : acc;
    }

    // double uses the double function, every other type the float function.
    internal static T ApplyUnaryMath<T>(T x, Func<float, float> singleOp, Func<double, double> doubleOp)
    {
        if (typeof(T) == typeof(double)) return As<double, T>(doubleOp(As<T, double>(x)));
        var numbers = Numbers<T>.Of;
        return numbers.FromSingle(singleOp(numbers.ToSingle(x)));
    }

    internal static T ApplyBinaryMath<T>(T x, T y, Func<float, float, float> singleOp, Func<double, double, double> doubleOp)
    {
        if (typeof(T) == typeof(double)) return As<double, T>(doubleOp(As<T, double>(x), As<T, double>(y)));
        var numbers = Numbers<T>.Of;
        return numbers.FromSingle(singleOp(numbers.ToSingle(x), numbers.ToSingle(y)));
    }

    internal static T MinMax<T>(T a, T b, bool isMax, nan_propagation_mode nanMode)
    {
        var numbers = Numbers<T>.Of;
        if (numbers.IsFloat)
        {
            var da = numbers.ToDouble(a);
            var db = numbers.ToDouble(b);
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

        var cmp = numbers.Compare(a, b);
        return isMax ? (cmp >= 0 ? a : b) : (cmp <= 0 ? a : b);
    }

    internal static T FlushSubnormal<T>(T value, subnormals_rounding_mode subnormals) =>
        subnormals == subnormals_rounding_mode.round_subnormals_to_zero ? Numbers<T>.Of.Flush(value) : value;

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
