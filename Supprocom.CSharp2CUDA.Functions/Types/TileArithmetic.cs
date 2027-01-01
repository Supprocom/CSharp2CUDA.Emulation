using System.Diagnostics;

namespace Supprocom.CSharp2CUDA.Functions;

internal static class TileArithmetic
{
    internal enum BitOpKind
    {
        And,
        Or,
        Xor,
    }

    // UGG override: UGG7001
    // Why: a single-slot array yields default(T) without default!.
    private const int SingleSlot = 1;

    internal static T ZeroUnchecked<T>() => (new T[SingleSlot])[0];

    internal static T Zero<T>() =>
        typeof(T) == typeof(Fp8E8M0)
            ? throw new InvalidOperationException("Fp8E8M0 has no zero representation; supply an explicit padding value.")
            : ZeroUnchecked<T>();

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

    private static TTo As<TFrom, TTo>(TFrom value) =>
        value is TTo result ? result : throw new UnreachableException($"Expected {typeof(TTo).Name}.");
}
