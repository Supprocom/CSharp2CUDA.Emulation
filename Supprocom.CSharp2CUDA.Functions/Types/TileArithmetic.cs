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

    internal static T Zero<T>()
        where T : struct =>
        typeof(T) == typeof(Fp8E8M0)
            ? throw new InvalidOperationException("Fp8E8M0 has no zero representation; supply an explicit padding value.")
            : default(T);

    internal static T PowI<T>(T value, int exponent)
    {
        RequireBasicFloat<T>("powi");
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
        RequireBasicFloat<T>("A mathematical function");
        var numbers = Numbers<T>.Of;
        return numbers.FromSingle(singleOp(numbers.ToSingle(x)));
    }

    internal static T ApplyBinaryMath<T>(T x, T y, Func<float, float, float> singleOp, Func<double, double, double> doubleOp)
    {
        if (typeof(T) == typeof(double)) return As<double, T>(doubleOp(As<T, double>(x), As<T, double>(y)));
        RequireBasicFloat<T>("A mathematical function");
        var numbers = Numbers<T>.Of;
        return numbers.FromSingle(singleOp(numbers.ToSingle(x), numbers.ToSingle(y)));
    }

    internal static T MinMax<T>(T a, T b, bool isMax, nan_propagation_mode nanMode)
    {
        RequireArithmetic<T>(isMax ? "max" : "min");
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

    // A subnormal number becomes the zero of its sign. Only float has this mode.
    internal static T FlushSubnormal<T>(T value, subnormals_rounding_mode subnormals) =>
        subnormals == subnormals_rounding_mode.round_subnormals_to_zero && value is float f && float.IsSubnormal(f)
            ? As<float, T>(MathF.CopySign(0.0f, f))
            : value;

    internal static void RequireArithmetic<T>(string operation)
    {
        if (!Numbers<T>.Of.IsArithmetic)
        {
            throw Numbers<T>.Unsupported(operation);
        }
    }

    // Sums and products with modes take the basic floating-point types, and only float can flush its subnormals.
    internal static void ValidateModes<T>(rounding_mode rounding, subnormals_rounding_mode subnormals)
    {
        RequireBasicFloat<T>("A rounding mode");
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

    private static void RequireBasicFloat<T>(string operation)
    {
        if (!Numbers<T>.Of.IsBasicFloat)
        {
            throw Numbers<T>.Unsupported(operation);
        }
    }

    private static TTo As<TFrom, TTo>(TFrom value) =>
        value is TTo result ? result : throw new UnreachableException($"Expected {typeof(TTo).Name}.");
}
