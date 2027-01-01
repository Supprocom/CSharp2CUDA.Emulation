using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

// Formulas follow C23 Annex G.5.2 and G.6.1-G.6.5, NVIDIA/cccl complex.h (Apache-2.0 WITH LLVM-exception),
// LLVM libc++ libcxx/include/complex (Apache-2.0 WITH LLVM-exception), and Hull-Fairgrieve-Tang (1994).
// Every +, -, * and / rounds to T, so each precision keeps its own sequence of roundings.
internal static class StdComplexArithmetic<T, TReal>
    where T : struct,
        IAdditionOperators<T, T, T>,
        ISubtractionOperators<T, T, T>,
        IMultiplyOperators<T, T, T>,
        IDivisionOperators<T, T, T>,
        IUnaryNegationOperators<T, T>
    where TReal : struct, IComplexArithmetic<T>
{
    // UGG override: UGG7001
    // Why: libcu++ dividend-scaling clamp offsets (9 and 3) prevent intermediate overflow and underflow in complex division.
    private const int
        DividendClampLowOffset = 9,
        DividendClampHighOffset = 3;

    internal static (T Real, T Imag) Multiply(T a, T b, T c, T d)
    {
        var ac = a * c;
        var bd = b * d;
        var ad = a * d;
        var bc = b * c;
        var x = ac - bd;
        var y = ad + bc;
        if (TReal.IsNaN(x) && TReal.IsNaN(y))
        {
            return RecoverMultiplyNaN(a, b, c, d, ac, bd, ad, bc, x, y);
        }

        return (x, y);
    }

    internal static (T Real, T Imag) Divide(T a, T b, T c, T d)
    {
        if ((TReal.AreEqual(c, TReal.Zero) || TReal.AreEqual(d, TReal.Zero))
            && TReal.IsFinite(a)
            && TReal.IsFinite(b)
            && TReal.IsFinite(c + d)
            && !TReal.AreEqual(c, d))
        {
            return TReal.AreEqual(d, TReal.Zero)
                ? (a / c, b / c)
                : (b / d, -a / d);
        }

        var ilogbw = 0;
        var logbw = CudaCalls.logb(double.MaxNumber(Math.Abs(TReal.ToDouble(c)), Math.Abs(TReal.ToDouble(d))));
        if (double.IsFinite(logbw))
        {
            ilogbw = (int)logbw;
            c = ScaleB(c, -ilogbw);
            d = ScaleB(d, -ilogbw);
        }

        var ilogbz = ComputeDividendScale(ref a, ref b);
        var denom = (c * c) + (d * d);
        var scale = ilogbz - ilogbw;
        var x = ScaleB(((a * c) + (b * d)) / denom, scale);
        var y = ScaleB(((b * c) - (a * d)) / denom, scale);
        if (TReal.IsNaN(x) && TReal.IsNaN(y))
        {
            return RecoverDivideNaN(a, b, c, d, denom, logbw, x, y);
        }

        return (x, y);
    }

    internal static T Norm(T x, T y)
    {
        if (TReal.IsInfinity(x))
        {
            return TReal.Abs(x);
        }

        if (TReal.IsInfinity(y))
        {
            return TReal.Abs(y);
        }

        return (x * x) + (y * y);
    }

    internal static (T Real, T Imag) Proj(T x, T y) =>
        TReal.IsInfinity(x) || TReal.IsInfinity(y)
            ? (TReal.PositiveInfinity, TReal.CopySign(TReal.Zero, y))
            : (x, y);

    private static (T Real, T Imag) RecoverMultiplyNaN(
        T a, T b, T c, T d, T ac, T bd, T ad, T bc, T x, T y)
    {
        var recalc = false;
        if (TReal.IsInfinity(a) || TReal.IsInfinity(b))
        {
            a = TReal.CopySign(TReal.IsInfinity(a) ? TReal.One : TReal.Zero, a);
            b = TReal.CopySign(TReal.IsInfinity(b) ? TReal.One : TReal.Zero, b);
            c = TReal.IsNaN(c) ? TReal.CopySign(TReal.Zero, c) : c;
            d = TReal.IsNaN(d) ? TReal.CopySign(TReal.Zero, d) : d;
            recalc = true;
        }

        if (TReal.IsInfinity(c) || TReal.IsInfinity(d))
        {
            c = TReal.CopySign(TReal.IsInfinity(c) ? TReal.One : TReal.Zero, c);
            d = TReal.CopySign(TReal.IsInfinity(d) ? TReal.One : TReal.Zero, d);
            a = TReal.IsNaN(a) ? TReal.CopySign(TReal.Zero, a) : a;
            b = TReal.IsNaN(b) ? TReal.CopySign(TReal.Zero, b) : b;
            recalc = true;
        }

        if (!recalc && (TReal.IsInfinity(ac) || TReal.IsInfinity(bd) || TReal.IsInfinity(ad) || TReal.IsInfinity(bc)))
        {
            a = TReal.IsNaN(a) ? TReal.CopySign(TReal.Zero, a) : a;
            b = TReal.IsNaN(b) ? TReal.CopySign(TReal.Zero, b) : b;
            c = TReal.IsNaN(c) ? TReal.CopySign(TReal.Zero, c) : c;
            d = TReal.IsNaN(d) ? TReal.CopySign(TReal.Zero, d) : d;
            recalc = true;
        }

        if (!recalc)
        {
            return (x, y);
        }

        return (
            TReal.PositiveInfinity * ((a * c) - (b * d)),
            TReal.PositiveInfinity * ((a * d) + (b * c)));
    }

    private static int ComputeDividendScale(ref T a, ref T b)
    {
        if (!TReal.IsFinite(a) || !TReal.IsFinite(b) || (TReal.AreEqual(a, TReal.Zero) && TReal.AreEqual(b, TReal.Zero)))
        {
            return 0;
        }

        var expz = Math.Max(CudaCalls.ilogb(TReal.ToDouble(a)), CudaCalls.ilogb(TReal.ToDouble(b)));
        if (expz > TReal.MaxExponent)
        {
            return 0;
        }

        // UGG override: UGG7001
        // Why: libcu++ clamps the dividend exponent to [max_exponent - 10, max_exponent - 4] before scaling so numerator products neither overflow nor prematurely underflow.
        var clampedExp = Math.Clamp(expz, TReal.MaxExponent - DividendClampLowOffset, TReal.MaxExponent - DividendClampHighOffset);
        var ilogbz = Math.Max(expz - clampedExp, -TReal.MaxExponent);
        a = ScaleB(a, -ilogbz);
        b = ScaleB(b, -ilogbz);
        return ilogbz;
    }

    private static (T Real, T Imag) RecoverDivideNaN(
        T a, T b, T c, T d, T denom, double logbw, T x, T y)
    {
        if (TReal.AreEqual(denom, TReal.Zero) && (!TReal.IsNaN(a) || !TReal.IsNaN(b)))
        {
            var signedInf = TReal.CopySign(TReal.PositiveInfinity, c);
            return (signedInf * a, signedInf * b);
        }

        if ((TReal.IsInfinity(a) || TReal.IsInfinity(b)) && TReal.IsFinite(c) && TReal.IsFinite(d))
        {
            a = TReal.CopySign(TReal.IsInfinity(a) ? TReal.One : TReal.Zero, a);
            b = TReal.CopySign(TReal.IsInfinity(b) ? TReal.One : TReal.Zero, b);
            return (
                TReal.PositiveInfinity * ((a * c) + (b * d)),
                TReal.PositiveInfinity * ((b * c) - (a * d)));
        }

        if (double.IsInfinity(logbw) && logbw > 0.0 && TReal.IsFinite(a) && TReal.IsFinite(b))
        {
            c = TReal.CopySign(TReal.IsInfinity(c) ? TReal.One : TReal.Zero, c);
            d = TReal.CopySign(TReal.IsInfinity(d) ? TReal.One : TReal.Zero, d);
            return (
                TReal.Zero * ((a * c) + (b * d)),
                TReal.Zero * ((b * c) - (a * d)));
        }

        return (x, y);
    }

    private static T ScaleB(T value, int exponent) =>
        TReal.FromDouble(CudaCalls.scalbn(TReal.ToDouble(value), exponent));
}
