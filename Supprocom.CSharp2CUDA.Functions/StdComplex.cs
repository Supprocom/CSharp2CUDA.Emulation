using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

// Formulas follow C23 Annex G.5.2 and G.6.1-G.6.5, NVIDIA/cccl complex.h (Apache-2.0 WITH LLVM-exception),
// LLVM libc++ libcxx/include/complex (Apache-2.0 WITH LLVM-exception), and Hull-Fairgrieve-Tang (1994).
internal static class StdComplex<T, TComplex, TReal>
    where T : struct, IBinaryFloatingPointIeee754<T>, IMinMaxValue<T>
    where TComplex : struct
    where TReal : struct, IComplexReal<T, TComplex>
{
    // UGG override: UGG7001
    // Why: even exponent shifts for complex square root scaling ensure exact halving of the scale exponent under sqrt.
    private const int
        SqrtHugeScaleDown = -2,
        SqrtHugeScaleUp = 1;

    private static T Two => T.One + T.One;

    private static T Half => T.One / Two;

    private static T Quarter => Half * Half;

    private static T Four => Two * Two;

    private static T Ten => T.CreateTruncating(10);

    private static T HullACrossover => T.One + Half;

    private static T HalfPi => T.Pi * Half;

    private static T QuarterPi => T.Pi * Quarter;

    internal static TComplex Multiply(T a, T b, T c, T d)
    {
        var (x, y) = StdComplexArithmetic<T, IeeeArithmetic<T>>.Multiply(a, b, c, d);
        return TReal.Create(x, y);
    }

    internal static TComplex Divide(T a, T b, T c, T d)
    {
        var (x, y) = StdComplexArithmetic<T, IeeeArithmetic<T>>.Divide(a, b, c, d);
        return TReal.Create(x, y);
    }

    internal static T Norm(TComplex z) =>
        StdComplexArithmetic<T, IeeeArithmetic<T>>.Norm(TReal.Real(z), TReal.Imag(z));

    internal static TComplex Proj(TComplex z)
    {
        var (x, y) = StdComplexArithmetic<T, IeeeArithmetic<T>>.Proj(TReal.Real(z), TReal.Imag(z));
        return TReal.Create(x, y);
    }

    internal static TComplex Polar(T rho, T theta)
    {
        if (T.IsNaN(rho) || T.IsNegative(rho))
        {
            return TReal.Create(T.NaN, T.NaN);
        }

        if (T.IsNaN(theta))
        {
            return T.IsInfinity(rho)
                ? TReal.Create(rho, theta)
                : TReal.Create(theta, theta);
        }

        if (T.IsInfinity(theta))
        {
            return T.IsInfinity(rho)
                ? TReal.Create(rho, T.NaN)
                : TReal.Create(T.NaN, T.NaN);
        }

        var x = rho * TReal.Cos(theta);
        var y = rho * TReal.Sin(theta);
        return TReal.Create(T.IsNaN(x) ? T.Zero : x, T.IsNaN(y) ? T.Zero : y);
    }

    internal static TComplex Exp(TComplex z)
    {
        var x = TReal.Real(z);
        var y = TReal.Imag(z);
        var i = y;
        if (i == T.Zero)
        {
            return TReal.Create(TReal.Exp(x), i);
        }

        if (T.IsInfinity(x))
        {
            if (x < T.Zero)
            {
                if (!T.IsFinite(i))
                {
                    i = T.One;
                }
            }
            else if (!T.IsFinite(i))
            {
                return TReal.Create(x, T.IsInfinity(i) ? T.NaN : i);
            }
        }

        var e = TReal.Exp(x);
        return TReal.Create(e * TReal.Cos(i), e * TReal.Sin(i));
    }

    internal static TComplex Log(TComplex z)
    {
        var x = TReal.Real(z);
        var y = TReal.Imag(z);
        return TReal.Create(TReal.Log(TReal.Hypot(x, y)), TReal.Atan2(y, x));
    }

    internal static TComplex Log10(TComplex z)
    {
        var ln = Log(z);
        var ln10 = TReal.Log(Ten);
        return TReal.Create(TReal.Real(ln) / ln10, TReal.Imag(ln) / ln10);
    }

    internal static TComplex Sqrt(TComplex z)
    {
        var x = TReal.Real(z);
        var y = TReal.Imag(z);
        if (T.IsInfinity(y))
        {
            return TReal.Create(T.PositiveInfinity, y);
        }

        if (T.IsInfinity(x))
        {
            if (x > T.Zero)
            {
                return TReal.Create(
                    x,
                    T.IsNaN(y) ? y : T.CopySign(T.Zero, y));
            }

            return TReal.Create(
                T.IsNaN(y) ? y : T.Zero,
                T.CopySign(x, y));
        }

        return SqrtFinite(x, y);
    }

    internal static TComplex Sin(TComplex z)
    {
        var w = Sinh(TReal.Create(-TReal.Imag(z), TReal.Real(z)));
        return TReal.Create(TReal.Imag(w), -TReal.Real(w));
    }

    internal static TComplex Cos(TComplex z) =>
        Cosh(TReal.Create(-TReal.Imag(z), TReal.Real(z)));

    internal static TComplex Tan(TComplex z)
    {
        var w = Tanh(TReal.Create(-TReal.Imag(z), TReal.Real(z)));
        return TReal.Create(TReal.Imag(w), -TReal.Real(w));
    }

    internal static TComplex Sinh(TComplex z)
    {
        var x = TReal.Real(z);
        var y = TReal.Imag(z);
        if (T.IsInfinity(x) && !T.IsFinite(y))
        {
            return TReal.Create(x, T.NaN);
        }

        if (x == T.Zero && !T.IsFinite(y))
        {
            return TReal.Create(x, T.NaN);
        }

        if (y == T.Zero && !T.IsFinite(x))
        {
            return z;
        }

        return TReal.Create(
            TReal.Sinh(x) * TReal.Cos(y),
            TReal.Cosh(x) * TReal.Sin(y));
    }

    internal static TComplex Cosh(TComplex z)
    {
        var x = TReal.Real(z);
        var y = TReal.Imag(z);
        if (T.IsInfinity(x) && !T.IsFinite(y))
        {
            return TReal.Create(T.Abs(x), T.NaN);
        }

        if (x == T.Zero && !T.IsFinite(y))
        {
            return TReal.Create(T.NaN, x);
        }

        if (x == T.Zero && y == T.Zero)
        {
            return TReal.Create(T.One, y * T.CopySign(T.One, x));
        }

        if (y == T.Zero && !T.IsFinite(x))
        {
            return TReal.Create(T.Abs(x), y * T.CopySign(T.One, x));
        }

        return TReal.Create(
            TReal.Cosh(x) * TReal.Cos(y),
            TReal.Sinh(x) * TReal.Sin(y));
    }

    internal static TComplex Tanh(TComplex z)
    {
        var x = TReal.Real(z);
        var y = TReal.Imag(z);
        if (T.IsInfinity(x))
        {
            if (!T.IsFinite(y))
            {
                return TReal.Create(T.CopySign(T.One, x), T.Zero);
            }

            var twoImag = Two * y;
            var sinSign = T.IsFinite(twoImag)
                ? TReal.Sin(twoImag)
                : TReal.Sin(y) * TReal.Cos(y);
            return TReal.Create(T.CopySign(T.One, x), T.CopySign(T.Zero, sinSign));
        }

        if (T.IsNaN(x))
        {
            return y == T.Zero ? z : TReal.Create(T.NaN, T.NaN);
        }

        if (!T.IsFinite(y))
        {
            return TReal.Create(T.NaN, T.NaN);
        }

        if (x == T.Zero)
        {
            return TReal.Create(x, TReal.Tan(y));
        }

        return TanhFinite(x, y);
    }

    internal static TComplex Acos(TComplex z)
    {
        var x = TReal.Real(z);
        var y = TReal.Imag(z);
        if (T.IsInfinity(x))
        {
            if (T.IsNaN(y))
            {
                return TReal.Create(T.NaN, x);
            }

            if (T.IsInfinity(y))
            {
                return TReal.Create(
                    x < T.Zero ? T.Pi - QuarterPi : QuarterPi,
                    T.CopySign(T.NegativeInfinity, -y));
            }

            return TReal.Create(
                x < T.Zero ? T.Pi : T.Zero,
                T.CopySign(T.NegativeInfinity, -y));
        }

        if (T.IsNaN(x))
        {
            return T.IsInfinity(y)
                ? TReal.Create(x, -y)
                : TReal.Create(T.NaN, T.NaN);
        }

        if (T.IsInfinity(y))
        {
            return TReal.Create(HalfPi, -y);
        }

        if (x == T.Zero && T.IsNaN(y))
        {
            return TReal.Create(HalfPi, y);
        }

        if (T.IsNaN(y))
        {
            return TReal.Create(T.NaN, T.NaN);
        }

        var (acosRe, _, imagMag) = InvTrigQuad1(T.Abs(x), T.Abs(y));
        return TReal.Create(
            x < T.Zero ? T.Pi - acosRe : acosRe,
            T.CopySign(imagMag, -y));
    }

    internal static TComplex Asin(TComplex z)
    {
        var x = TReal.Real(z);
        var y = TReal.Imag(z);
        if (T.IsInfinity(x))
        {
            if (T.IsNaN(y))
            {
                return TReal.Create(T.NaN, x);
            }

            if (T.IsInfinity(y))
            {
                return TReal.Create(T.CopySign(QuarterPi, x), y);
            }

            return TReal.Create(
                T.CopySign(HalfPi, x),
                T.CopySign(T.PositiveInfinity, y));
        }

        if (T.IsNaN(x))
        {
            if (T.IsInfinity(y) || y == T.Zero)
            {
                return z;
            }

            return TReal.Create(T.NaN, T.NaN);
        }

        if (T.IsInfinity(y))
        {
            return TReal.Create(T.CopySign(T.Zero, x), y);
        }

        if (T.IsNaN(y))
        {
            return TReal.Create(T.NaN, T.NaN);
        }

        var (_, asinRe, imagMag) = InvTrigQuad1(T.Abs(x), T.Abs(y));
        return TReal.Create(T.CopySign(asinRe, x), T.CopySign(imagMag, y));
    }

    internal static TComplex Atan(TComplex z)
    {
        var w = Atanh(TReal.Create(-TReal.Imag(z), TReal.Real(z)));
        return TReal.Create(TReal.Imag(w), -TReal.Real(w));
    }

    internal static TComplex Asinh(TComplex z)
    {
        var w = Asin(TReal.Create(-TReal.Imag(z), TReal.Real(z)));
        return TReal.Create(TReal.Imag(w), -TReal.Real(w));
    }

    internal static TComplex Acosh(TComplex z)
    {
        var x = TReal.Real(z);
        var y = TReal.Imag(z);
        if (T.IsInfinity(x))
        {
            if (T.IsNaN(y))
            {
                return TReal.Create(T.PositiveInfinity, T.NaN);
            }

            if (T.IsInfinity(y))
            {
                return TReal.Create(
                    T.PositiveInfinity,
                    T.CopySign(x < T.Zero ? T.Pi - QuarterPi : QuarterPi, y));
            }

            return TReal.Create(
                T.PositiveInfinity,
                T.CopySign(x < T.Zero ? T.Pi : T.Zero, y));
        }

        if (T.IsNaN(x))
        {
            return T.IsInfinity(y)
                ? TReal.Create(T.PositiveInfinity, x)
                : TReal.Create(T.NaN, T.NaN);
        }

        if (T.IsInfinity(y))
        {
            return TReal.Create(T.PositiveInfinity, T.CopySign(HalfPi, y));
        }

        if (T.IsNaN(y))
        {
            return TReal.Create(T.NaN, T.NaN);
        }

        var (acosRe, _, imagMag) = InvTrigQuad1(T.Abs(x), T.Abs(y));
        return TReal.Create(
            imagMag,
            T.CopySign(x < T.Zero ? T.Pi - acosRe : acosRe, y));
    }

    internal static TComplex Atanh(TComplex z)
    {
        var x = TReal.Real(z);
        var y = TReal.Imag(z);
        if (T.IsInfinity(x))
        {
            return TReal.Create(
                T.CopySign(T.Zero, x),
                T.IsNaN(y) ? y : T.CopySign(HalfPi, y));
        }

        if (T.IsNaN(x))
        {
            return T.IsInfinity(y)
                ? TReal.Create(T.Zero, T.CopySign(HalfPi, y))
                : TReal.Create(T.NaN, T.NaN);
        }

        if (T.IsInfinity(y))
        {
            return TReal.Create(T.CopySign(T.Zero, x), T.CopySign(HalfPi, y));
        }

        if (T.IsNaN(y))
        {
            return x == T.Zero ? z : TReal.Create(T.NaN, T.NaN);
        }

        var (re, im) = AtanhQuad1(T.Abs(x), T.Abs(y));
        return TReal.Create(T.CopySign(re, x), T.CopySign(im, y));
    }

    private static TComplex SqrtFinite(T x, T y)
    {
        if (T.IsNaN(x) || T.IsNaN(y))
        {
            return TReal.Create(T.NaN, T.NaN);
        }

        if (y == T.Zero)
        {
            if (x == T.Zero)
            {
                return TReal.Create(T.Zero, y);
            }

            return x > T.Zero
                ? TReal.Create(T.Sqrt(x), y)
                : TReal.Create(T.Zero, T.CopySign(T.Sqrt(-x), y));
        }

        var absX = T.Abs(x);
        var absY = T.Abs(y);
        var upScale = 0;
        if (absX >= TReal.SqrtHugeThreshold || absY >= TReal.SqrtHugeThreshold)
        {
            absX = TReal.ScaleB(absX, SqrtHugeScaleDown);
            absY = TReal.ScaleB(absY, SqrtHugeScaleDown);
            upScale = SqrtHugeScaleUp;
        }
        else if (absX < TReal.SqrtTinyThreshold && absY < TReal.SqrtTinyThreshold)
        {
            absX = TReal.ScaleB(absX, TReal.SqrtTinyScaleUp);
            absY = TReal.ScaleB(absY, TReal.SqrtTinyScaleUp);
            upScale = TReal.SqrtTinyScaleDown;
        }

        var r = TReal.Hypot(absX, absY);
        var u = T.Sqrt((absX * Half) + (r * Half));
        var v = absY / (Two * u);
        u = TReal.ScaleB(u, upScale);
        v = TReal.ScaleB(v, upScale);
        return x >= T.Zero
            ? TReal.Create(u, T.CopySign(v, y))
            : TReal.Create(v, T.CopySign(u, y));
    }

    private static TComplex TanhFinite(T x, T y)
    {
        var twoImag = Two * y;
        T sin2;
        T cos2;
        if (T.IsFinite(twoImag))
        {
            sin2 = TReal.Sin(twoImag);
            cos2 = TReal.Cos(twoImag);
        }
        else
        {
            var sy = TReal.Sin(y);
            var cy = TReal.Cos(y);
            sin2 = Two * sy * cy;
            cos2 = (cy * cy) - (sy * sy);
        }

        var absX = T.Abs(x);
        if (absX > TReal.TanhLargeThreshold)
        {
            var im = absX > TReal.TanhUnderflowThreshold
                ? T.CopySign(T.Zero, sin2)
                : Two * TReal.Exp(-Two * absX) * sin2;
            return TReal.Create(T.CopySign(T.One, x), im);
        }

        var twoReal = Two * x;
        var denom = TReal.Cosh(twoReal) + cos2;
        return TReal.Create(TReal.Sinh(twoReal) / denom, sin2 / denom);
    }

    private static (T AcosRe, T AsinRe, T ImagMag) InvTrigQuad1(T x, T y)
    {
        if (x == T.Zero && y == T.Zero)
        {
            return (HalfPi, T.Zero, T.Zero);
        }

        if (x >= TReal.BigThreshold || y >= TReal.BigThreshold)
        {
            var im = TReal.Log(TReal.Hypot(x / TReal.BigThreshold, y / TReal.BigThreshold))
                + TReal.Log(TReal.BigThreshold)
                + TReal.Log(Two);
            return (TReal.Atan2(y, x), TReal.Atan2(x, y), im);
        }

        if (x <= TReal.TinyThreshold && y <= TReal.TinyThreshold)
        {
            return (HalfPi - x, x, y);
        }

        var r = TReal.Hypot(x + T.One, y);
        var s = TReal.Hypot(x - T.One, y);
        var a = Half * (r + s);
        var (acosRe, asinRe) = InvTrigReal(x, y, r, s, a);
        var imagMag = InvTrigImag(x, y, r, s, a);
        return (acosRe, asinRe, imagMag);
    }

    private static (T AcosRe, T AsinRe) InvTrigReal(T x, T y, T r, T s, T a)
    {
        var b = x / a;
        if (b <= TReal.HullBCrossover)
        {
            return (TReal.Acos(b), TReal.Asin(b));
        }

        T sd;
        // UGG override: UGG7001
        // Why: x = 1 is the branch point of complex asin/acos; splitting here keeps 1 - x and x - 1 non-negative so Hull-Fairgrieve-Tang avoids cancellation.
        if (x <= T.One)
        {
            var d = Half * (a + x) * ((y * (y / (r + (x + T.One)))) + (s + (T.One - x)));
            sd = T.Sqrt(d);
        }
        else
        {
            var sum = (T.One / (r + (x + T.One))) + (T.One / (s + (x - T.One)));
            sd = y * T.Sqrt(Half * (a + x) * sum);
        }

        return (TReal.Atan2(sd, x), TReal.Atan2(x, sd));
    }

    private static T InvTrigImag(T x, T y, T r, T s, T a)
    {
        if (a > HullACrossover)
        {
            return TReal.Log(a + T.Sqrt((a * a) - T.One));
        }

        // UGG override: UGG7001
        // Why: x = 1 is the branch point of complex asin/acos; splitting here keeps 1 - x and x - 1 non-negative so Hull-Fairgrieve-Tang avoids cancellation.
        if (x < T.One)
        {
            var am1 = Half * ((y * (y / (r + (x + T.One)))) + (y * (y / (s + (T.One - x)))));
            if (am1 <= TReal.SubnormalAm1Threshold && y > T.Zero)
            {
                var sum = (T.One / (r + (x + T.One))) + (T.One / (s + (T.One - x)));
                return y * T.Sqrt(Half * (a + T.One) * sum);
            }

            return TReal.Log1P(am1 + T.Sqrt(am1 * (a + T.One)));
        }

        var am1High = Half * ((y * (y / (r + (x + T.One)))) + (s + (x - T.One)));
        return TReal.Log1P(am1High + T.Sqrt(am1High * (a + T.One)));
    }

    private static (T Re, T Im) AtanhQuad1(T x, T y)
    {
        if (x == T.One && y == T.Zero)
        {
            return (T.PositiveInfinity, T.Zero);
        }

        if (x >= TReal.BigThreshold || y >= TReal.BigThreshold)
        {
            var m = T.Max(x, y);
            var sx = x / m;
            var sy = y / m;
            return ((sx / m) / ((sx * sx) + (sy * sy)), HalfPi);
        }

        var t = T.Abs(T.One - x);
        T re;
        if (t < TReal.AtanhTinyThreshold && y < TReal.AtanhTinyThreshold)
        {
            re = Half * (TReal.Log(TReal.Hypot(T.One + x, y)) - TReal.Log(TReal.Hypot(t, y)));
        }
        else
        {
            var denom = (t * t) + (y * y);
            re = Quarter * TReal.Log1P((Four * x) / denom);
        }

        var im = Half * TReal.Atan2(Two * y, ((T.One - x) * (T.One + x)) - (y * y));
        return (re, im);
    }
}
