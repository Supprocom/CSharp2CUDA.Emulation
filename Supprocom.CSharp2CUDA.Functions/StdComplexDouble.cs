namespace Supprocom.CSharp2CUDA.Functions;

// Formulas follow C23 Annex G.5.2 and G.6.1-G.6.5, NVIDIA/cccl complex.h (Apache-2.0 WITH LLVM-exception),
// LLVM libc++ libcxx/include/complex (Apache-2.0 WITH LLVM-exception), and Hull-Fairgrieve-Tang (1994).
internal static class StdComplexDouble
{
    // UGG override: UGG7001
    // Why: IEEE 754 binary64 exponent bound (max_exponent - 1 = 1023) and libcu++ dividend-scaling clamp offsets (9 and 3) prevent intermediate overflow and underflow in complex division.
    private const int
        MaxExponent = 1023,
        DividendClampLowOffset = 9,
        DividendClampHighOffset = 3;

    // UGG override: UGG7001
    // Why: scaling thresholds for complex square root prevent overflow above DBL_MAX/4 and subnormal precision loss below DBL_MIN (2^-1022).
    private const double
        SqrtHugeThreshold = 4.494232837155789e307,
        SqrtTinyThreshold = 2.2250738585072014e-308;

    // UGG override: UGG7001
    // Why: even exponent shifts for complex square root scaling ensure exact halving of the scale exponent under sqrt.
    private const int
        SqrtHugeScaleDown = -2,
        SqrtHugeScaleUp = 1,
        SqrtTinyScaleUp = 54,
        SqrtTinyScaleDown = -27;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary64 overflow/underflow guards preserve accuracy across the entire complex plane.
    private const double
        Half = 0.5,
        Quarter = 0.25,
        Four = 4.0,
        Ten = 10.0,
        HullBCrossover = 0.6417,
        HullACrossover = 1.5,
        BigThreshold = 1e150,
        TinyThreshold = 1e-150,
        AtanhTinyThreshold = 1e-100,
        SubnormalAm1Threshold = 1e-100,
        TanhLargeThreshold = 19.5,
        TanhUnderflowThreshold = 373.0,
        HalfPi = Math.PI * Half,
        QuarterPi = Math.PI * Quarter;

    internal static CudaComplexDouble Multiply(double a, double b, double c, double d)
    {
        var ac = a * c;
        var bd = b * d;
        var ad = a * d;
        var bc = b * c;
        var x = ac - bd;
        var y = ad + bc;
        if (double.IsNaN(x) && double.IsNaN(y))
        {
            return RecoverMultiplyNaN(a, b, c, d, ac, bd, ad, bc, x, y);
        }

        return new CudaComplexDouble(x, y);
    }

    internal static CudaComplexDouble Divide(double a, double b, double c, double d)
    {
        if ((c == 0.0 || d == 0.0)
            && double.IsFinite(a)
            && double.IsFinite(b)
            && double.IsFinite(c + d)
            && c != d)
        {
            return d == 0.0
                ? new CudaComplexDouble(a / c, b / c)
                : new CudaComplexDouble(b / d, -a / d);
        }

        var ilogbw = 0;
        var logbw = CudaCalls.logb(double.MaxNumber(Math.Abs(c), Math.Abs(d)));
        if (double.IsFinite(logbw))
        {
            ilogbw = (int)logbw;
            c = CudaCalls.scalbn(c, -ilogbw);
            d = CudaCalls.scalbn(d, -ilogbw);
        }

        var ilogbz = ComputeDividendScale(ref a, ref b);
        var denom = (c * c) + (d * d);
        var scale = ilogbz - ilogbw;
        var x = CudaCalls.scalbn(((a * c) + (b * d)) / denom, scale);
        var y = CudaCalls.scalbn(((b * c) - (a * d)) / denom, scale);
        if (double.IsNaN(x) && double.IsNaN(y))
        {
            return RecoverDivideNaN(a, b, c, d, denom, logbw, x, y);
        }

        return new CudaComplexDouble(x, y);
    }

    internal static double Norm(CudaComplexDouble z)
    {
        if (double.IsInfinity(z.real()))
        {
            return Math.Abs(z.real());
        }

        if (double.IsInfinity(z.imag()))
        {
            return Math.Abs(z.imag());
        }

        return (z.real() * z.real()) + (z.imag() * z.imag());
    }

    internal static CudaComplexDouble Proj(CudaComplexDouble z) =>
        double.IsInfinity(z.real()) || double.IsInfinity(z.imag())
            ? new CudaComplexDouble(double.PositiveInfinity, Math.CopySign(0.0, z.imag()))
            : z;

    internal static CudaComplexDouble Polar(double rho, double theta)
    {
        if (double.IsNaN(rho) || double.IsNegative(rho))
        {
            return new CudaComplexDouble(double.NaN, double.NaN);
        }

        if (double.IsNaN(theta))
        {
            return double.IsInfinity(rho)
                ? new CudaComplexDouble(rho, theta)
                : new CudaComplexDouble(theta, theta);
        }

        if (double.IsInfinity(theta))
        {
            return double.IsInfinity(rho)
                ? new CudaComplexDouble(rho, double.NaN)
                : new CudaComplexDouble(double.NaN, double.NaN);
        }

        var x = rho * CudaCalls.cos(theta);
        var y = rho * CudaCalls.sin(theta);
        return new CudaComplexDouble(double.IsNaN(x) ? 0.0 : x, double.IsNaN(y) ? 0.0 : y);
    }

    internal static CudaComplexDouble Exp(CudaComplexDouble z)
    {
        var i = z.imag();
        if (i == 0.0)
        {
            return new CudaComplexDouble(CudaCalls.exp(z.real()), i);
        }

        if (double.IsInfinity(z.real()))
        {
            if (z.real() < 0.0)
            {
                if (!double.IsFinite(i))
                {
                    i = 1.0;
                }
            }
            else if (!double.IsFinite(i))
            {
                return new CudaComplexDouble(z.real(), double.IsInfinity(i) ? double.NaN : i);
            }
        }

        var e = CudaCalls.exp(z.real());
        return new CudaComplexDouble(e * CudaCalls.cos(i), e * CudaCalls.sin(i));
    }

    internal static CudaComplexDouble Log(CudaComplexDouble z) =>
        new(CudaCalls.log(CudaCalls.hypot(z.real(), z.imag())), CudaCalls.atan2(z.imag(), z.real()));

    internal static CudaComplexDouble Log10(CudaComplexDouble z)
    {
        var ln = Log(z);
        var ln10 = CudaCalls.log(Ten);
        return new CudaComplexDouble(ln.real() / ln10, ln.imag() / ln10);
    }

    internal static CudaComplexDouble Sqrt(CudaComplexDouble z)
    {
        if (double.IsInfinity(z.imag()))
        {
            return new CudaComplexDouble(double.PositiveInfinity, z.imag());
        }

        if (double.IsInfinity(z.real()))
        {
            if (z.real() > 0.0)
            {
                return new CudaComplexDouble(
                    z.real(),
                    double.IsNaN(z.imag()) ? z.imag() : Math.CopySign(0.0, z.imag()));
            }

            return new CudaComplexDouble(
                double.IsNaN(z.imag()) ? z.imag() : 0.0,
                Math.CopySign(z.real(), z.imag()));
        }

        return SqrtFinite(z.real(), z.imag());
    }

    internal static CudaComplexDouble Sin(CudaComplexDouble z)
    {
        var w = Sinh(new CudaComplexDouble(-z.imag(), z.real()));
        return new CudaComplexDouble(w.imag(), -w.real());
    }

    internal static CudaComplexDouble Cos(CudaComplexDouble z) =>
        Cosh(new CudaComplexDouble(-z.imag(), z.real()));

    internal static CudaComplexDouble Tan(CudaComplexDouble z)
    {
        var w = Tanh(new CudaComplexDouble(-z.imag(), z.real()));
        return new CudaComplexDouble(w.imag(), -w.real());
    }

    internal static CudaComplexDouble Sinh(CudaComplexDouble z)
    {
        if (double.IsInfinity(z.real()) && !double.IsFinite(z.imag()))
        {
            return new CudaComplexDouble(z.real(), double.NaN);
        }

        if (z.real() == 0.0 && !double.IsFinite(z.imag()))
        {
            return new CudaComplexDouble(z.real(), double.NaN);
        }

        if (z.imag() == 0.0 && !double.IsFinite(z.real()))
        {
            return z;
        }

        return new CudaComplexDouble(
            CudaCalls.sinh(z.real()) * CudaCalls.cos(z.imag()),
            CudaCalls.cosh(z.real()) * CudaCalls.sin(z.imag()));
    }

    internal static CudaComplexDouble Cosh(CudaComplexDouble z)
    {
        if (double.IsInfinity(z.real()) && !double.IsFinite(z.imag()))
        {
            return new CudaComplexDouble(Math.Abs(z.real()), double.NaN);
        }

        if (z.real() == 0.0 && !double.IsFinite(z.imag()))
        {
            return new CudaComplexDouble(double.NaN, z.real());
        }

        if (z.real() == 0.0 && z.imag() == 0.0)
        {
            return new CudaComplexDouble(1.0, z.imag() * Math.CopySign(1.0, z.real()));
        }

        if (z.imag() == 0.0 && !double.IsFinite(z.real()))
        {
            return new CudaComplexDouble(Math.Abs(z.real()), z.imag() * Math.CopySign(1.0, z.real()));
        }

        return new CudaComplexDouble(
            CudaCalls.cosh(z.real()) * CudaCalls.cos(z.imag()),
            CudaCalls.sinh(z.real()) * CudaCalls.sin(z.imag()));
    }

    internal static CudaComplexDouble Tanh(CudaComplexDouble z)
    {
        if (double.IsInfinity(z.real()))
        {
            if (!double.IsFinite(z.imag()))
            {
                return new CudaComplexDouble(Math.CopySign(1.0, z.real()), 0.0);
            }

            var twoImag = 2.0 * z.imag();
            var sinSign = double.IsFinite(twoImag)
                ? CudaCalls.sin(twoImag)
                : CudaCalls.sin(z.imag()) * CudaCalls.cos(z.imag());
            return new CudaComplexDouble(Math.CopySign(1.0, z.real()), Math.CopySign(0.0, sinSign));
        }

        if (double.IsNaN(z.real()))
        {
            return z.imag() == 0.0 ? z : new CudaComplexDouble(double.NaN, double.NaN);
        }

        if (!double.IsFinite(z.imag()))
        {
            return new CudaComplexDouble(double.NaN, double.NaN);
        }

        if (z.real() == 0.0)
        {
            return new CudaComplexDouble(z.real(), CudaCalls.tan(z.imag()));
        }

        return TanhFinite(z.real(), z.imag());
    }

    internal static CudaComplexDouble Acos(CudaComplexDouble z)
    {
        if (double.IsInfinity(z.real()))
        {
            if (double.IsNaN(z.imag()))
            {
                return new CudaComplexDouble(double.NaN, z.real());
            }

            if (double.IsInfinity(z.imag()))
            {
                return new CudaComplexDouble(
                    z.real() < 0.0 ? Math.PI - QuarterPi : QuarterPi,
                    Math.CopySign(double.NegativeInfinity, -z.imag()));
            }

            return new CudaComplexDouble(
                z.real() < 0.0 ? Math.PI : 0.0,
                Math.CopySign(double.NegativeInfinity, -z.imag()));
        }

        if (double.IsNaN(z.real()))
        {
            return double.IsInfinity(z.imag())
                ? new CudaComplexDouble(z.real(), -z.imag())
                : new CudaComplexDouble(double.NaN, double.NaN);
        }

        if (double.IsInfinity(z.imag()))
        {
            return new CudaComplexDouble(HalfPi, -z.imag());
        }

        if (z.real() == 0.0 && double.IsNaN(z.imag()))
        {
            return new CudaComplexDouble(HalfPi, z.imag());
        }

        if (double.IsNaN(z.imag()))
        {
            return new CudaComplexDouble(double.NaN, double.NaN);
        }

        var (acosRe, _, imagMag) = InvTrigQuad1(Math.Abs(z.real()), Math.Abs(z.imag()));
        return new CudaComplexDouble(
            z.real() < 0.0 ? Math.PI - acosRe : acosRe,
            Math.CopySign(imagMag, -z.imag()));
    }

    internal static CudaComplexDouble Asin(CudaComplexDouble z)
    {
        if (double.IsInfinity(z.real()))
        {
            if (double.IsNaN(z.imag()))
            {
                return new CudaComplexDouble(double.NaN, z.real());
            }

            if (double.IsInfinity(z.imag()))
            {
                return new CudaComplexDouble(Math.CopySign(QuarterPi, z.real()), z.imag());
            }

            return new CudaComplexDouble(
                Math.CopySign(HalfPi, z.real()),
                Math.CopySign(double.PositiveInfinity, z.imag()));
        }

        if (double.IsNaN(z.real()))
        {
            if (double.IsInfinity(z.imag()) || z.imag() == 0.0)
            {
                return z;
            }

            return new CudaComplexDouble(double.NaN, double.NaN);
        }

        if (double.IsInfinity(z.imag()))
        {
            return new CudaComplexDouble(Math.CopySign(0.0, z.real()), z.imag());
        }

        if (double.IsNaN(z.imag()))
        {
            return new CudaComplexDouble(double.NaN, double.NaN);
        }

        var (_, asinRe, imagMag) = InvTrigQuad1(Math.Abs(z.real()), Math.Abs(z.imag()));
        return new CudaComplexDouble(Math.CopySign(asinRe, z.real()), Math.CopySign(imagMag, z.imag()));
    }

    internal static CudaComplexDouble Atan(CudaComplexDouble z)
    {
        var w = Atanh(new CudaComplexDouble(-z.imag(), z.real()));
        return new CudaComplexDouble(w.imag(), -w.real());
    }

    internal static CudaComplexDouble Asinh(CudaComplexDouble z)
    {
        var w = Asin(new CudaComplexDouble(-z.imag(), z.real()));
        return new CudaComplexDouble(w.imag(), -w.real());
    }

    internal static CudaComplexDouble Acosh(CudaComplexDouble z)
    {
        if (double.IsInfinity(z.real()))
        {
            if (double.IsNaN(z.imag()))
            {
                return new CudaComplexDouble(double.PositiveInfinity, double.NaN);
            }

            if (double.IsInfinity(z.imag()))
            {
                return new CudaComplexDouble(
                    double.PositiveInfinity,
                    Math.CopySign(z.real() < 0.0 ? Math.PI - QuarterPi : QuarterPi, z.imag()));
            }

            return new CudaComplexDouble(
                double.PositiveInfinity,
                Math.CopySign(z.real() < 0.0 ? Math.PI : 0.0, z.imag()));
        }

        if (double.IsNaN(z.real()))
        {
            return double.IsInfinity(z.imag())
                ? new CudaComplexDouble(double.PositiveInfinity, z.real())
                : new CudaComplexDouble(double.NaN, double.NaN);
        }

        if (double.IsInfinity(z.imag()))
        {
            return new CudaComplexDouble(double.PositiveInfinity, Math.CopySign(HalfPi, z.imag()));
        }

        if (double.IsNaN(z.imag()))
        {
            return new CudaComplexDouble(double.NaN, double.NaN);
        }

        var (acosRe, _, imagMag) = InvTrigQuad1(Math.Abs(z.real()), Math.Abs(z.imag()));
        return new CudaComplexDouble(
            imagMag,
            Math.CopySign(z.real() < 0.0 ? Math.PI - acosRe : acosRe, z.imag()));
    }

    internal static CudaComplexDouble Atanh(CudaComplexDouble z)
    {
        if (double.IsInfinity(z.real()))
        {
            return new CudaComplexDouble(
                Math.CopySign(0.0, z.real()),
                double.IsNaN(z.imag()) ? z.imag() : Math.CopySign(HalfPi, z.imag()));
        }

        if (double.IsNaN(z.real()))
        {
            return double.IsInfinity(z.imag())
                ? new CudaComplexDouble(0.0, Math.CopySign(HalfPi, z.imag()))
                : new CudaComplexDouble(double.NaN, double.NaN);
        }

        if (double.IsInfinity(z.imag()))
        {
            return new CudaComplexDouble(Math.CopySign(0.0, z.real()), Math.CopySign(HalfPi, z.imag()));
        }

        if (double.IsNaN(z.imag()))
        {
            return z.real() == 0.0 ? z : new CudaComplexDouble(double.NaN, double.NaN);
        }

        var (re, im) = AtanhQuad1(Math.Abs(z.real()), Math.Abs(z.imag()));
        return new CudaComplexDouble(Math.CopySign(re, z.real()), Math.CopySign(im, z.imag()));
    }

    private static CudaComplexDouble RecoverMultiplyNaN(
        double a, double b, double c, double d, double ac, double bd, double ad, double bc, double x, double y)
    {
        var recalc = false;
        if (double.IsInfinity(a) || double.IsInfinity(b))
        {
            a = Math.CopySign(double.IsInfinity(a) ? 1.0 : 0.0, a);
            b = Math.CopySign(double.IsInfinity(b) ? 1.0 : 0.0, b);
            c = double.IsNaN(c) ? Math.CopySign(0.0, c) : c;
            d = double.IsNaN(d) ? Math.CopySign(0.0, d) : d;
            recalc = true;
        }

        if (double.IsInfinity(c) || double.IsInfinity(d))
        {
            c = Math.CopySign(double.IsInfinity(c) ? 1.0 : 0.0, c);
            d = Math.CopySign(double.IsInfinity(d) ? 1.0 : 0.0, d);
            a = double.IsNaN(a) ? Math.CopySign(0.0, a) : a;
            b = double.IsNaN(b) ? Math.CopySign(0.0, b) : b;
            recalc = true;
        }

        if (!recalc && (double.IsInfinity(ac) || double.IsInfinity(bd) || double.IsInfinity(ad) || double.IsInfinity(bc)))
        {
            a = double.IsNaN(a) ? Math.CopySign(0.0, a) : a;
            b = double.IsNaN(b) ? Math.CopySign(0.0, b) : b;
            c = double.IsNaN(c) ? Math.CopySign(0.0, c) : c;
            d = double.IsNaN(d) ? Math.CopySign(0.0, d) : d;
            recalc = true;
        }

        if (!recalc)
        {
            return new CudaComplexDouble(x, y);
        }

        return new CudaComplexDouble(
            double.PositiveInfinity * ((a * c) - (b * d)),
            double.PositiveInfinity * ((a * d) + (b * c)));
    }

    private static int ComputeDividendScale(ref double a, ref double b)
    {
        if (!double.IsFinite(a) || !double.IsFinite(b) || (a == 0.0 && b == 0.0))
        {
            return 0;
        }

        var expz = Math.Max(CudaCalls.ilogb(a), CudaCalls.ilogb(b));
        if (expz > MaxExponent)
        {
            return 0;
        }

        // UGG override: UGG7001
        // Why: libcu++ clamps the dividend exponent to [max_exponent - 10, max_exponent - 4] before scaling so numerator products neither overflow nor prematurely underflow.
        var clampedExp = Math.Clamp(expz, MaxExponent - DividendClampLowOffset, MaxExponent - DividendClampHighOffset);
        var ilogbz = Math.Max(expz - clampedExp, -MaxExponent);
        a = CudaCalls.scalbn(a, -ilogbz);
        b = CudaCalls.scalbn(b, -ilogbz);
        return ilogbz;
    }

    private static CudaComplexDouble RecoverDivideNaN(
        double a, double b, double c, double d, double denom, double logbw, double x, double y)
    {
        if (denom == 0.0 && (!double.IsNaN(a) || !double.IsNaN(b)))
        {
            var signedInf = Math.CopySign(double.PositiveInfinity, c);
            return new CudaComplexDouble(signedInf * a, signedInf * b);
        }

        if ((double.IsInfinity(a) || double.IsInfinity(b)) && double.IsFinite(c) && double.IsFinite(d))
        {
            a = Math.CopySign(double.IsInfinity(a) ? 1.0 : 0.0, a);
            b = Math.CopySign(double.IsInfinity(b) ? 1.0 : 0.0, b);
            return new CudaComplexDouble(
                double.PositiveInfinity * ((a * c) + (b * d)),
                double.PositiveInfinity * ((b * c) - (a * d)));
        }

        if (double.IsInfinity(logbw) && logbw > 0.0 && double.IsFinite(a) && double.IsFinite(b))
        {
            c = Math.CopySign(double.IsInfinity(c) ? 1.0 : 0.0, c);
            d = Math.CopySign(double.IsInfinity(d) ? 1.0 : 0.0, d);
            return new CudaComplexDouble(
                0.0 * ((a * c) + (b * d)),
                0.0 * ((b * c) - (a * d)));
        }

        return new CudaComplexDouble(x, y);
    }

    private static CudaComplexDouble SqrtFinite(double x, double y)
    {
        if (double.IsNaN(x) || double.IsNaN(y))
        {
            return new CudaComplexDouble(double.NaN, double.NaN);
        }

        if (y == 0.0)
        {
            if (x == 0.0)
            {
                return new CudaComplexDouble(0.0, y);
            }

            return x > 0.0
                ? new CudaComplexDouble(Math.Sqrt(x), y)
                : new CudaComplexDouble(0.0, Math.CopySign(Math.Sqrt(-x), y));
        }

        var absX = Math.Abs(x);
        var absY = Math.Abs(y);
        var upScale = 0;
        if (absX >= SqrtHugeThreshold || absY >= SqrtHugeThreshold)
        {
            absX = CudaCalls.scalbn(absX, SqrtHugeScaleDown);
            absY = CudaCalls.scalbn(absY, SqrtHugeScaleDown);
            upScale = SqrtHugeScaleUp;
        }
        else if (absX < SqrtTinyThreshold && absY < SqrtTinyThreshold)
        {
            absX = CudaCalls.scalbn(absX, SqrtTinyScaleUp);
            absY = CudaCalls.scalbn(absY, SqrtTinyScaleUp);
            upScale = SqrtTinyScaleDown;
        }

        var r = CudaCalls.hypot(absX, absY);
        var u = Math.Sqrt((absX * Half) + (r * Half));
        var v = absY / (2.0 * u);
        u = CudaCalls.scalbn(u, upScale);
        v = CudaCalls.scalbn(v, upScale);
        return x >= 0.0
            ? new CudaComplexDouble(u, Math.CopySign(v, y))
            : new CudaComplexDouble(v, Math.CopySign(u, y));
    }

    private static CudaComplexDouble TanhFinite(double x, double y)
    {
        var twoImag = 2.0 * y;
        double sin2;
        double cos2;
        if (double.IsFinite(twoImag))
        {
            sin2 = CudaCalls.sin(twoImag);
            cos2 = CudaCalls.cos(twoImag);
        }
        else
        {
            var sy = CudaCalls.sin(y);
            var cy = CudaCalls.cos(y);
            sin2 = 2.0 * sy * cy;
            cos2 = (cy * cy) - (sy * sy);
        }

        var absX = Math.Abs(x);
        if (absX > TanhLargeThreshold)
        {
            var im = absX > TanhUnderflowThreshold
                ? Math.CopySign(0.0, sin2)
                : 2.0 * CudaCalls.exp(-2.0 * absX) * sin2;
            return new CudaComplexDouble(Math.CopySign(1.0, x), im);
        }

        var twoReal = 2.0 * x;
        var denom = CudaCalls.cosh(twoReal) + cos2;
        return new CudaComplexDouble(CudaCalls.sinh(twoReal) / denom, sin2 / denom);
    }

    private static (double AcosRe, double AsinRe, double ImagMag) InvTrigQuad1(double x, double y)
    {
        if (x == 0.0 && y == 0.0)
        {
            return (HalfPi, 0.0, 0.0);
        }

        if (x >= BigThreshold || y >= BigThreshold)
        {
            var im = CudaCalls.log(CudaCalls.hypot(x / BigThreshold, y / BigThreshold))
                + CudaCalls.log(BigThreshold)
                + CudaCalls.log(2.0);
            return (CudaCalls.atan2(y, x), CudaCalls.atan2(x, y), im);
        }

        if (x <= TinyThreshold && y <= TinyThreshold)
        {
            return (HalfPi - x, x, y);
        }

        var r = CudaCalls.hypot(x + 1.0, y);
        var s = CudaCalls.hypot(x - 1.0, y);
        var a = Half * (r + s);
        var (acosRe, asinRe) = InvTrigReal(x, y, r, s, a);
        var imagMag = InvTrigImag(x, y, r, s, a);
        return (acosRe, asinRe, imagMag);
    }

    private static (double AcosRe, double AsinRe) InvTrigReal(double x, double y, double r, double s, double a)
    {
        var b = x / a;
        if (b <= HullBCrossover)
        {
            return (CudaCalls.acos(b), CudaCalls.asin(b));
        }

        double sd;
        // UGG override: UGG7001
        // Why: x = 1 is the branch point of complex asin/acos; splitting here keeps 1 - x and x - 1 non-negative so Hull-Fairgrieve-Tang avoids cancellation.
        if (x <= 1.0)
        {
            var d = Half * (a + x) * ((y * (y / (r + (x + 1.0)))) + (s + (1.0 - x)));
            sd = Math.Sqrt(d);
        }
        else
        {
            var sum = (1.0 / (r + (x + 1.0))) + (1.0 / (s + (x - 1.0)));
            sd = y * Math.Sqrt(Half * (a + x) * sum);
        }

        return (CudaCalls.atan2(sd, x), CudaCalls.atan2(x, sd));
    }

    private static double InvTrigImag(double x, double y, double r, double s, double a)
    {
        if (a > HullACrossover)
        {
            return CudaCalls.log(a + Math.Sqrt((a * a) - 1.0));
        }

        // UGG override: UGG7001
        // Why: x = 1 is the branch point of complex asin/acos; splitting here keeps 1 - x and x - 1 non-negative so Hull-Fairgrieve-Tang avoids cancellation.
        if (x < 1.0)
        {
            var am1 = Half * ((y * (y / (r + (x + 1.0)))) + (y * (y / (s + (1.0 - x)))));
            if (am1 <= SubnormalAm1Threshold && y > 0.0)
            {
                var sum = (1.0 / (r + (x + 1.0))) + (1.0 / (s + (1.0 - x)));
                return y * Math.Sqrt(Half * (a + 1.0) * sum);
            }

            return CudaCalls.log1p(am1 + Math.Sqrt(am1 * (a + 1.0)));
        }

        var am1High = Half * ((y * (y / (r + (x + 1.0)))) + (s + (x - 1.0)));
        return CudaCalls.log1p(am1High + Math.Sqrt(am1High * (a + 1.0)));
    }

    private static (double Re, double Im) AtanhQuad1(double x, double y)
    {
        if (x == 1.0 && y == 0.0)
        {
            return (double.PositiveInfinity, 0.0);
        }

        if (x >= BigThreshold || y >= BigThreshold)
        {
            var m = Math.Max(x, y);
            var sx = x / m;
            var sy = y / m;
            return ((sx / m) / ((sx * sx) + (sy * sy)), HalfPi);
        }

        var t = Math.Abs(1.0 - x);
        double re;
        if (t < AtanhTinyThreshold && y < AtanhTinyThreshold)
        {
            re = Half * (CudaCalls.log(CudaCalls.hypot(1.0 + x, y)) - CudaCalls.log(CudaCalls.hypot(t, y)));
        }
        else
        {
            var denom = (t * t) + (y * y);
            re = Quarter * CudaCalls.log1p((Four * x) / denom);
        }

        var im = Half * CudaCalls.atan2(2.0 * y, ((1.0 - x) * (1.0 + x)) - (y * y));
        return (re, im);
    }
}
