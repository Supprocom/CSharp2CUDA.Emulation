namespace Supprocom.CSharp2CUDA.Functions;

// Formulas follow C23 Annex G.5.2 and G.6.1-G.6.5, NVIDIA/cccl complex.h (Apache-2.0 WITH LLVM-exception),
// LLVM libc++ libcxx/include/complex (Apache-2.0 WITH LLVM-exception), and Hull-Fairgrieve-Tang (1994).
internal static class StdComplexSingle
{
    // UGG override: UGG7001
    // Why: IEEE 754 binary32 exponent bound (max_exponent - 1 = 127) and libcu++ dividend-scaling clamp offsets (9 and 3) prevent intermediate overflow and underflow in complex division.
    private const int
        MaxExponent = 127,
        DividendClampLowOffset = 9,
        DividendClampHighOffset = 3;

    // UGG override: UGG7001
    // Why: scaling thresholds for complex square root prevent overflow above FLT_MAX/4 and subnormal precision loss below FLT_MIN (2^-126).
    private const float
        SqrtHugeThreshold = 8.507059e37f,
        SqrtTinyThreshold = 1.17549435e-38f;

    // UGG override: UGG7001
    // Why: even exponent shifts for complex square root scaling ensure exact halving of the scale exponent under sqrt.
    private const int
        SqrtHugeScaleDown = -2,
        SqrtHugeScaleUp = 1,
        SqrtTinyScaleUp = 26,
        SqrtTinyScaleDown = -13;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary32 overflow/underflow guards preserve accuracy across the entire complex plane.
    private const float
        Half = 0.5f,
        Quarter = 0.25f,
        Four = 4.0f,
        Ten = 10.0f,
        HullBCrossover = 0.6417f,
        HullACrossover = 1.5f,
        BigThreshold = 1e18f,
        TinyThreshold = 1e-18f,
        AtanhTinyThreshold = 1e-14f,
        SubnormalAm1Threshold = 1e-20f,
        TanhLargeThreshold = 9.5f,
        TanhUnderflowThreshold = 52.0f,
        HalfPi = MathF.PI * Half,
        QuarterPi = MathF.PI * Quarter;

    internal static CudaComplexFloat Multiply(float a, float b, float c, float d)
    {
        var ac = a * c;
        var bd = b * d;
        var ad = a * d;
        var bc = b * c;
        var x = ac - bd;
        var y = ad + bc;
        if (float.IsNaN(x) && float.IsNaN(y))
        {
            return RecoverMultiplyNaN(a, b, c, d, ac, bd, ad, bc, x, y);
        }

        return new CudaComplexFloat(x, y);
    }

    internal static CudaComplexFloat Divide(float a, float b, float c, float d)
    {
        if ((c == 0.0f || d == 0.0f)
            && float.IsFinite(a)
            && float.IsFinite(b)
            && float.IsFinite(c + d)
            && c != d)
        {
            return d == 0.0f
                ? new CudaComplexFloat(a / c, b / c)
                : new CudaComplexFloat(b / d, -a / d);
        }

        var ilogbw = 0;
        var logbw = CudaCalls.logbf(float.MaxNumber(MathF.Abs(c), MathF.Abs(d)));
        if (float.IsFinite(logbw))
        {
            ilogbw = (int)logbw;
            c = CudaCalls.scalbnf(c, -ilogbw);
            d = CudaCalls.scalbnf(d, -ilogbw);
        }

        var ilogbz = ComputeDividendScale(ref a, ref b);
        var denom = (c * c) + (d * d);
        var scale = ilogbz - ilogbw;
        var x = CudaCalls.scalbnf(((a * c) + (b * d)) / denom, scale);
        var y = CudaCalls.scalbnf(((b * c) - (a * d)) / denom, scale);
        if (float.IsNaN(x) && float.IsNaN(y))
        {
            return RecoverDivideNaN(a, b, c, d, denom, logbw, x, y);
        }

        return new CudaComplexFloat(x, y);
    }

    internal static float Norm(CudaComplexFloat z)
    {
        if (float.IsInfinity(z.real()))
        {
            return MathF.Abs(z.real());
        }

        if (float.IsInfinity(z.imag()))
        {
            return MathF.Abs(z.imag());
        }

        return (z.real() * z.real()) + (z.imag() * z.imag());
    }

    internal static CudaComplexFloat Proj(CudaComplexFloat z) =>
        float.IsInfinity(z.real()) || float.IsInfinity(z.imag())
            ? new CudaComplexFloat(float.PositiveInfinity, MathF.CopySign(0.0f, z.imag()))
            : z;

    internal static CudaComplexFloat Polar(float rho, float theta)
    {
        if (float.IsNaN(rho) || float.IsNegative(rho))
        {
            return new CudaComplexFloat(float.NaN, float.NaN);
        }

        if (float.IsNaN(theta))
        {
            return float.IsInfinity(rho)
                ? new CudaComplexFloat(rho, theta)
                : new CudaComplexFloat(theta, theta);
        }

        if (float.IsInfinity(theta))
        {
            return float.IsInfinity(rho)
                ? new CudaComplexFloat(rho, float.NaN)
                : new CudaComplexFloat(float.NaN, float.NaN);
        }

        var x = rho * CudaFloat.cosf(theta);
        var y = rho * CudaFloat.sinf(theta);
        return new CudaComplexFloat(float.IsNaN(x) ? 0.0f : x, float.IsNaN(y) ? 0.0f : y);
    }

    internal static CudaComplexFloat Exp(CudaComplexFloat z)
    {
        var i = z.imag();
        if (i == 0.0f)
        {
            return new CudaComplexFloat(CudaFloat.expf(z.real()), i);
        }

        if (float.IsInfinity(z.real()))
        {
            if (z.real() < 0.0f)
            {
                if (!float.IsFinite(i))
                {
                    i = 1.0f;
                }
            }
            else if (!float.IsFinite(i))
            {
                return new CudaComplexFloat(z.real(), float.IsInfinity(i) ? float.NaN : i);
            }
        }

        var e = CudaFloat.expf(z.real());
        return new CudaComplexFloat(e * CudaFloat.cosf(i), e * CudaFloat.sinf(i));
    }

    internal static CudaComplexFloat Log(CudaComplexFloat z) =>
        new(CudaFloat.logf(CudaFloat.hypotf(z.real(), z.imag())), CudaFloat.atan2f(z.imag(), z.real()));

    internal static CudaComplexFloat Log10(CudaComplexFloat z)
    {
        var ln = Log(z);
        var ln10 = CudaFloat.logf(Ten);
        return new CudaComplexFloat(ln.real() / ln10, ln.imag() / ln10);
    }

    internal static CudaComplexFloat Sqrt(CudaComplexFloat z)
    {
        if (float.IsInfinity(z.imag()))
        {
            return new CudaComplexFloat(float.PositiveInfinity, z.imag());
        }

        if (float.IsInfinity(z.real()))
        {
            if (z.real() > 0.0f)
            {
                return new CudaComplexFloat(
                    z.real(),
                    float.IsNaN(z.imag()) ? z.imag() : MathF.CopySign(0.0f, z.imag()));
            }

            return new CudaComplexFloat(
                float.IsNaN(z.imag()) ? z.imag() : 0.0f,
                MathF.CopySign(z.real(), z.imag()));
        }

        return SqrtFinite(z.real(), z.imag());
    }

    internal static CudaComplexFloat Sin(CudaComplexFloat z)
    {
        var w = Sinh(new CudaComplexFloat(-z.imag(), z.real()));
        return new CudaComplexFloat(w.imag(), -w.real());
    }

    internal static CudaComplexFloat Cos(CudaComplexFloat z) =>
        Cosh(new CudaComplexFloat(-z.imag(), z.real()));

    internal static CudaComplexFloat Tan(CudaComplexFloat z)
    {
        var w = Tanh(new CudaComplexFloat(-z.imag(), z.real()));
        return new CudaComplexFloat(w.imag(), -w.real());
    }

    internal static CudaComplexFloat Sinh(CudaComplexFloat z)
    {
        if (float.IsInfinity(z.real()) && !float.IsFinite(z.imag()))
        {
            return new CudaComplexFloat(z.real(), float.NaN);
        }

        if (z.real() == 0.0f && !float.IsFinite(z.imag()))
        {
            return new CudaComplexFloat(z.real(), float.NaN);
        }

        if (z.imag() == 0.0f && !float.IsFinite(z.real()))
        {
            return z;
        }

        return new CudaComplexFloat(
            CudaFloat.sinhf(z.real()) * CudaFloat.cosf(z.imag()),
            CudaFloat.coshf(z.real()) * CudaFloat.sinf(z.imag()));
    }

    internal static CudaComplexFloat Cosh(CudaComplexFloat z)
    {
        if (float.IsInfinity(z.real()) && !float.IsFinite(z.imag()))
        {
            return new CudaComplexFloat(MathF.Abs(z.real()), float.NaN);
        }

        if (z.real() == 0.0f && !float.IsFinite(z.imag()))
        {
            return new CudaComplexFloat(float.NaN, z.real());
        }

        if (z.real() == 0.0f && z.imag() == 0.0f)
        {
            return new CudaComplexFloat(1.0f, z.imag() * MathF.CopySign(1.0f, z.real()));
        }

        if (z.imag() == 0.0f && !float.IsFinite(z.real()))
        {
            return new CudaComplexFloat(MathF.Abs(z.real()), z.imag() * MathF.CopySign(1.0f, z.real()));
        }

        return new CudaComplexFloat(
            CudaFloat.coshf(z.real()) * CudaFloat.cosf(z.imag()),
            CudaFloat.sinhf(z.real()) * CudaFloat.sinf(z.imag()));
    }

    internal static CudaComplexFloat Tanh(CudaComplexFloat z)
    {
        if (float.IsInfinity(z.real()))
        {
            if (!float.IsFinite(z.imag()))
            {
                return new CudaComplexFloat(MathF.CopySign(1.0f, z.real()), 0.0f);
            }

            var twoImag = 2.0f * z.imag();
            var sinSign = float.IsFinite(twoImag)
                ? CudaFloat.sinf(twoImag)
                : CudaFloat.sinf(z.imag()) * CudaFloat.cosf(z.imag());
            return new CudaComplexFloat(MathF.CopySign(1.0f, z.real()), MathF.CopySign(0.0f, sinSign));
        }

        if (float.IsNaN(z.real()))
        {
            return z.imag() == 0.0f ? z : new CudaComplexFloat(float.NaN, float.NaN);
        }

        if (!float.IsFinite(z.imag()))
        {
            return new CudaComplexFloat(float.NaN, float.NaN);
        }

        if (z.real() == 0.0f)
        {
            return new CudaComplexFloat(z.real(), CudaFloat.tanf(z.imag()));
        }

        return TanhFinite(z.real(), z.imag());
    }

    internal static CudaComplexFloat Acos(CudaComplexFloat z)
    {
        if (float.IsInfinity(z.real()))
        {
            if (float.IsNaN(z.imag()))
            {
                return new CudaComplexFloat(float.NaN, z.real());
            }

            if (float.IsInfinity(z.imag()))
            {
                return new CudaComplexFloat(
                    z.real() < 0.0f ? MathF.PI - QuarterPi : QuarterPi,
                    MathF.CopySign(float.NegativeInfinity, -z.imag()));
            }

            return new CudaComplexFloat(
                z.real() < 0.0f ? MathF.PI : 0.0f,
                MathF.CopySign(float.NegativeInfinity, -z.imag()));
        }

        if (float.IsNaN(z.real()))
        {
            return float.IsInfinity(z.imag())
                ? new CudaComplexFloat(z.real(), -z.imag())
                : new CudaComplexFloat(float.NaN, float.NaN);
        }

        if (float.IsInfinity(z.imag()))
        {
            return new CudaComplexFloat(HalfPi, -z.imag());
        }

        if (z.real() == 0.0f && float.IsNaN(z.imag()))
        {
            return new CudaComplexFloat(HalfPi, z.imag());
        }

        if (float.IsNaN(z.imag()))
        {
            return new CudaComplexFloat(float.NaN, float.NaN);
        }

        var (acosRe, _, imagMag) = InvTrigQuad1(MathF.Abs(z.real()), MathF.Abs(z.imag()));
        return new CudaComplexFloat(
            z.real() < 0.0f ? MathF.PI - acosRe : acosRe,
            MathF.CopySign(imagMag, -z.imag()));
    }

    internal static CudaComplexFloat Asin(CudaComplexFloat z)
    {
        if (float.IsInfinity(z.real()))
        {
            if (float.IsNaN(z.imag()))
            {
                return new CudaComplexFloat(float.NaN, z.real());
            }

            if (float.IsInfinity(z.imag()))
            {
                return new CudaComplexFloat(MathF.CopySign(QuarterPi, z.real()), z.imag());
            }

            return new CudaComplexFloat(
                MathF.CopySign(HalfPi, z.real()),
                MathF.CopySign(float.PositiveInfinity, z.imag()));
        }

        if (float.IsNaN(z.real()))
        {
            if (float.IsInfinity(z.imag()) || z.imag() == 0.0f)
            {
                return z;
            }

            return new CudaComplexFloat(float.NaN, float.NaN);
        }

        if (float.IsInfinity(z.imag()))
        {
            return new CudaComplexFloat(MathF.CopySign(0.0f, z.real()), z.imag());
        }

        if (float.IsNaN(z.imag()))
        {
            return new CudaComplexFloat(float.NaN, float.NaN);
        }

        var (_, asinRe, imagMag) = InvTrigQuad1(MathF.Abs(z.real()), MathF.Abs(z.imag()));
        return new CudaComplexFloat(MathF.CopySign(asinRe, z.real()), MathF.CopySign(imagMag, z.imag()));
    }

    internal static CudaComplexFloat Atan(CudaComplexFloat z)
    {
        var w = Atanh(new CudaComplexFloat(-z.imag(), z.real()));
        return new CudaComplexFloat(w.imag(), -w.real());
    }

    internal static CudaComplexFloat Asinh(CudaComplexFloat z)
    {
        var w = Asin(new CudaComplexFloat(-z.imag(), z.real()));
        return new CudaComplexFloat(w.imag(), -w.real());
    }

    internal static CudaComplexFloat Acosh(CudaComplexFloat z)
    {
        if (float.IsInfinity(z.real()))
        {
            if (float.IsNaN(z.imag()))
            {
                return new CudaComplexFloat(float.PositiveInfinity, float.NaN);
            }

            if (float.IsInfinity(z.imag()))
            {
                return new CudaComplexFloat(
                    float.PositiveInfinity,
                    MathF.CopySign(z.real() < 0.0f ? MathF.PI - QuarterPi : QuarterPi, z.imag()));
            }

            return new CudaComplexFloat(
                float.PositiveInfinity,
                MathF.CopySign(z.real() < 0.0f ? MathF.PI : 0.0f, z.imag()));
        }

        if (float.IsNaN(z.real()))
        {
            return float.IsInfinity(z.imag())
                ? new CudaComplexFloat(float.PositiveInfinity, z.real())
                : new CudaComplexFloat(float.NaN, float.NaN);
        }

        if (float.IsInfinity(z.imag()))
        {
            return new CudaComplexFloat(float.PositiveInfinity, MathF.CopySign(HalfPi, z.imag()));
        }

        if (float.IsNaN(z.imag()))
        {
            return new CudaComplexFloat(float.NaN, float.NaN);
        }

        var (acosRe, _, imagMag) = InvTrigQuad1(MathF.Abs(z.real()), MathF.Abs(z.imag()));
        return new CudaComplexFloat(
            imagMag,
            MathF.CopySign(z.real() < 0.0f ? MathF.PI - acosRe : acosRe, z.imag()));
    }

    internal static CudaComplexFloat Atanh(CudaComplexFloat z)
    {
        if (float.IsInfinity(z.real()))
        {
            return new CudaComplexFloat(
                MathF.CopySign(0.0f, z.real()),
                float.IsNaN(z.imag()) ? z.imag() : MathF.CopySign(HalfPi, z.imag()));
        }

        if (float.IsNaN(z.real()))
        {
            return float.IsInfinity(z.imag())
                ? new CudaComplexFloat(0.0f, MathF.CopySign(HalfPi, z.imag()))
                : new CudaComplexFloat(float.NaN, float.NaN);
        }

        if (float.IsInfinity(z.imag()))
        {
            return new CudaComplexFloat(MathF.CopySign(0.0f, z.real()), MathF.CopySign(HalfPi, z.imag()));
        }

        if (float.IsNaN(z.imag()))
        {
            return z.real() == 0.0f ? z : new CudaComplexFloat(float.NaN, float.NaN);
        }

        var (re, im) = AtanhQuad1(MathF.Abs(z.real()), MathF.Abs(z.imag()));
        return new CudaComplexFloat(MathF.CopySign(re, z.real()), MathF.CopySign(im, z.imag()));
    }

    private static CudaComplexFloat RecoverMultiplyNaN(
        float a, float b, float c, float d, float ac, float bd, float ad, float bc, float x, float y)
    {
        var recalc = false;
        if (float.IsInfinity(a) || float.IsInfinity(b))
        {
            a = MathF.CopySign(float.IsInfinity(a) ? 1.0f : 0.0f, a);
            b = MathF.CopySign(float.IsInfinity(b) ? 1.0f : 0.0f, b);
            c = float.IsNaN(c) ? MathF.CopySign(0.0f, c) : c;
            d = float.IsNaN(d) ? MathF.CopySign(0.0f, d) : d;
            recalc = true;
        }

        if (float.IsInfinity(c) || float.IsInfinity(d))
        {
            c = MathF.CopySign(float.IsInfinity(c) ? 1.0f : 0.0f, c);
            d = MathF.CopySign(float.IsInfinity(d) ? 1.0f : 0.0f, d);
            a = float.IsNaN(a) ? MathF.CopySign(0.0f, a) : a;
            b = float.IsNaN(b) ? MathF.CopySign(0.0f, b) : b;
            recalc = true;
        }

        if (!recalc && (float.IsInfinity(ac) || float.IsInfinity(bd) || float.IsInfinity(ad) || float.IsInfinity(bc)))
        {
            a = float.IsNaN(a) ? MathF.CopySign(0.0f, a) : a;
            b = float.IsNaN(b) ? MathF.CopySign(0.0f, b) : b;
            c = float.IsNaN(c) ? MathF.CopySign(0.0f, c) : c;
            d = float.IsNaN(d) ? MathF.CopySign(0.0f, d) : d;
            recalc = true;
        }

        if (!recalc)
        {
            return new CudaComplexFloat(x, y);
        }

        return new CudaComplexFloat(
            float.PositiveInfinity * ((a * c) - (b * d)),
            float.PositiveInfinity * ((a * d) + (b * c)));
    }

    private static int ComputeDividendScale(ref float a, ref float b)
    {
        if (!float.IsFinite(a) || !float.IsFinite(b) || (a == 0.0f && b == 0.0f))
        {
            return 0;
        }

        var expz = Math.Max(CudaCalls.ilogbf(a), CudaCalls.ilogbf(b));
        if (expz > MaxExponent)
        {
            return 0;
        }

        // UGG override: UGG7001
        // Why: libcu++ clamps the dividend exponent to [max_exponent - 10, max_exponent - 4] before scaling so numerator products neither overflow nor prematurely underflow.
        var clampedExp = Math.Clamp(expz, MaxExponent - DividendClampLowOffset, MaxExponent - DividendClampHighOffset);
        var ilogbz = Math.Max(expz - clampedExp, -MaxExponent);
        a = CudaCalls.scalbnf(a, -ilogbz);
        b = CudaCalls.scalbnf(b, -ilogbz);
        return ilogbz;
    }

    private static CudaComplexFloat RecoverDivideNaN(
        float a, float b, float c, float d, float denom, float logbw, float x, float y)
    {
        if (denom == 0.0f && (!float.IsNaN(a) || !float.IsNaN(b)))
        {
            var signedInf = MathF.CopySign(float.PositiveInfinity, c);
            return new CudaComplexFloat(signedInf * a, signedInf * b);
        }

        if ((float.IsInfinity(a) || float.IsInfinity(b)) && float.IsFinite(c) && float.IsFinite(d))
        {
            a = MathF.CopySign(float.IsInfinity(a) ? 1.0f : 0.0f, a);
            b = MathF.CopySign(float.IsInfinity(b) ? 1.0f : 0.0f, b);
            return new CudaComplexFloat(
                float.PositiveInfinity * ((a * c) + (b * d)),
                float.PositiveInfinity * ((b * c) - (a * d)));
        }

        if (float.IsInfinity(logbw) && logbw > 0.0f && float.IsFinite(a) && float.IsFinite(b))
        {
            c = MathF.CopySign(float.IsInfinity(c) ? 1.0f : 0.0f, c);
            d = MathF.CopySign(float.IsInfinity(d) ? 1.0f : 0.0f, d);
            return new CudaComplexFloat(
                0.0f * ((a * c) + (b * d)),
                0.0f * ((b * c) - (a * d)));
        }

        return new CudaComplexFloat(x, y);
    }

    private static CudaComplexFloat SqrtFinite(float x, float y)
    {
        if (float.IsNaN(x) || float.IsNaN(y))
        {
            return new CudaComplexFloat(float.NaN, float.NaN);
        }

        if (y == 0.0f)
        {
            if (x == 0.0f)
            {
                return new CudaComplexFloat(0.0f, y);
            }

            return x > 0.0f
                ? new CudaComplexFloat(MathF.Sqrt(x), y)
                : new CudaComplexFloat(0.0f, MathF.CopySign(MathF.Sqrt(-x), y));
        }

        var absX = MathF.Abs(x);
        var absY = MathF.Abs(y);
        var upScale = 0;
        if (absX >= SqrtHugeThreshold || absY >= SqrtHugeThreshold)
        {
            absX = CudaCalls.scalbnf(absX, SqrtHugeScaleDown);
            absY = CudaCalls.scalbnf(absY, SqrtHugeScaleDown);
            upScale = SqrtHugeScaleUp;
        }
        else if (absX < SqrtTinyThreshold && absY < SqrtTinyThreshold)
        {
            absX = CudaCalls.scalbnf(absX, SqrtTinyScaleUp);
            absY = CudaCalls.scalbnf(absY, SqrtTinyScaleUp);
            upScale = SqrtTinyScaleDown;
        }

        var r = CudaFloat.hypotf(absX, absY);
        var u = MathF.Sqrt((absX * Half) + (r * Half));
        var v = absY / (2.0f * u);
        u = CudaCalls.scalbnf(u, upScale);
        v = CudaCalls.scalbnf(v, upScale);
        return x >= 0.0f
            ? new CudaComplexFloat(u, MathF.CopySign(v, y))
            : new CudaComplexFloat(v, MathF.CopySign(u, y));
    }

    private static CudaComplexFloat TanhFinite(float x, float y)
    {
        var twoImag = 2.0f * y;
        float sin2;
        float cos2;
        if (float.IsFinite(twoImag))
        {
            sin2 = CudaFloat.sinf(twoImag);
            cos2 = CudaFloat.cosf(twoImag);
        }
        else
        {
            var sy = CudaFloat.sinf(y);
            var cy = CudaFloat.cosf(y);
            sin2 = 2.0f * sy * cy;
            cos2 = (cy * cy) - (sy * sy);
        }

        var absX = MathF.Abs(x);
        if (absX > TanhLargeThreshold)
        {
            var im = absX > TanhUnderflowThreshold
                ? MathF.CopySign(0.0f, sin2)
                : 2.0f * CudaFloat.expf(-2.0f * absX) * sin2;
            return new CudaComplexFloat(MathF.CopySign(1.0f, x), im);
        }

        var twoReal = 2.0f * x;
        var denom = CudaFloat.coshf(twoReal) + cos2;
        return new CudaComplexFloat(CudaFloat.sinhf(twoReal) / denom, sin2 / denom);
    }

    private static (float AcosRe, float AsinRe, float ImagMag) InvTrigQuad1(float x, float y)
    {
        if (x == 0.0f && y == 0.0f)
        {
            return (HalfPi, 0.0f, 0.0f);
        }

        if (x >= BigThreshold || y >= BigThreshold)
        {
            var im = CudaFloat.logf(CudaFloat.hypotf(x / BigThreshold, y / BigThreshold))
                + CudaFloat.logf(BigThreshold)
                + CudaFloat.logf(2.0f);
            return (CudaFloat.atan2f(y, x), CudaFloat.atan2f(x, y), im);
        }

        if (x <= TinyThreshold && y <= TinyThreshold)
        {
            return (HalfPi - x, x, y);
        }

        var r = CudaFloat.hypotf(x + 1.0f, y);
        var s = CudaFloat.hypotf(x - 1.0f, y);
        var a = Half * (r + s);
        var (acosRe, asinRe) = InvTrigReal(x, y, r, s, a);
        var imagMag = InvTrigImag(x, y, r, s, a);
        return (acosRe, asinRe, imagMag);
    }

    private static (float AcosRe, float AsinRe) InvTrigReal(float x, float y, float r, float s, float a)
    {
        var b = x / a;
        if (b <= HullBCrossover)
        {
            return (CudaFloat.acosf(b), CudaFloat.asinf(b));
        }

        float sd;
        // UGG override: UGG7001
        // Why: x = 1 is the branch point of complex asin/acos; splitting here keeps 1 - x and x - 1 non-negative so Hull-Fairgrieve-Tang avoids cancellation.
        if (x <= 1.0f)
        {
            var d = Half * (a + x) * ((y * (y / (r + (x + 1.0f)))) + (s + (1.0f - x)));
            sd = MathF.Sqrt(d);
        }
        else
        {
            var sum = (1.0f / (r + (x + 1.0f))) + (1.0f / (s + (x - 1.0f)));
            sd = y * MathF.Sqrt(Half * (a + x) * sum);
        }

        return (CudaFloat.atan2f(sd, x), CudaFloat.atan2f(x, sd));
    }

    private static float InvTrigImag(float x, float y, float r, float s, float a)
    {
        if (a > HullACrossover)
        {
            return CudaFloat.logf(a + MathF.Sqrt((a * a) - 1.0f));
        }

        // UGG override: UGG7001
        // Why: x = 1 is the branch point of complex asin/acos; splitting here keeps 1 - x and x - 1 non-negative so Hull-Fairgrieve-Tang avoids cancellation.
        if (x < 1.0f)
        {
            var am1 = Half * ((y * (y / (r + (x + 1.0f)))) + (y * (y / (s + (1.0f - x)))));
            if (am1 <= SubnormalAm1Threshold && y > 0.0f)
            {
                var sum = (1.0f / (r + (x + 1.0f))) + (1.0f / (s + (1.0f - x)));
                return y * MathF.Sqrt(Half * (a + 1.0f) * sum);
            }

            return CudaFloat.log1pf(am1 + MathF.Sqrt(am1 * (a + 1.0f)));
        }

        var am1High = Half * ((y * (y / (r + (x + 1.0f)))) + (s + (x - 1.0f)));
        return CudaFloat.log1pf(am1High + MathF.Sqrt(am1High * (a + 1.0f)));
    }

    private static (float Re, float Im) AtanhQuad1(float x, float y)
    {
        if (x == 1.0f && y == 0.0f)
        {
            return (float.PositiveInfinity, 0.0f);
        }

        if (x >= BigThreshold || y >= BigThreshold)
        {
            var m = MathF.Max(x, y);
            var sx = x / m;
            var sy = y / m;
            return ((sx / m) / ((sx * sx) + (sy * sy)), HalfPi);
        }

        var t = MathF.Abs(1.0f - x);
        float re;
        if (t < AtanhTinyThreshold && y < AtanhTinyThreshold)
        {
            re = Half * (CudaFloat.logf(CudaFloat.hypotf(1.0f + x, y)) - CudaFloat.logf(CudaFloat.hypotf(t, y)));
        }
        else
        {
            var denom = (t * t) + (y * y);
            re = Quarter * CudaFloat.log1pf((Four * x) / denom);
        }

        var im = Half * CudaFloat.atan2f(2.0f * y, ((1.0f - x) * (1.0f + x)) - (y * y));
        return (re, im);
    }
}
