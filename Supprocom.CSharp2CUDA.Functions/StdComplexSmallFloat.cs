namespace Supprocom.CSharp2CUDA.Functions;

// Formulas follow C23 Annex G.5.2 and NVIDIA/cccl complex.h (Apache-2.0 WITH LLVM-exception).
internal static class StdComplexSmallFloat
{
    // UGG override: UGG7001
    // Why: IEEE 754 binary16 and bfloat16 sign and magnitude masks and canonical special-value bit patterns preserve exact sign bits in negate and copysign.
    private const ushort
        SignMask = 0x8000,
        MagnitudeMask = 0x7FFF,
        BFloat16OneBits = 0x3F80,
        BFloat16InfBits = 0x7F80;

    // UGG override: UGG7001
    // Why: binary16 (max_exponent - 1 = 15) and bfloat16 (max_exponent - 1 = 127) exponent bounds and libcu++ dividend-scaling clamp offsets (9 and 3) prevent intermediate overflow and underflow in complex division.
    private const int
        HalfMaxExponent = 15,
        BFloat16MaxExponent = 127,
        DividendClampLowOffset = 9,
        DividendClampHighOffset = 3;

    internal static Half NegateHalf(Half value) =>
        BitConverter.UInt16BitsToHalf((ushort)(BitConverter.HalfToUInt16Bits(value) ^ SignMask));

    internal static Half CopySignHalf(Half magnitude, Half sign) =>
        BitConverter.UInt16BitsToHalf((ushort)(
            (BitConverter.HalfToUInt16Bits(magnitude) & MagnitudeMask)
            | (BitConverter.HalfToUInt16Bits(sign) & SignMask)));

    internal static BFloat16 CopySignBFloat16(BFloat16 magnitude, BFloat16 sign) =>
        new((ushort)((magnitude.Bits & MagnitudeMask) | (sign.Bits & SignMask)));

    internal static CudaComplexHalf MultiplyHalf(Half a, Half b, Half c, Half d)
    {
        var ac = a * c;
        var bd = b * d;
        var ad = a * d;
        var bc = b * c;
        var x = ac - bd;
        var y = ad + bc;
        if (Half.IsNaN(x) && Half.IsNaN(y))
        {
            return RecoverMultiplyHalfNaN(a, b, c, d, ac, bd, ad, bc, x, y);
        }

        return new CudaComplexHalf(x, y);
    }

    internal static CudaComplexHalf DivideHalf(Half a, Half b, Half c, Half d)
    {
        if ((c == Half.Zero || d == Half.Zero)
            && Half.IsFinite(a)
            && Half.IsFinite(b)
            && Half.IsFinite(c + d)
            && c != d)
        {
            return d == Half.Zero
                ? new CudaComplexHalf(a / c, b / c)
                : new CudaComplexHalf(b / d, NegateHalf(a) / d);
        }

        var ilogbw = 0;
        var logbw = CudaCalls.logb(double.MaxNumber(Math.Abs((double)c), Math.Abs((double)d)));
        if (double.IsFinite(logbw))
        {
            ilogbw = (int)logbw;
            c = (Half)CudaCalls.scalbn((double)c, -ilogbw);
            d = (Half)CudaCalls.scalbn((double)d, -ilogbw);
        }

        var ilogbz = ComputeHalfDividendScale(ref a, ref b);
        var denom = (c * c) + (d * d);
        var scale = ilogbz - ilogbw;
        var x = (Half)CudaCalls.scalbn((double)(((a * c) + (b * d)) / denom), scale);
        var y = (Half)CudaCalls.scalbn((double)(((b * c) - (a * d)) / denom), scale);
        if (Half.IsNaN(x) && Half.IsNaN(y))
        {
            return RecoverDivideHalfNaN(a, b, c, d, denom, logbw, x, y);
        }

        return new CudaComplexHalf(x, y);
    }

    internal static CudaComplexBFloat16 MultiplyBFloat16(BFloat16 a, BFloat16 b, BFloat16 c, BFloat16 d)
    {
        var ac = a * c;
        var bd = b * d;
        var ad = a * d;
        var bc = b * c;
        var x = ac - bd;
        var y = ad + bc;
        if (float.IsNaN(x.ToSingle()) && float.IsNaN(y.ToSingle()))
        {
            return RecoverMultiplyBFloat16NaN(a, b, c, d, ac, bd, ad, bc, x, y);
        }

        return new CudaComplexBFloat16(x, y);
    }

    internal static CudaComplexBFloat16 DivideBFloat16(BFloat16 a, BFloat16 b, BFloat16 c, BFloat16 d)
    {
        var zero = new BFloat16(0);
        if ((c == zero || d == zero)
            && float.IsFinite(a.ToSingle())
            && float.IsFinite(b.ToSingle())
            && float.IsFinite((c + d).ToSingle())
            && c != d)
        {
            return d == zero
                ? new CudaComplexBFloat16(a / c, b / c)
                : new CudaComplexBFloat16(b / d, (-a) / d);
        }

        var ilogbw = 0;
        var logbw = CudaCalls.logbf(float.MaxNumber(MathF.Abs(c.ToSingle()), MathF.Abs(d.ToSingle())));
        if (float.IsFinite(logbw))
        {
            ilogbw = (int)logbw;
            c = BFloat16.FromSingle(CudaCalls.scalbnf(c.ToSingle(), -ilogbw));
            d = BFloat16.FromSingle(CudaCalls.scalbnf(d.ToSingle(), -ilogbw));
        }

        var ilogbz = ComputeBFloat16DividendScale(ref a, ref b);
        var denom = (c * c) + (d * d);
        var scale = ilogbz - ilogbw;
        var x = BFloat16.FromSingle(CudaCalls.scalbnf((((a * c) + (b * d)) / denom).ToSingle(), scale));
        var y = BFloat16.FromSingle(CudaCalls.scalbnf((((b * c) - (a * d)) / denom).ToSingle(), scale));
        if (float.IsNaN(x.ToSingle()) && float.IsNaN(y.ToSingle()))
        {
            return RecoverDivideBFloat16NaN(a, b, c, d, denom, logbw, x, y);
        }

        return new CudaComplexBFloat16(x, y);
    }

    internal static Half NormHalf(CudaComplexHalf z)
    {
        if (Half.IsInfinity(z.real()))
        {
            return Half.Abs(z.real());
        }

        if (Half.IsInfinity(z.imag()))
        {
            return Half.Abs(z.imag());
        }

        return (z.real() * z.real()) + (z.imag() * z.imag());
    }

    internal static BFloat16 NormBFloat16(CudaComplexBFloat16 z)
    {
        if (float.IsInfinity(z.real().ToSingle()))
        {
            return BFloat16.FromSingle(MathF.Abs(z.real().ToSingle()));
        }

        if (float.IsInfinity(z.imag().ToSingle()))
        {
            return BFloat16.FromSingle(MathF.Abs(z.imag().ToSingle()));
        }

        return (z.real() * z.real()) + (z.imag() * z.imag());
    }

    internal static CudaComplexHalf ProjHalf(CudaComplexHalf z) =>
        Half.IsInfinity(z.real()) || Half.IsInfinity(z.imag())
            ? new CudaComplexHalf(Half.PositiveInfinity, CopySignHalf(Half.Zero, z.imag()))
            : z;

    internal static CudaComplexBFloat16 ProjBFloat16(CudaComplexBFloat16 z) =>
        float.IsInfinity(z.real().ToSingle()) || float.IsInfinity(z.imag().ToSingle())
            ? new CudaComplexBFloat16(new BFloat16(BFloat16InfBits), CopySignBFloat16(new BFloat16(0), z.imag()))
            : z;

    internal static CudaComplexHalf PolarHalf(Half rho, Half theta) =>
        (CudaComplexHalf)StdComplexSingle.Polar((float)rho, (float)theta);

    internal static CudaComplexBFloat16 PolarBFloat16(BFloat16 rho, BFloat16 theta) =>
        (CudaComplexBFloat16)StdComplexSingle.Polar(rho.ToSingle(), theta.ToSingle());

    internal static CudaComplexBFloat16 BFloat16FromFloat(CudaComplexFloat value) =>
        new(BFloat16.FromSingle(value.real()), BFloat16.FromSingle(value.imag()));

    internal static CudaComplexBFloat16 BFloat16FromDouble(CudaComplexDouble value) =>
        new((BFloat16)value.real(), (BFloat16)value.imag());

    private static CudaComplexHalf RecoverMultiplyHalfNaN(
        Half a, Half b, Half c, Half d, Half ac, Half bd, Half ad, Half bc, Half x, Half y)
    {
        var recalc = false;
        if (Half.IsInfinity(a) || Half.IsInfinity(b))
        {
            a = CopySignHalf(Half.IsInfinity(a) ? Half.One : Half.Zero, a);
            b = CopySignHalf(Half.IsInfinity(b) ? Half.One : Half.Zero, b);
            c = Half.IsNaN(c) ? CopySignHalf(Half.Zero, c) : c;
            d = Half.IsNaN(d) ? CopySignHalf(Half.Zero, d) : d;
            recalc = true;
        }

        if (Half.IsInfinity(c) || Half.IsInfinity(d))
        {
            c = CopySignHalf(Half.IsInfinity(c) ? Half.One : Half.Zero, c);
            d = CopySignHalf(Half.IsInfinity(d) ? Half.One : Half.Zero, d);
            a = Half.IsNaN(a) ? CopySignHalf(Half.Zero, a) : a;
            b = Half.IsNaN(b) ? CopySignHalf(Half.Zero, b) : b;
            recalc = true;
        }

        if (!recalc && (Half.IsInfinity(ac) || Half.IsInfinity(bd) || Half.IsInfinity(ad) || Half.IsInfinity(bc)))
        {
            a = Half.IsNaN(a) ? CopySignHalf(Half.Zero, a) : a;
            b = Half.IsNaN(b) ? CopySignHalf(Half.Zero, b) : b;
            c = Half.IsNaN(c) ? CopySignHalf(Half.Zero, c) : c;
            d = Half.IsNaN(d) ? CopySignHalf(Half.Zero, d) : d;
            recalc = true;
        }

        if (!recalc)
        {
            return new CudaComplexHalf(x, y);
        }

        return new CudaComplexHalf(
            Half.PositiveInfinity * ((a * c) - (b * d)),
            Half.PositiveInfinity * ((a * d) + (b * c)));
    }

    private static int ComputeHalfDividendScale(ref Half a, ref Half b)
    {
        if (!Half.IsFinite(a) || !Half.IsFinite(b) || (a == Half.Zero && b == Half.Zero))
        {
            return 0;
        }

        var expz = Math.Max(CudaCalls.ilogb((double)a), CudaCalls.ilogb((double)b));
        if (expz > HalfMaxExponent)
        {
            return 0;
        }

        // UGG override: UGG7001
        // Why: libcu++ clamps the dividend exponent to [max_exponent - 10, max_exponent - 4] before scaling so numerator products neither overflow nor prematurely underflow.
        var clampedExp = Math.Clamp(expz, HalfMaxExponent - DividendClampLowOffset, HalfMaxExponent - DividendClampHighOffset);
        var ilogbz = Math.Max(expz - clampedExp, -HalfMaxExponent);
        a = (Half)CudaCalls.scalbn((double)a, -ilogbz);
        b = (Half)CudaCalls.scalbn((double)b, -ilogbz);
        return ilogbz;
    }

    private static CudaComplexHalf RecoverDivideHalfNaN(
        Half a, Half b, Half c, Half d, Half denom, double logbw, Half x, Half y)
    {
        if (denom == Half.Zero && (!Half.IsNaN(a) || !Half.IsNaN(b)))
        {
            var signedInf = CopySignHalf(Half.PositiveInfinity, c);
            return new CudaComplexHalf(signedInf * a, signedInf * b);
        }

        if ((Half.IsInfinity(a) || Half.IsInfinity(b)) && Half.IsFinite(c) && Half.IsFinite(d))
        {
            a = CopySignHalf(Half.IsInfinity(a) ? Half.One : Half.Zero, a);
            b = CopySignHalf(Half.IsInfinity(b) ? Half.One : Half.Zero, b);
            return new CudaComplexHalf(
                Half.PositiveInfinity * ((a * c) + (b * d)),
                Half.PositiveInfinity * ((b * c) - (a * d)));
        }

        if (double.IsInfinity(logbw) && logbw > 0.0 && Half.IsFinite(a) && Half.IsFinite(b))
        {
            c = CopySignHalf(Half.IsInfinity(c) ? Half.One : Half.Zero, c);
            d = CopySignHalf(Half.IsInfinity(d) ? Half.One : Half.Zero, d);
            return new CudaComplexHalf(
                Half.Zero * ((a * c) + (b * d)),
                Half.Zero * ((b * c) - (a * d)));
        }

        return new CudaComplexHalf(x, y);
    }

    private static CudaComplexBFloat16 RecoverMultiplyBFloat16NaN(
        BFloat16 a, BFloat16 b, BFloat16 c, BFloat16 d, BFloat16 ac, BFloat16 bd, BFloat16 ad, BFloat16 bc, BFloat16 x, BFloat16 y)
    {
        var one = new BFloat16(BFloat16OneBits);
        var zero = new BFloat16(0);
        var inf = new BFloat16(BFloat16InfBits);
        var recalc = false;
        if (float.IsInfinity(a.ToSingle()) || float.IsInfinity(b.ToSingle()))
        {
            a = CopySignBFloat16(float.IsInfinity(a.ToSingle()) ? one : zero, a);
            b = CopySignBFloat16(float.IsInfinity(b.ToSingle()) ? one : zero, b);
            c = float.IsNaN(c.ToSingle()) ? CopySignBFloat16(zero, c) : c;
            d = float.IsNaN(d.ToSingle()) ? CopySignBFloat16(zero, d) : d;
            recalc = true;
        }

        if (float.IsInfinity(c.ToSingle()) || float.IsInfinity(d.ToSingle()))
        {
            c = CopySignBFloat16(float.IsInfinity(c.ToSingle()) ? one : zero, c);
            d = CopySignBFloat16(float.IsInfinity(d.ToSingle()) ? one : zero, d);
            a = float.IsNaN(a.ToSingle()) ? CopySignBFloat16(zero, a) : a;
            b = float.IsNaN(b.ToSingle()) ? CopySignBFloat16(zero, b) : b;
            recalc = true;
        }

        if (!recalc && (float.IsInfinity(ac.ToSingle()) || float.IsInfinity(bd.ToSingle()) || float.IsInfinity(ad.ToSingle()) || float.IsInfinity(bc.ToSingle())))
        {
            a = float.IsNaN(a.ToSingle()) ? CopySignBFloat16(zero, a) : a;
            b = float.IsNaN(b.ToSingle()) ? CopySignBFloat16(zero, b) : b;
            c = float.IsNaN(c.ToSingle()) ? CopySignBFloat16(zero, c) : c;
            d = float.IsNaN(d.ToSingle()) ? CopySignBFloat16(zero, d) : d;
            recalc = true;
        }

        if (!recalc)
        {
            return new CudaComplexBFloat16(x, y);
        }

        return new CudaComplexBFloat16(
            inf * ((a * c) - (b * d)),
            inf * ((a * d) + (b * c)));
    }

    private static int ComputeBFloat16DividendScale(ref BFloat16 a, ref BFloat16 b)
    {
        var af = a.ToSingle();
        var bf = b.ToSingle();
        if (!float.IsFinite(af) || !float.IsFinite(bf) || (af == 0.0f && bf == 0.0f))
        {
            return 0;
        }

        var expz = Math.Max(CudaCalls.ilogbf(af), CudaCalls.ilogbf(bf));
        if (expz > BFloat16MaxExponent)
        {
            return 0;
        }

        // UGG override: UGG7001
        // Why: libcu++ clamps the dividend exponent to [max_exponent - 10, max_exponent - 4] before scaling so numerator products neither overflow nor prematurely underflow.
        var clampedExp = Math.Clamp(expz, BFloat16MaxExponent - DividendClampLowOffset, BFloat16MaxExponent - DividendClampHighOffset);
        var ilogbz = Math.Max(expz - clampedExp, -BFloat16MaxExponent);
        a = BFloat16.FromSingle(CudaCalls.scalbnf(af, -ilogbz));
        b = BFloat16.FromSingle(CudaCalls.scalbnf(bf, -ilogbz));
        return ilogbz;
    }

    private static CudaComplexBFloat16 RecoverDivideBFloat16NaN(
        BFloat16 a, BFloat16 b, BFloat16 c, BFloat16 d, BFloat16 denom, float logbw, BFloat16 x, BFloat16 y)
    {
        var one = new BFloat16(BFloat16OneBits);
        var zero = new BFloat16(0);
        var inf = new BFloat16(BFloat16InfBits);
        if (denom == zero && (!float.IsNaN(a.ToSingle()) || !float.IsNaN(b.ToSingle())))
        {
            var signedInf = CopySignBFloat16(inf, c);
            return new CudaComplexBFloat16(signedInf * a, signedInf * b);
        }

        if ((float.IsInfinity(a.ToSingle()) || float.IsInfinity(b.ToSingle()))
            && float.IsFinite(c.ToSingle())
            && float.IsFinite(d.ToSingle()))
        {
            a = CopySignBFloat16(float.IsInfinity(a.ToSingle()) ? one : zero, a);
            b = CopySignBFloat16(float.IsInfinity(b.ToSingle()) ? one : zero, b);
            return new CudaComplexBFloat16(
                inf * ((a * c) + (b * d)),
                inf * ((b * c) - (a * d)));
        }

        if (float.IsInfinity(logbw) && logbw > 0.0f && float.IsFinite(a.ToSingle()) && float.IsFinite(b.ToSingle()))
        {
            c = CopySignBFloat16(float.IsInfinity(c.ToSingle()) ? one : zero, c);
            d = CopySignBFloat16(float.IsInfinity(d.ToSingle()) ? one : zero, d);
            return new CudaComplexBFloat16(
                zero * ((a * c) + (b * d)),
                zero * ((b * c) - (a * d)));
        }

        return new CudaComplexBFloat16(x, y);
    }
}
