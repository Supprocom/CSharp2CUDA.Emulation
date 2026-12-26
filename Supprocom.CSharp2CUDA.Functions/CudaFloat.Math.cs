using Supprocom.CSharp2CUDA.Functions.CoreMath.Single;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaFloat
{
    // UGG override: UGG7001
    // Why: the Math API gives __fdividef its own results for a divisor above 2^126; with another bound they change.
    private const float LargestDivisor = 8.507059e37f; // 2^126

    /// <summary>e to the power x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/exp.
    /// </remarks>
    [CudaName("expf")]
    public static float expf(float x) =>
        CoreMathExpf.Exp(x);

    /// <summary>2 to the power x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/exp2.
    /// </remarks>
    [CudaName("exp2f")]
    public static float exp2f(float x) =>
        CoreMathExp2f.Exp2(x);

    /// <summary>10 to the power x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/exp10.
    /// </remarks>
    [CudaName("exp10f")]
    public static float exp10f(float x) =>
        CoreMathExp10f.Exp10(x);

    /// <summary>e to the power x, minus 1. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/expm1.
    /// </remarks>
    [CudaName("expm1f")]
    public static float expm1f(float x) =>
        CoreMathExpm1f.Expm1(x);

    /// <summary>The natural logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/log.
    /// </remarks>
    [CudaName("logf")]
    public static float logf(float x) =>
        CoreMathLogf.Log(x);

    /// <summary>The base 2 logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/log2.
    /// </remarks>
    [CudaName("log2f")]
    public static float log2f(float x) =>
        CoreMathLog2f.Log2(x);

    /// <summary>The base 10 logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/log10.
    /// </remarks>
    [CudaName("log10f")]
    public static float log10f(float x) =>
        CoreMathLog10f.Log10(x);

    /// <summary>The natural logarithm of 1 + x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/log1p.
    /// </remarks>
    [CudaName("log1pf")]
    public static float log1pf(float x) =>
        CoreMathLog1pf.Log1p(x);

    /// <summary>x to the power y. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 4 ulp.
    /// Source: CORE-MATH src/binary32/pow.
    /// </remarks>
    [CudaName("powf")]
    public static float powf(float x, float y) =>
        CoreMathPowf.Pow(x, y);

    /// <summary>The cube root of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/cbrt.
    /// </remarks>
    [CudaName("cbrtf")]
    public static float cbrtf(float x) =>
        CoreMathCbrtf.Cbrt(x);

    /// <summary>The square root of x * x + y * y. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 3 ulp.
    /// Source: CORE-MATH src/binary32/hypot.
    /// </remarks>
    [CudaName("hypotf")]
    public static float hypotf(float x, float y) =>
        CoreMathHypotf.Hypot(x, y);

    /// <summary>The sine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/sin.
    /// </remarks>
    [CudaName("sinf")]
    public static float sinf(float x) =>
        CoreMathSinf.Sin(x);

    /// <summary>The cosine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/cos.
    /// </remarks>
    [CudaName("cosf")]
    public static float cosf(float x) =>
        CoreMathCosf.Cos(x);

    /// <summary>The tangent of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 4 ulp.
    /// Source: CORE-MATH src/binary32/tan.
    /// </remarks>
    [CudaName("tanf")]
    public static float tanf(float x) =>
        CoreMathTanf.Tan(x);

    /// <summary>The arc sine of x, in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/asin.
    /// </remarks>
    [CudaName("asinf")]
    public static float asinf(float x) =>
        CoreMathAsinf.Asin(x);

    /// <summary>The arc cosine of x, in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/acos.
    /// </remarks>
    [CudaName("acosf")]
    public static float acosf(float x) =>
        CoreMathAcosf.Acos(x);

    /// <summary>The arc tangent of x, in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/atan.
    /// </remarks>
    [CudaName("atanf")]
    public static float atanf(float x) =>
        CoreMathAtanf.Atan(x);

    /// <summary>The angle of the point (x, y), in radians: the arc tangent of y / x in the quadrant of the point. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 3 ulp.
    /// Source: CORE-MATH src/binary32/atan2.
    /// </remarks>
    [CudaName("atan2f")]
    public static float atan2f(float y, float x) =>
        CoreMathAtan2f.Atan2(y, x);

    /// <summary>The hyperbolic sine of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 3 ulp.
    /// Source: CORE-MATH src/binary32/sinh.
    /// </remarks>
    [CudaName("sinhf")]
    public static float sinhf(float x) =>
        CoreMathSinhf.Sinh(x);

    /// <summary>The hyperbolic cosine of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/cosh.
    /// </remarks>
    [CudaName("coshf")]
    public static float coshf(float x) =>
        CoreMathCoshf.Cosh(x);

    /// <summary>The hyperbolic tangent of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/tanh.
    /// </remarks>
    [CudaName("tanhf")]
    public static float tanhf(float x) =>
        CoreMathTanhf.Tanh(x);

    /// <summary>The inverse hyperbolic sine of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 3 ulp.
    /// Source: CORE-MATH src/binary32/asinh.
    /// </remarks>
    [CudaName("asinhf")]
    public static float asinhf(float x) =>
        CoreMathAsinhf.Asinh(x);

    /// <summary>The inverse hyperbolic cosine of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 4 ulp.
    /// Source: CORE-MATH src/binary32/acosh.
    /// </remarks>
    [CudaName("acoshf")]
    public static float acoshf(float x) =>
        CoreMathAcoshf.Acosh(x);

    /// <summary>The inverse hyperbolic tangent of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 3 ulp.
    /// Source: CORE-MATH src/binary32/atanh.
    /// </remarks>
    [CudaName("atanhf")]
    public static float atanhf(float x) =>
        CoreMathAtanhf.Atanh(x);

    /// <summary>The error function of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/erf.
    /// </remarks>
    [CudaName("erff")]
    public static float erff(float x) =>
        CoreMathErff.Erf(x);

    /// <summary>1 minus the error function of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 4 ulp.
    /// Source: CORE-MATH src/binary32/erfc.
    /// </remarks>
    [CudaName("erfcf")]
    public static float erfcf(float x) =>
        CoreMathErfcf.Erfc(x);

    /// <summary>The gamma function of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 5 ulp.
    /// Source: CORE-MATH src/binary32/tgamma.
    /// </remarks>
    [CudaName("tgammaf")]
    public static float tgammaf(float x) =>
        CoreMathTgammaf.Tgamma(x);

    /// <summary>The natural logarithm of the absolute value of the gamma function of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 6 ulp outside [-10.001, -2.264]
    /// and by more inside.
    /// Source: CORE-MATH src/binary32/lgamma.
    /// </remarks>
    [CudaName("lgammaf")]
    public static float lgammaf(float x) =>
        CoreMathLgammaf.Lgamma(x);

    /// <summary>1 divided by the square root of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/rsqrt.
    /// </remarks>
    [CudaName("rsqrtf")]
    public static float rsqrtf(float x) =>
        CoreMathRsqrtf.Rsqrt(x);

    /// <summary>The sine of pi times x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/sinpi.
    /// </remarks>
    [CudaName("sinpif")]
    public static float sinpif(float x) =>
        CoreMathSinpif.SinPi(x);

    /// <summary>The cosine of pi times x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/cospi.
    /// </remarks>
    [CudaName("cospif")]
    public static float cospif(float x) =>
        CoreMathCospif.CosPi(x);

    /// <summary>The sine and cosine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/sincos.
    /// </remarks>
    [CudaName("sincosf")]
    public static void sincosf(float x, out float sptr, out float cptr)
    {
        sptr = 0;
        cptr = 0;
        CoreMathSincosf.SinCos(x, ref sptr, ref cptr);
    }

    /// <summary>The sine and cosine of pi times x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/sinpi and src/binary32/cospi.
    /// </remarks>
    [CudaName("sincospif")]
    public static void sincospif(float x, out float sptr, out float cptr)
    {
        sptr = sinpif(x);
        cptr = cospif(x);
    }

    /// <summary>A fast e to the power x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2 + floor(|1.173 x|) ulp.
    /// Source: CORE-MATH src/binary32/exp.
    /// </remarks>
    [CudaName("__expf")]
    public static float __expf(float x) =>
        expf(x);

    /// <summary>A fast 10 to the power x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2 + floor(|2.97 x|) ulp.
    /// Source: CORE-MATH src/binary32/exp10.
    /// </remarks>
    [CudaName("__exp10f")]
    public static float __exp10f(float x) =>
        exp10f(x);

    /// <summary>A fast natural logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-21.41 absolute for x in [0.5, 2], 3 ulp otherwise.
    /// Source: CORE-MATH src/binary32/log.
    /// </remarks>
    [CudaName("__logf")]
    public static float __logf(float x) =>
        logf(x);

    /// <summary>A fast base 2 logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-22 absolute for x in [0.5, 2], 2 ulp otherwise.
    /// Source: CORE-MATH src/binary32/log2.
    /// </remarks>
    [CudaName("__log2f")]
    public static float __log2f(float x) =>
        log2f(x);

    /// <summary>A fast base 10 logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-24 absolute for x in [0.5, 2], 3 ulp otherwise.
    /// Source: CORE-MATH src/binary32/log10.
    /// </remarks>
    [CudaName("__log10f")]
    public static float __log10f(float x) =>
        log10f(x);

    /// <summary>A fast x to the power y, derived as exp2f(y * __log2f(x)): a negative x and 0 to the power 0 give a NaN. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: each of the two functions is correctly rounded, and so is the product; CUDA documents no
    /// error bound.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html and the Programming Guide's table; CORE-MATH src/binary32/exp2 and src/binary32/log2.
    /// </remarks>
    [CudaName("__powf")]
    public static float __powf(float x, float y) =>
        exp2f(y * log2f(x));

    /// <summary>A fast sine of x, x in radians; a denormal result is a zero. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-21.41 absolute for x in [-pi, pi], larger otherwise.
    /// Source: CORE-MATH src/binary32/sin.
    /// </remarks>
    [CudaName("__sinf")]
    public static float __sinf(float x) =>
        CudaFloatFtz.Flush(sinf(x));

    /// <summary>A fast cosine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-21.41 absolute for x in [-pi, pi], larger otherwise.
    /// Source: CORE-MATH src/binary32/cos.
    /// </remarks>
    [CudaName("__cosf")]
    public static float __cosf(float x) =>
        cosf(x);

    /// <summary>A fast sine and cosine of x, x in radians; denormal inputs and results are zeros. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// that of __sinf and of __cosf.
    /// Source: CORE-MATH src/binary32/sincos.
    /// </remarks>
    [CudaName("__sincosf")]
    public static void __sincosf(float x, out float sptr, out float cptr)
    {
        sincosf(CudaFloatFtz.Flush(x), out sptr, out cptr);
        sptr = CudaFloatFtz.Flush(sptr);
        cptr = CudaFloatFtz.Flush(cptr);
    }

    /// <summary>A fast sine of 2 pi x; denormal inputs and results are zeros. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-20 absolute for x in [-1, 1], larger otherwise.
    /// Source: CORE-MATH src/binary32/sinpi.
    /// </remarks>
    [CudaName("__sin2pif")]
    public static float __sin2pif(float x) =>
        CudaFloatFtz.Flush(sinpif(Twice(CudaFloatFtz.Flush(x))));

    /// <summary>A fast cosine of 2 pi x; denormal inputs and results are zeros. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-19.9 absolute for x in [-1, 1], larger otherwise.
    /// Source: CORE-MATH src/binary32/cospi.
    /// </remarks>
    [CudaName("__cos2pif")]
    public static float __cos2pif(float x) =>
        CudaFloatFtz.Flush(cospif(Twice(CudaFloatFtz.Flush(x))));

    /// <summary>A fast sine and cosine of 2 pi x; denormal inputs and results are zeros. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// that of __sin2pif and of __cos2pif.
    /// Source: CORE-MATH src/binary32/sinpi and src/binary32/cospi.
    /// </remarks>
    [CudaName("__sincos2pif")]
    public static void __sincos2pif(float x, out float sptr, out float cptr)
    {
        sptr = __sin2pif(x);
        cptr = __cos2pif(x);
    }

    /// <summary>A fast tangent of x, x in radians: the fast divide of __sinf(x) by __cosf(x); a denormal result is a zero. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: each of the two functions is correctly rounded, and so is the quotient; CUDA documents no
    /// error bound.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; CORE-MATH src/binary32/sin and src/binary32/cos.
    /// </remarks>
    [CudaName("__tanf")]
    public static float __tanf(float x) =>
        CudaFloatFtz.Flush(__fdividef(__sinf(x), __cosf(x)));

    /// <summary>A fast hyperbolic tangent of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// a relative error of 2^-11.
    /// Source: CORE-MATH src/binary32/tanh.
    /// </remarks>
    [CudaName("__tanhf")]
    public static float __tanhf(float x) =>
        tanhf(x);

    /// <summary>A fast x / y. For a finite y above 2^126 in magnitude it gives 0 for a finite x and a NaN for an infinite one. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2 ulp for |y| in [2^-126, 2^126].
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754 division.
    /// </remarks>
    [CudaName("__fdividef")]
    public static float __fdividef(float x, float y)
    {
        var quotient = x / y;
        if (!float.IsFinite(y) || MathF.Abs(y) <= LargestDivisor)
        {
            return quotient;
        }

        return float.IsFinite(x) ? MathF.CopySign(0, quotient) : float.NaN;
    }

    // 2x, the number of half turns. Where it overflows, x is an even integer, and a zero with x's sign has its sine.
    private static float Twice(float x) =>
        float.IsFinite(x) && float.IsInfinity(x + x) ? MathF.CopySign(0, x) : x + x;
}
