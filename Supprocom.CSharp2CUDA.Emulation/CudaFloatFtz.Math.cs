namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaFloatFtz
{
    /// <summary>e to the power x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/exp.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("expf")]
    public static float expf(float x) =>
        Flush(CudaFloat.expf(Flush(x)));

    /// <summary>2 to the power x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/exp2.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("exp2f")]
    public static float exp2f(float x) =>
        Flush(CudaFloat.exp2f(Flush(x)));

    /// <summary>10 to the power x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/exp10.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("exp10f")]
    public static float exp10f(float x) =>
        Flush(CudaFloat.exp10f(Flush(x)));

    /// <summary>e to the power x, minus 1. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/expm1.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("expm1f")]
    public static float expm1f(float x) =>
        Flush(CudaFloat.expm1f(Flush(x)));

    /// <summary>The natural logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/log.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("logf")]
    public static float logf(float x) =>
        Flush(CudaFloat.logf(Flush(x)));

    /// <summary>The base 2 logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/log2.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("log2f")]
    public static float log2f(float x) =>
        Flush(CudaFloat.log2f(Flush(x)));

    /// <summary>The base 10 logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/log10.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("log10f")]
    public static float log10f(float x) =>
        Flush(CudaFloat.log10f(Flush(x)));

    /// <summary>The natural logarithm of 1 + x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/log1p.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("log1pf")]
    public static float log1pf(float x) =>
        Flush(CudaFloat.log1pf(Flush(x)));

    /// <summary>x to the power y. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 4 ulp.
    /// Source: CORE-MATH src/binary32/pow.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("powf")]
    public static float powf(float x, float y) =>
        Flush(CudaFloat.powf(Flush(x), Flush(y)));

    /// <summary>The cube root of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/cbrt.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("cbrtf")]
    public static float cbrtf(float x) =>
        Flush(CudaFloat.cbrtf(Flush(x)));

    /// <summary>The square root of x * x + y * y. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 3 ulp.
    /// Source: CORE-MATH src/binary32/hypot.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("hypotf")]
    public static float hypotf(float x, float y) =>
        Flush(CudaFloat.hypotf(Flush(x), Flush(y)));

    /// <summary>The sine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/sin.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("sinf")]
    public static float sinf(float x) =>
        Flush(CudaFloat.sinf(Flush(x)));

    /// <summary>The cosine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/cos.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("cosf")]
    public static float cosf(float x) =>
        Flush(CudaFloat.cosf(Flush(x)));

    /// <summary>The tangent of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 4 ulp.
    /// Source: CORE-MATH src/binary32/tan.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("tanf")]
    public static float tanf(float x) =>
        Flush(CudaFloat.tanf(Flush(x)));

    /// <summary>The arc sine of x, in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/asin.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("asinf")]
    public static float asinf(float x) =>
        Flush(CudaFloat.asinf(Flush(x)));

    /// <summary>The arc cosine of x, in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/acos.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("acosf")]
    public static float acosf(float x) =>
        Flush(CudaFloat.acosf(Flush(x)));

    /// <summary>The arc tangent of x, in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/atan.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("atanf")]
    public static float atanf(float x) =>
        Flush(CudaFloat.atanf(Flush(x)));

    /// <summary>The angle of the point (x, y), in radians: the arc tangent of y / x in the quadrant of the point. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 3 ulp.
    /// Source: CORE-MATH src/binary32/atan2.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("atan2f")]
    public static float atan2f(float y, float x) =>
        Flush(CudaFloat.atan2f(Flush(y), Flush(x)));

    /// <summary>The hyperbolic sine of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 3 ulp.
    /// Source: CORE-MATH src/binary32/sinh.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("sinhf")]
    public static float sinhf(float x) =>
        Flush(CudaFloat.sinhf(Flush(x)));

    /// <summary>The hyperbolic cosine of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/cosh.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("coshf")]
    public static float coshf(float x) =>
        Flush(CudaFloat.coshf(Flush(x)));

    /// <summary>The hyperbolic tangent of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/tanh.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("tanhf")]
    public static float tanhf(float x) =>
        Flush(CudaFloat.tanhf(Flush(x)));

    /// <summary>The inverse hyperbolic sine of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 3 ulp.
    /// Source: CORE-MATH src/binary32/asinh.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("asinhf")]
    public static float asinhf(float x) =>
        Flush(CudaFloat.asinhf(Flush(x)));

    /// <summary>The inverse hyperbolic cosine of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 4 ulp.
    /// Source: CORE-MATH src/binary32/acosh.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("acoshf")]
    public static float acoshf(float x) =>
        Flush(CudaFloat.acoshf(Flush(x)));

    /// <summary>The inverse hyperbolic tangent of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 3 ulp.
    /// Source: CORE-MATH src/binary32/atanh.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("atanhf")]
    public static float atanhf(float x) =>
        Flush(CudaFloat.atanhf(Flush(x)));

    /// <summary>The error function of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/erf.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("erff")]
    public static float erff(float x) =>
        Flush(CudaFloat.erff(Flush(x)));

    /// <summary>1 minus the error function of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 4 ulp.
    /// Source: CORE-MATH src/binary32/erfc.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("erfcf")]
    public static float erfcf(float x) =>
        Flush(CudaFloat.erfcf(Flush(x)));

    /// <summary>The gamma function of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 5 ulp.
    /// Source: CORE-MATH src/binary32/tgamma.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("tgammaf")]
    public static float tgammaf(float x) =>
        Flush(CudaFloat.tgammaf(Flush(x)));

    /// <summary>The natural logarithm of the absolute value of the gamma function of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 6 ulp outside [-10.001, -2.264]
    /// and by more inside.
    /// Source: CORE-MATH src/binary32/lgamma.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("lgammaf")]
    public static float lgammaf(float x) =>
        Flush(CudaFloat.lgammaf(Flush(x)));

    /// <summary>1 divided by the square root of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/rsqrt.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("rsqrtf")]
    public static float rsqrtf(float x) =>
        Flush(CudaFloat.rsqrtf(Flush(x)));

    /// <summary>The sine of pi times x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/sinpi.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("sinpif")]
    public static float sinpif(float x) =>
        Flush(CudaFloat.sinpif(Flush(x)));

    /// <summary>The cosine of pi times x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/cospi.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("cospif")]
    public static float cospif(float x) =>
        Flush(CudaFloat.cospif(Flush(x)));

    /// <summary>The sine and cosine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary32/sincos.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("sincosf")]
    public static void sincosf(float x, out float sptr, out float cptr)
    {
        CudaFloat.sincosf(Flush(x), out sptr, out cptr);
        sptr = Flush(sptr);
        cptr = Flush(cptr);
    }

    /// <summary>The sine and cosine of pi times x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary32/sinpi and src/binary32/cospi.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("sincospif")]
    public static void sincospif(float x, out float sptr, out float cptr)
    {
        CudaFloat.sincospif(Flush(x), out sptr, out cptr);
        sptr = Flush(sptr);
        cptr = Flush(cptr);
    }

    /// <summary>A fast e to the power x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2 + floor(|1.173 x|) ulp.
    /// Source: CORE-MATH src/binary32/exp.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__expf")]
    public static float __expf(float x) =>
        Flush(CudaFloat.__expf(Flush(x)));

    /// <summary>A fast 10 to the power x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2 + floor(|2.97 x|) ulp.
    /// Source: CORE-MATH src/binary32/exp10.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__exp10f")]
    public static float __exp10f(float x) =>
        Flush(CudaFloat.__exp10f(Flush(x)));

    /// <summary>A fast natural logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-21.41 absolute for x in [0.5, 2], 3 ulp otherwise.
    /// Source: CORE-MATH src/binary32/log.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__logf")]
    public static float __logf(float x) =>
        Flush(CudaFloat.__logf(Flush(x)));

    /// <summary>A fast base 2 logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-22 absolute for x in [0.5, 2], 2 ulp otherwise.
    /// Source: CORE-MATH src/binary32/log2.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__log2f")]
    public static float __log2f(float x) =>
        Flush(CudaFloat.__log2f(Flush(x)));

    /// <summary>A fast base 10 logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-24 absolute for x in [0.5, 2], 3 ulp otherwise.
    /// Source: CORE-MATH src/binary32/log10.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__log10f")]
    public static float __log10f(float x) =>
        Flush(CudaFloat.__log10f(Flush(x)));

    /// <summary>A fast x to the power y, derived as exp2f(y * __log2f(x)): a negative x and 0 to the power 0 give a NaN. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: each of the two functions is correctly rounded, and so is the product; CUDA documents no
    /// error bound.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html and the Programming Guide's table; CORE-MATH src/binary32/exp2 and src/binary32/log2.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__powf")]
    public static float __powf(float x, float y) =>
        Flush(CudaFloat.exp2f(Flush(Flush(y) * CudaFloat.log2f(Flush(x)))));

    /// <summary>A fast sine of x, x in radians; a denormal result is a zero. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-21.41 absolute for x in [-pi, pi], larger otherwise.
    /// Source: CORE-MATH src/binary32/sin.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__sinf")]
    public static float __sinf(float x) =>
        Flush(CudaFloat.__sinf(Flush(x)));

    /// <summary>A fast cosine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-21.41 absolute for x in [-pi, pi], larger otherwise.
    /// Source: CORE-MATH src/binary32/cos.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__cosf")]
    public static float __cosf(float x) =>
        Flush(CudaFloat.__cosf(Flush(x)));

    /// <summary>A fast sine and cosine of x, x in radians; denormal inputs and results are zeros. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// that of __sinf and of __cosf.
    /// Source: CORE-MATH src/binary32/sincos.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__sincosf")]
    public static void __sincosf(float x, out float sptr, out float cptr)
    {
        CudaFloat.__sincosf(Flush(x), out sptr, out cptr);
        sptr = Flush(sptr);
        cptr = Flush(cptr);
    }

    /// <summary>A fast sine of 2 pi x; denormal inputs and results are zeros. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-20 absolute for x in [-1, 1], larger otherwise.
    /// Source: CORE-MATH src/binary32/sinpi.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__sin2pif")]
    public static float __sin2pif(float x) =>
        Flush(CudaFloat.__sin2pif(Flush(x)));

    /// <summary>A fast cosine of 2 pi x; denormal inputs and results are zeros. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2^-19.9 absolute for x in [-1, 1], larger otherwise.
    /// Source: CORE-MATH src/binary32/cospi.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__cos2pif")]
    public static float __cos2pif(float x) =>
        Flush(CudaFloat.__cos2pif(Flush(x)));

    /// <summary>A fast sine and cosine of 2 pi x; denormal inputs and results are zeros. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// that of __sin2pif and of __cos2pif.
    /// Source: CORE-MATH src/binary32/sinpi and src/binary32/cospi.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__sincos2pif")]
    public static void __sincos2pif(float x, out float sptr, out float cptr)
    {
        CudaFloat.__sincos2pif(Flush(x), out sptr, out cptr);
        sptr = Flush(sptr);
        cptr = Flush(cptr);
    }

    /// <summary>A fast tangent of x, x in radians: the fast divide of __sinf(x) by __cosf(x); a denormal result is a zero. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: each of the two functions is correctly rounded, and so is the quotient; CUDA documents no
    /// error bound.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; CORE-MATH src/binary32/sin and src/binary32/cos.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__tanf")]
    public static float __tanf(float x) =>
        Flush(CudaFloat.__tanf(Flush(x)));

    /// <summary>A fast hyperbolic tangent of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// a relative error of 2^-11.
    /// Source: CORE-MATH src/binary32/tanh.
    /// With -ftz=true a denormal input is a zero with its sign; the result isn't flushed (Programming Guide).
    /// </remarks>
    [CudaName("__tanhf")]
    public static float __tanhf(float x) =>
        CudaFloat.__tanhf(Flush(x));

    /// <summary>A fast x / y. For a finite y above 2^126 in magnitude it gives 0 for a finite x and a NaN for an infinite one. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it: its documented error is
    /// 2 ulp for |y| in [2^-126, 2^126].
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754 division.
    /// With -ftz=true a denormal input or result is a zero with its sign.
    /// </remarks>
    [CudaName("__fdividef")]
    public static float __fdividef(float x, float y) =>
        Flush(CudaFloat.__fdividef(Flush(x), Flush(y)));
}
