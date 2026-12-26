namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Base-e exponential e^x in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); exp(±0) is 1, exp(-inf) is +0, exp(+inf) is +inf; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.3.1; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_exp")]
    public static __float128 __nv_fp128_exp(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Exp(x.ToBits()));

    /// <summary>Base-2 exponential 2^x in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); exp2(±0) is 1, exp2(-inf) is +0, exp2(+inf) is +inf; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.3.3; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_exp2")]
    public static __float128 __nv_fp128_exp2(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Exp2(x.ToBits()));

    /// <summary>Base-10 exponential 10^x in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); exp10(±0) is 1, exp10(-inf) is +0, exp10(+inf) is +inf; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.3.2; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_exp10")]
    public static __float128 __nv_fp128_exp10(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Exp10(x.ToBits()));

    /// <summary>Computes e^x - 1 accurately near zero in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); expm1(±0) is ±0, expm1(-inf) is -1, expm1(+inf) is +inf; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.3.4; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_expm1")]
    public static __float128 __nv_fp128_expm1(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Expm1(x.ToBits()));

    /// <summary>Natural logarithm ln(x) in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); log(±0) is -inf, log(1) is +0, log(x &lt; 0) is NaN, log(+inf) is +inf; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.3.7; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_log")]
    public static __float128 __nv_fp128_log(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Log(x.ToBits()));

    /// <summary>Base-2 logarithm log2(x) in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); log2(±0) is -inf, log2(1) is +0, log2(x &lt; 0) is NaN, log2(+inf) is +inf; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.3.10; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_log2")]
    public static __float128 __nv_fp128_log2(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Log2(x.ToBits()));

    /// <summary>Base-10 logarithm log10(x) in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); log10(±0) is -inf, log10(1) is +0, log10(x &lt; 0) is NaN, log10(+inf) is +inf; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.3.8; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_log10")]
    public static __float128 __nv_fp128_log10(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Log10(x.ToBits()));

    /// <summary>Natural logarithm ln(1 + x) computed accurately near zero in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); log1p(±0) is ±0, log1p(-1) is -inf, log1p(x &lt; -1) is NaN, log1p(+inf) is +inf; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.3.9; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_log1p")]
    public static __float128 __nv_fp128_log1p(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Log1p(x.ToBits()));

    /// <summary>Raises x to the power y in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); follows C23 Annex F.10.4.4 special values including pow(x, ±0) = 1, pow(+1, y) = 1, pow(-1, ±inf) = 1, parity for negative x and ±0; NaN bits not promised.</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.4.4; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_pow")]
    public static __float128 __nv_fp128_pow(__float128 x, __float128 y) =>
        __float128.FromBits(Float128Transcendental.Pow(x.ToBits(), y.ToBits()));

    /// <summary>Sine of x (in radians) in IEEE 754 binary128 with full-range Payne-Hanek-style argument reduction.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); sin(±0) is ±0, sin(±inf) is NaN; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.1.6; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_sin")]
    public static __float128 __nv_fp128_sin(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Sin(x.ToBits()));

    /// <summary>Cosine of x (in radians) in IEEE 754 binary128 with full-range Payne-Hanek-style argument reduction.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); cos(±0) is 1, cos(±inf) is NaN; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.1.5; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_cos")]
    public static __float128 __nv_fp128_cos(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Cos(x.ToBits()));

    /// <summary>Tangent of x (in radians) in IEEE 754 binary128 with full-range Payne-Hanek-style argument reduction.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); tan(±0) is ±0, tan(±inf) is NaN; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.1.7; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_tan")]
    public static __float128 __nv_fp128_tan(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Tan(x.ToBits()));

    /// <summary>Arcsine of x (in radians) in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); asin(±0) is ±0, asin(x) is NaN for |x| &gt; 1; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.1.2; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_asin")]
    public static __float128 __nv_fp128_asin(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Asin(x.ToBits()));

    /// <summary>Arccosine of x (in radians) in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); acos(1) is +0, acos(x) is NaN for |x| &gt; 1; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.1.1; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_acos")]
    public static __float128 __nv_fp128_acos(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Acos(x.ToBits()));

    /// <summary>Arctangent of x (in radians) in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); atan(±0) is ±0, atan(±inf) is ±pi/2; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.1.3; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_atan")]
    public static __float128 __nv_fp128_atan(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Atan(x.ToBits()));

    /// <summary>Hyperbolic sine of x in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); sinh(±0) is ±0, sinh(±inf) is ±inf; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.2.5; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_sinh")]
    public static __float128 __nv_fp128_sinh(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Sinh(x.ToBits()));

    /// <summary>Hyperbolic cosine of x in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); cosh(±0) is 1, cosh(±inf) is +inf; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.2.4; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_cosh")]
    public static __float128 __nv_fp128_cosh(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Cosh(x.ToBits()));

    /// <summary>Hyperbolic tangent of x in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); tanh(±0) is ±0, tanh(±inf) is ±1; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.2.6; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_tanh")]
    public static __float128 __nv_fp128_tanh(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Tanh(x.ToBits()));

    /// <summary>Inverse hyperbolic sine of x in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); asinh(±0) is ±0, asinh(±inf) is ±inf; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.2.2; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_asinh")]
    public static __float128 __nv_fp128_asinh(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Asinh(x.ToBits()));

    /// <summary>Inverse hyperbolic cosine of x in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); acosh(1) is +0, acosh(x &lt; 1) is NaN, acosh(+inf) is +inf; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.2.1; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_acosh")]
    public static __float128 __nv_fp128_acosh(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Acosh(x.ToBits()));

    /// <summary>Inverse hyperbolic tangent of x in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); atanh(±0) is ±0, atanh(±1) is ±inf, atanh(x) is NaN for |x| &gt; 1; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.2.3; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_atanh")]
    public static __float128 __nv_fp128_atanh(__float128 x) =>
        __float128.FromBits(Float128Transcendental.Atanh(x.ToBits()));

    /// <summary>Euclidean norm sqrt(x^2 + y^2) without intermediate overflow or underflow in IEEE 754 binary128.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (within CUDA's documented max error of 1 ULP); hypot(±inf, y) is +inf even when y is NaN, hypot(x, ±0) is |x|; otherwise NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, quad-precision mathematical functions; CUDA Programming Guide 13.5, mathematical functions accuracy table; C23 draft N3220 Annex F.10.4.3; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_hypot")]
    public static __float128 __nv_fp128_hypot(__float128 x, __float128 y) =>
        __float128.FromBits(Float128Transcendental.Hypot(x.ToBits(), y.ToBits()));
}
