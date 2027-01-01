using Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Smallest integral value not less than h, in IEEE 754 binary16, keeping the sign of zero.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55.</para>
    /// </remarks>
    [CudaName("hceil")]
    public static Half hceil(Half h) => (Half)Math.Ceiling((double)h);

    /// <summary>Cosine of a (in radians), rounded once to IEEE 754 binary16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); cos(±inf) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/cos.</para>
    /// </remarks>
    [CudaName("hcos")]
    public static Half hcos(Half a) => (Half)CoreMathCos.Cos((double)a);

    /// <summary>Natural exponential e^a, rounded once to IEEE 754 binary16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/exp.</para>
    /// </remarks>
    [CudaName("hexp")]
    public static Half hexp(Half a) => (Half)CoreMathExp.Exp((double)a);

    /// <summary>Base-10 exponential 10^a, rounded once to IEEE 754 binary16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/exp10.</para>
    /// </remarks>
    [CudaName("hexp10")]
    public static Half hexp10(Half a) => (Half)CoreMathExp10.Exp10((double)a);

    /// <summary>Base-2 exponential 2^a, rounded once to IEEE 754 binary16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/exp2.</para>
    /// </remarks>
    [CudaName("hexp2")]
    public static Half hexp2(Half a) => (Half)CoreMathExp2.Exp2((double)a);

    /// <summary>Largest integral value not greater than h, in IEEE 754 binary16, keeping the sign of zero.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55.</para>
    /// </remarks>
    [CudaName("hfloor")]
    public static Half hfloor(Half h) => (Half)Math.Floor((double)h);

    /// <summary>Natural logarithm ln(a), rounded once to IEEE 754 binary16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); log(±0) is -inf; log(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/log.</para>
    /// </remarks>
    [CudaName("hlog")]
    public static Half hlog(Half a) => (Half)CoreMathLog.Log((double)a);

    /// <summary>Base-10 logarithm log10(a), rounded once to IEEE 754 binary16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); log10(±0) is -inf; log10(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/log10.</para>
    /// </remarks>
    [CudaName("hlog10")]
    public static Half hlog10(Half a) => (Half)CoreMathLog10.Log10((double)a);

    /// <summary>Base-2 logarithm log2(a), rounded once to IEEE 754 binary16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); log2(±0) is -inf; log2(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/log2.</para>
    /// </remarks>
    [CudaName("hlog2")]
    public static Half hlog2(Half a) => (Half)CoreMathLog2.Log2((double)a);

    /// <summary>Reciprocal 1 / a, rounded once to IEEE 754 binary16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); rcp(±0) is ±inf; rcp(±inf) is ±0; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("hrcp")]
    public static Half hrcp(Half a) => (Half)(1.0 / (double)a);

    /// <summary>Nearest integral value to h with ties to even, in IEEE 754 binary16, keeping the sign of zero.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55.</para>
    /// </remarks>
    [CudaName("hrint")]
    public static Half hrint(Half h) => (Half)Math.Round((double)h, MidpointRounding.ToEven);

    /// <summary>Reciprocal square root 1 / sqrt(a), rounded once to IEEE 754 binary16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); rsqrt(±0) is ±inf; rsqrt(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/rsqrt.</para>
    /// </remarks>
    [CudaName("hrsqrt")]
    public static Half hrsqrt(Half a) => (Half)CoreMathRsqrt.Rsqrt((double)a);

    /// <summary>Sine of a (in radians), rounded once to IEEE 754 binary16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); sin(±0) is ±0; sin(±inf) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/sin.</para>
    /// </remarks>
    [CudaName("hsin")]
    public static Half hsin(Half a) => (Half)CoreMathSin.Sin((double)a);

    /// <summary>Square root of a, rounded once to IEEE 754 binary16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); sqrt(-0) is -0; sqrt(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("hsqrt")]
    public static Half hsqrt(Half a) => (Half)Math.Sqrt((double)a);

    /// <summary>Hyperbolic tangent of a, rounded once to IEEE 754 binary16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); tanh(±0) is ±0; tanh(±inf) is ±1; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/tanh.</para>
    /// </remarks>
    [CudaName("htanh")]
    public static Half htanh(Half a) => (Half)CoreMathTanh.Tanh((double)a);

    /// <summary>Approximate hyperbolic tangent of a in IEEE 754 binary16; returns the correctly rounded value of <see cref="htanh(Half)"/>.</summary>
    /// <remarks>
    /// <para>Result: within the documented 1 ulp bound and PTX max absolute error 2^-10.987 (exact hardware approximation bits are undocumented); corner cases match CUDA.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 63; PTX ISA 9.5, §9.7.4.9 (tanh.approx).</para>
    /// </remarks>
    [CudaName("htanh_approx")]
    public static Half htanh_approx(Half a) => htanh(a);

    /// <summary>Integral value nearest to h with magnitude not larger than h, in IEEE 754 binary16, keeping the sign of zero.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55.</para>
    /// </remarks>
    [CudaName("htrunc")]
    public static Half htrunc(Half h) => (Half)Math.Truncate((double)h);

    /// <summary>Componentwise <see cref="hceil(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55.</para>
    /// </remarks>
    [CudaName("h2ceil")]
    public static Half2 h2ceil(Half2 h) => new(hceil(h.x), hceil(h.y));

    /// <summary>Componentwise <see cref="hcos(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; cos(±inf) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/cos.</para>
    /// </remarks>
    [CudaName("h2cos")]
    public static Half2 h2cos(Half2 a) => new(hcos(a.x), hcos(a.y));

    /// <summary>Componentwise <see cref="hexp(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/exp.</para>
    /// </remarks>
    [CudaName("h2exp")]
    public static Half2 h2exp(Half2 a) => new(hexp(a.x), hexp(a.y));

    /// <summary>Componentwise <see cref="hexp10(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/exp10.</para>
    /// </remarks>
    [CudaName("h2exp10")]
    public static Half2 h2exp10(Half2 a) => new(hexp10(a.x), hexp10(a.y));

    /// <summary>Componentwise <see cref="hexp2(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/exp2.</para>
    /// </remarks>
    [CudaName("h2exp2")]
    public static Half2 h2exp2(Half2 a) => new(hexp2(a.x), hexp2(a.y));

    /// <summary>Componentwise <see cref="hfloor(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55.</para>
    /// </remarks>
    [CudaName("h2floor")]
    public static Half2 h2floor(Half2 h) => new(hfloor(h.x), hfloor(h.y));

    /// <summary>Componentwise <see cref="hlog(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; log(±0) is -inf; log(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/log.</para>
    /// </remarks>
    [CudaName("h2log")]
    public static Half2 h2log(Half2 a) => new(hlog(a.x), hlog(a.y));

    /// <summary>Componentwise <see cref="hlog10(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; log10(±0) is -inf; log10(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/log10.</para>
    /// </remarks>
    [CudaName("h2log10")]
    public static Half2 h2log10(Half2 a) => new(hlog10(a.x), hlog10(a.y));

    /// <summary>Componentwise <see cref="hlog2(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; log2(±0) is -inf; log2(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/log2.</para>
    /// </remarks>
    [CudaName("h2log2")]
    public static Half2 h2log2(Half2 a) => new(hlog2(a.x), hlog2(a.y));

    /// <summary>Componentwise <see cref="hrcp(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; rcp(±0) is ±inf; rcp(±inf) is ±0; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("h2rcp")]
    public static Half2 h2rcp(Half2 a) => new(hrcp(a.x), hrcp(a.y));

    /// <summary>Componentwise <see cref="hrint(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55.</para>
    /// </remarks>
    [CudaName("h2rint")]
    public static Half2 h2rint(Half2 h) => new(hrint(h.x), hrint(h.y));

    /// <summary>Componentwise <see cref="hrsqrt(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; rsqrt(±0) is ±inf; rsqrt(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/rsqrt.</para>
    /// </remarks>
    [CudaName("h2rsqrt")]
    public static Half2 h2rsqrt(Half2 a) => new(hrsqrt(a.x), hrsqrt(a.y));

    /// <summary>Componentwise <see cref="hsin(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; sin(±0) is ±0; sin(±inf) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/sin.</para>
    /// </remarks>
    [CudaName("h2sin")]
    public static Half2 h2sin(Half2 a) => new(hsin(a.x), hsin(a.y));

    /// <summary>Componentwise <see cref="hsqrt(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; sqrt(-0) is -0; sqrt(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("h2sqrt")]
    public static Half2 h2sqrt(Half2 a) => new(hsqrt(a.x), hsqrt(a.y));

    /// <summary>Componentwise <see cref="htanh(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; tanh(±0) is ±0; tanh(±inf) is ±1; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55; CORE-MATH src/binary64/tanh.</para>
    /// </remarks>
    [CudaName("h2tanh")]
    public static Half2 h2tanh(Half2 a) => new(htanh(a.x), htanh(a.y));

    /// <summary>Componentwise <see cref="htanh_approx(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: within the documented 1 ulp bound and PTX max absolute error 2^-10.987 (exact hardware approximation bits are undocumented); corner cases match CUDA.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 63; PTX ISA 9.5, §9.7.4.9 (tanh.approx).</para>
    /// </remarks>
    [CudaName("h2tanh_approx")]
    public static Half2 h2tanh_approx(Half2 a) => h2tanh(a);

    /// <summary>Componentwise <see cref="htrunc(Half)"/> on a packed pair of IEEE 754 binary16 values.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF2__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 55.</para>
    /// </remarks>
    [CudaName("h2trunc")]
    public static Half2 h2trunc(Half2 h) => new(htrunc(h.x), htrunc(h.y));

    /// <summary>Smallest integral value not less than h, in bfloat16, keeping the sign of zero.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56.</para>
    /// </remarks>
    [CudaName("hceil")]
    public static BFloat16 hceil(BFloat16 h) => SmallFloatConversion.DoubleToBFloat16(Math.Ceiling((double)(float)h));

    /// <summary>Cosine of a (in radians), rounded once to bfloat16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp under default flags; the Math API cosf note warns only about --use_fast_math); cos(±inf) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/cos.</para>
    /// </remarks>
    [CudaName("hcos")]
    public static BFloat16 hcos(BFloat16 a) => SmallFloatConversion.DoubleToBFloat16(CoreMathCos.Cos((double)(float)a));

    /// <summary>Natural exponential e^a, rounded once to bfloat16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/exp.</para>
    /// </remarks>
    [CudaName("hexp")]
    public static BFloat16 hexp(BFloat16 a) => SmallFloatConversion.DoubleToBFloat16(CoreMathExp.Exp((double)(float)a));

    /// <summary>Base-10 exponential 10^a, rounded once to bfloat16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/exp10.</para>
    /// </remarks>
    [CudaName("hexp10")]
    public static BFloat16 hexp10(BFloat16 a) => SmallFloatConversion.DoubleToBFloat16(CoreMathExp10.Exp10((double)(float)a));

    /// <summary>Base-2 exponential 2^a, rounded once to bfloat16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/exp2.</para>
    /// </remarks>
    [CudaName("hexp2")]
    public static BFloat16 hexp2(BFloat16 a) => SmallFloatConversion.DoubleToBFloat16(CoreMathExp2.Exp2((double)(float)a));

    /// <summary>Largest integral value not greater than h, in bfloat16, keeping the sign of zero.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56.</para>
    /// </remarks>
    [CudaName("hfloor")]
    public static BFloat16 hfloor(BFloat16 h) => SmallFloatConversion.DoubleToBFloat16(Math.Floor((double)(float)h));

    /// <summary>Natural logarithm ln(a), rounded once to bfloat16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); log(±0) is -inf; log(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/log.</para>
    /// </remarks>
    [CudaName("hlog")]
    public static BFloat16 hlog(BFloat16 a) => SmallFloatConversion.DoubleToBFloat16(CoreMathLog.Log((double)(float)a));

    /// <summary>Base-10 logarithm log10(a), rounded once to bfloat16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); log10(±0) is -inf; log10(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/log10.</para>
    /// </remarks>
    [CudaName("hlog10")]
    public static BFloat16 hlog10(BFloat16 a) => SmallFloatConversion.DoubleToBFloat16(CoreMathLog10.Log10((double)(float)a));

    /// <summary>Base-2 logarithm log2(a), rounded once to bfloat16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); log2(±0) is -inf; log2(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/log2.</para>
    /// </remarks>
    [CudaName("hlog2")]
    public static BFloat16 hlog2(BFloat16 a) => SmallFloatConversion.DoubleToBFloat16(CoreMathLog2.Log2((double)(float)a));

    /// <summary>Reciprocal 1 / a, rounded once to bfloat16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); rcp(±0) is ±inf; rcp(±inf) is ±0; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("hrcp")]
    public static BFloat16 hrcp(BFloat16 a) => SmallFloatConversion.DoubleToBFloat16(1.0 / (double)(float)a);

    /// <summary>Nearest integral value to h with ties to even, in bfloat16, keeping the sign of zero.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56.</para>
    /// </remarks>
    [CudaName("hrint")]
    public static BFloat16 hrint(BFloat16 h) => SmallFloatConversion.DoubleToBFloat16(Math.Round((double)(float)h, MidpointRounding.ToEven));

    /// <summary>Reciprocal square root 1 / sqrt(a), rounded once to bfloat16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); rsqrt(±0) is ±inf; rsqrt(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/rsqrt.</para>
    /// </remarks>
    [CudaName("hrsqrt")]
    public static BFloat16 hrsqrt(BFloat16 a) => SmallFloatConversion.DoubleToBFloat16(CoreMathRsqrt.Rsqrt((double)(float)a));

    /// <summary>Sine of a (in radians), rounded once to bfloat16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp under default flags; the Math API sinf note warns only about --use_fast_math); sin(±0) is ±0; sin(±inf) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/sin.</para>
    /// </remarks>
    [CudaName("hsin")]
    public static BFloat16 hsin(BFloat16 a) => SmallFloatConversion.DoubleToBFloat16(CoreMathSin.Sin((double)(float)a));

    /// <summary>Square root of a, rounded once to bfloat16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); sqrt(-0) is -0; sqrt(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("hsqrt")]
    public static BFloat16 hsqrt(BFloat16 a) => SmallFloatConversion.DoubleToBFloat16(Math.Sqrt((double)(float)a));

    /// <summary>Hyperbolic tangent of a, rounded once to bfloat16.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp); tanh(±0) is ±0; tanh(±inf) is ±1; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/tanh.</para>
    /// </remarks>
    [CudaName("htanh")]
    public static BFloat16 htanh(BFloat16 a) => SmallFloatConversion.DoubleToBFloat16(CoreMathTanh.Tanh((double)(float)a));

    /// <summary>Approximate hyperbolic tangent of a in bfloat16; returns the correctly rounded value of <see cref="htanh(BFloat16)"/>.</summary>
    /// <remarks>
    /// <para>Result: within the documented 1 ulp bound and PTX max absolute error 2^-8 (exact hardware approximation bits are undocumented); corner cases match CUDA.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 63; PTX ISA 9.5, §9.7.4.9 (tanh.approx).</para>
    /// </remarks>
    [CudaName("htanh_approx")]
    public static BFloat16 htanh_approx(BFloat16 a) => htanh(a);

    /// <summary>Integral value nearest to h with magnitude not larger than h, in bfloat16, keeping the sign of zero.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp); NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56.</para>
    /// </remarks>
    [CudaName("htrunc")]
    public static BFloat16 htrunc(BFloat16 h) => SmallFloatConversion.DoubleToBFloat16(Math.Truncate((double)(float)h));

    /// <summary>Componentwise <see cref="hceil(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56.</para>
    /// </remarks>
    [CudaName("h2ceil")]
    public static BFloat16x2 h2ceil(BFloat16x2 h) => new(hceil(h.x), hceil(h.y));

    /// <summary>Componentwise <see cref="hcos(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp under default flags; the Math API cosf note warns only about --use_fast_math) per component; cos(±inf) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/cos.</para>
    /// </remarks>
    [CudaName("h2cos")]
    public static BFloat16x2 h2cos(BFloat16x2 a) => new(hcos(a.x), hcos(a.y));

    /// <summary>Componentwise <see cref="hexp(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/exp.</para>
    /// </remarks>
    [CudaName("h2exp")]
    public static BFloat16x2 h2exp(BFloat16x2 a) => new(hexp(a.x), hexp(a.y));

    /// <summary>Componentwise <see cref="hexp10(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/exp10.</para>
    /// </remarks>
    [CudaName("h2exp10")]
    public static BFloat16x2 h2exp10(BFloat16x2 a) => new(hexp10(a.x), hexp10(a.y));

    /// <summary>Componentwise <see cref="hexp2(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/exp2.</para>
    /// </remarks>
    [CudaName("h2exp2")]
    public static BFloat16x2 h2exp2(BFloat16x2 a) => new(hexp2(a.x), hexp2(a.y));

    /// <summary>Componentwise <see cref="hfloor(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56.</para>
    /// </remarks>
    [CudaName("h2floor")]
    public static BFloat16x2 h2floor(BFloat16x2 h) => new(hfloor(h.x), hfloor(h.y));

    /// <summary>Componentwise <see cref="hlog(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; log(±0) is -inf; log(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/log.</para>
    /// </remarks>
    [CudaName("h2log")]
    public static BFloat16x2 h2log(BFloat16x2 a) => new(hlog(a.x), hlog(a.y));

    /// <summary>Componentwise <see cref="hlog10(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; log10(±0) is -inf; log10(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/log10.</para>
    /// </remarks>
    [CudaName("h2log10")]
    public static BFloat16x2 h2log10(BFloat16x2 a) => new(hlog10(a.x), hlog10(a.y));

    /// <summary>Componentwise <see cref="hlog2(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; log2(±0) is -inf; log2(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/log2.</para>
    /// </remarks>
    [CudaName("h2log2")]
    public static BFloat16x2 h2log2(BFloat16x2 a) => new(hlog2(a.x), hlog2(a.y));

    /// <summary>Componentwise <see cref="hrcp(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; rcp(±0) is ±inf; rcp(±inf) is ±0; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("h2rcp")]
    public static BFloat16x2 h2rcp(BFloat16x2 a) => new(hrcp(a.x), hrcp(a.y));

    /// <summary>Componentwise <see cref="hrint(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56.</para>
    /// </remarks>
    [CudaName("h2rint")]
    public static BFloat16x2 h2rint(BFloat16x2 h) => new(hrint(h.x), hrint(h.y));

    /// <summary>Componentwise <see cref="hrsqrt(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; rsqrt(±0) is ±inf; rsqrt(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/rsqrt.</para>
    /// </remarks>
    [CudaName("h2rsqrt")]
    public static BFloat16x2 h2rsqrt(BFloat16x2 a) => new(hrsqrt(a.x), hrsqrt(a.y));

    /// <summary>Componentwise <see cref="hsin(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp under default flags; the Math API sinf note warns only about --use_fast_math) per component; sin(±0) is ±0; sin(±inf) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/sin.</para>
    /// </remarks>
    [CudaName("h2sin")]
    public static BFloat16x2 h2sin(BFloat16x2 a) => new(hsin(a.x), hsin(a.y));

    /// <summary>Componentwise <see cref="hsqrt(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; sqrt(-0) is -0; sqrt(x &lt; 0) is NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("h2sqrt")]
    public static BFloat16x2 h2sqrt(BFloat16x2 a) => new(hsqrt(a.x), hsqrt(a.y));

    /// <summary>Componentwise <see cref="htanh(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ulp) per component; tanh(±0) is ±0; tanh(±inf) is ±1; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56; CORE-MATH src/binary64/tanh.</para>
    /// </remarks>
    [CudaName("h2tanh")]
    public static BFloat16x2 h2tanh(BFloat16x2 a) => new(htanh(a.x), htanh(a.y));

    /// <summary>Componentwise <see cref="htanh_approx(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: within the documented 1 ulp bound and PTX max absolute error 2^-8 (exact hardware approximation bits are undocumented); corner cases match CUDA.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 63; PTX ISA 9.5, §9.7.4.9 (tanh.approx).</para>
    /// </remarks>
    [CudaName("h2tanh_approx")]
    public static BFloat16x2 h2tanh_approx(BFloat16x2 a) => h2tanh(a);

    /// <summary>Componentwise <see cref="htrunc(BFloat16)"/> on a packed pair of bfloat16 values.</summary>
    /// <remarks>
    /// <para>Result: exact (0 ulp) per component; NaN stays NaN (bits not promised).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT162__FUNCTIONS.html; CUDA Programming Guide 13.5, Table 56.</para>
    /// </remarks>
    [CudaName("h2trunc")]
    public static BFloat16x2 h2trunc(BFloat16x2 h) => new(htrunc(h.x), htrunc(h.y));
}
