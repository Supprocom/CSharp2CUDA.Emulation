namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Returns the real part of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::real")]
    public static float real(CudaComplexFloat value) => value.real();

    /// <summary>Returns the imaginary part of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::imag")]
    public static float imag(CudaComplexFloat value) => value.imag();

    /// <summary>Returns the complex conjugate of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: exact sign-bit flip of the imaginary part.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::conj")]
    public static CudaComplexFloat conj(CudaComplexFloat value) => new(value.real(), -value.imag());

    /// <summary>Returns the squared magnitude of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: returns +inf if either component is infinite, otherwise <c>re*re + im*im</c> (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; LLVM <c>libc++</c> <c>6890ab8</c>, <c>libcxx/include/complex</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::norm")]
    public static float norm(CudaComplexFloat value) => StdComplexSingle.Norm(value);

    /// <summary>Returns the phase angle of a <c>cuda::std::complex&lt;float&gt;</c> value via <c>atan2f</c>.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded via CORE-MATH <c>atan2f</c> (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::arg")]
    public static float arg(CudaComplexFloat value) => CudaFloat.atan2f(value.imag(), value.real());

    /// <summary>Returns the projection of a <c>cuda::std::complex&lt;float&gt;</c> value onto the Riemann sphere.</summary>
    /// <remarks>
    /// <para>Result: exact per C23 Annex G.6 (infinite component maps to <c>(+inf, copysign(0, imag))</c>).</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; C23 Annex G.6.</para>
    /// </remarks>
    [CudaName("cuda::std::proj")]
    public static CudaComplexFloat proj(CudaComplexFloat value) => StdComplexSingle.Proj(value);

    /// <summary>Constructs a <c>cuda::std::complex&lt;float&gt;</c> value from magnitude <paramref name="rho"/> and angle zero.</summary>
    /// <remarks>
    /// <para>Result: follows LLVM <c>libc++</c> edge-case handling for negative, NaN, and infinite arguments.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; LLVM <c>libc++</c> <c>6890ab8</c>, <c>libcxx/include/complex</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::polar")]
    public static CudaComplexFloat polar(float rho) => StdComplexSingle.Polar(rho, 0.0f);

    /// <summary>Constructs a <c>cuda::std::complex&lt;float&gt;</c> value from magnitude <paramref name="rho"/> and phase <paramref name="theta"/>.</summary>
    /// <remarks>
    /// <para>Result: uses CORE-MATH <c>cosf</c>/<c>sinf</c> and follows LLVM <c>libc++</c> edge-case handling (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; LLVM <c>libc++</c> <c>6890ab8</c>, <c>libcxx/include/complex</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::polar")]
    public static CudaComplexFloat polar(float rho, float theta) => StdComplexSingle.Polar(rho, theta);

    /// <summary>Returns the magnitude of a <c>cuda::std::complex&lt;float&gt;</c> value via <c>hypotf</c>.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded via CORE-MATH <c>hypotf</c> (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::abs")]
    public static float abs(CudaComplexFloat value) => CudaFloat.hypotf(value.real(), value.imag());

    /// <summary>Returns the complex exponential of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts and special values per C23 Annex G.6.4.1 using CORE-MATH <c>expf</c>/<c>cosf</c>/<c>sinf</c> (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.4.1; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::exp")]
    public static CudaComplexFloat exp(CudaComplexFloat value) => StdComplexSingle.Exp(value);

    /// <summary>Returns the principal complex natural logarithm of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts and special values per C23 Annex G.6.4.2 using CORE-MATH <c>hypotf</c>/<c>logf</c>/<c>atan2f</c> (denormals kept).</para>
    /// <para>Where <c>|value|</c> is close to 1, the real part has an absolute error of about 2<sup>-24</sup>, not a relative one.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.4.2; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::log")]
    public static CudaComplexFloat log(CudaComplexFloat value) => StdComplexSingle.Log(value);

    /// <summary>Returns the principal complex base-10 logarithm of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>log(value) / log(10)</c> using CORE-MATH (denormals kept).</para>
    /// <para>Where <c>|value|</c> is close to 1, the real part has an absolute error of about 2<sup>-24</sup>, not a relative one.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::log10")]
    public static CudaComplexFloat log10(CudaComplexFloat value) => StdComplexSingle.Log10(value);

    /// <summary>Returns <paramref name="x"/> raised to the complex power <paramref name="y"/>.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>exp(y * log(x))</c> per C23 Annex G.6.5.1 (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.5.1; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::pow")]
    public static CudaComplexFloat pow(CudaComplexFloat x, CudaComplexFloat y) =>
        StdComplexSingle.Exp(y * StdComplexSingle.Log(x));

    /// <summary>Returns <paramref name="x"/> raised to the real power <paramref name="y"/>.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>exp(log(x) * y)</c> per C23 Annex G.6.5.1 (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.5.1; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::pow")]
    public static CudaComplexFloat pow(CudaComplexFloat x, float y) =>
        StdComplexSingle.Exp(StdComplexSingle.Log(x) * y);

    /// <summary>Returns <paramref name="x"/> raised to the complex power <paramref name="y"/>.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>exp(y * log(complex(x)))</c> per C23 Annex G.6.5.1 (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.5.1; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::pow")]
    public static CudaComplexFloat pow(float x, CudaComplexFloat y) =>
        StdComplexSingle.Exp(y * StdComplexSingle.Log(new CudaComplexFloat(x, 0.0f)));

    /// <summary>Returns the principal complex square root of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts, signed zeros, and special values per C23 Annex G.6.5.2 using scaled algebraic evaluation and CORE-MATH <c>hypotf</c> (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.5.2; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::sqrt")]
    public static CudaComplexFloat sqrt(CudaComplexFloat value) => StdComplexSingle.Sqrt(value);

    /// <summary>Returns the complex sine of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>-i * sinh(i * value)</c> per C23 Annex G.6.1 (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::sin")]
    public static CudaComplexFloat sin(CudaComplexFloat value) => StdComplexSingle.Sin(value);

    /// <summary>Returns the complex cosine of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>cosh(i * value)</c> per C23 Annex G.6.1 (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::cos")]
    public static CudaComplexFloat cos(CudaComplexFloat value) => StdComplexSingle.Cos(value);

    /// <summary>Returns the complex tangent of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>-i * tanh(i * value)</c> per C23 Annex G.6.1 (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::tan")]
    public static CudaComplexFloat tan(CudaComplexFloat value) => StdComplexSingle.Tan(value);

    /// <summary>Returns the complex hyperbolic sine of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: special values per C23 Annex G.6.3.5 using CORE-MATH (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.3.5; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::sinh")]
    public static CudaComplexFloat sinh(CudaComplexFloat value) => StdComplexSingle.Sinh(value);

    /// <summary>Returns the complex hyperbolic cosine of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: special values per C23 Annex G.6.3.4 using CORE-MATH (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.3.4; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::cosh")]
    public static CudaComplexFloat cosh(CudaComplexFloat value) => StdComplexSingle.Cosh(value);

    /// <summary>Returns the complex hyperbolic tangent of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: special values per C23 Annex G.6.3.6 using CORE-MATH (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.3.6; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::tanh")]
    public static CudaComplexFloat tanh(CudaComplexFloat value) => StdComplexSingle.Tanh(value);

    /// <summary>Returns the principal complex arc sine of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts, signed zeros, and special values per C23 Annex G.6.1/G.6.3.2 using Hull-Fairgrieve-Tang (1994) and CORE-MATH (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::asin")]
    public static CudaComplexFloat asin(CudaComplexFloat value) => StdComplexSingle.Asin(value);

    /// <summary>Returns the principal complex arc cosine of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts, signed zeros, and special values per C23 Annex G.6.2.1 using Hull-Fairgrieve-Tang (1994) and CORE-MATH (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.2.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::acos")]
    public static CudaComplexFloat acos(CudaComplexFloat value) => StdComplexSingle.Acos(value);

    /// <summary>Returns the principal complex arc tangent of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>-i * atanh(i * value)</c> per C23 Annex G.6.1 (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::atan")]
    public static CudaComplexFloat atan(CudaComplexFloat value) => StdComplexSingle.Atan(value);

    /// <summary>Returns the principal complex inverse hyperbolic sine of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>-i * asin(i * value)</c> with branch cuts and special values per C23 Annex G.6.3.2 (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.3.2; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::asinh")]
    public static CudaComplexFloat asinh(CudaComplexFloat value) => StdComplexSingle.Asinh(value);

    /// <summary>Returns the principal complex inverse hyperbolic cosine of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts, signed zeros, and special values per C23 Annex G.6.3.1 using Hull-Fairgrieve-Tang (1994) and CORE-MATH (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.3.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::acosh")]
    public static CudaComplexFloat acosh(CudaComplexFloat value) => StdComplexSingle.Acosh(value);

    /// <summary>Returns the principal complex inverse hyperbolic tangent of a <c>cuda::std::complex&lt;float&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts, signed zeros, and special values per C23 Annex G.6.3.3 using CORE-MATH (denormals kept).</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.3.3; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::atanh")]
    public static CudaComplexFloat atanh(CudaComplexFloat value) => StdComplexSingle.Atanh(value);

    /// <summary>Returns the real part of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::real")]
    public static double real(CudaComplexDouble value) => value.real();

    /// <summary>Returns the imaginary part of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::imag")]
    public static double imag(CudaComplexDouble value) => value.imag();

    /// <summary>Returns the complex conjugate of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: exact sign-bit flip of the imaginary part.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::conj")]
    public static CudaComplexDouble conj(CudaComplexDouble value) => new(value.real(), -value.imag());

    /// <summary>Returns the squared magnitude of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: returns +inf if either component is infinite, otherwise <c>re*re + im*im</c>.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; LLVM <c>libc++</c> <c>6890ab8</c>, <c>libcxx/include/complex</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::norm")]
    public static double norm(CudaComplexDouble value) => StdComplexDouble.Norm(value);

    /// <summary>Returns the phase angle of a <c>cuda::std::complex&lt;double&gt;</c> value via <c>atan2</c>.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded via CORE-MATH <c>atan2</c>.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::arg")]
    public static double arg(CudaComplexDouble value) => atan2(value.imag(), value.real());

    /// <summary>Returns the projection of a <c>cuda::std::complex&lt;double&gt;</c> value onto the Riemann sphere.</summary>
    /// <remarks>
    /// <para>Result: exact per C23 Annex G.6 (infinite component maps to <c>(+inf, copysign(0, imag))</c>).</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; C23 Annex G.6.</para>
    /// </remarks>
    [CudaName("cuda::std::proj")]
    public static CudaComplexDouble proj(CudaComplexDouble value) => StdComplexDouble.Proj(value);

    /// <summary>Constructs a <c>cuda::std::complex&lt;double&gt;</c> value from magnitude <paramref name="rho"/> and angle zero.</summary>
    /// <remarks>
    /// <para>Result: follows LLVM <c>libc++</c> edge-case handling for negative, NaN, and infinite arguments.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; LLVM <c>libc++</c> <c>6890ab8</c>, <c>libcxx/include/complex</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::polar")]
    public static CudaComplexDouble polar(double rho) => StdComplexDouble.Polar(rho, 0.0);

    /// <summary>Constructs a <c>cuda::std::complex&lt;double&gt;</c> value from magnitude <paramref name="rho"/> and phase <paramref name="theta"/>.</summary>
    /// <remarks>
    /// <para>Result: uses CORE-MATH <c>cos</c>/<c>sin</c> and follows LLVM <c>libc++</c> edge-case handling.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; LLVM <c>libc++</c> <c>6890ab8</c>, <c>libcxx/include/complex</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::polar")]
    public static CudaComplexDouble polar(double rho, double theta) => StdComplexDouble.Polar(rho, theta);

    /// <summary>Returns the magnitude of a <c>cuda::std::complex&lt;double&gt;</c> value via <c>hypot</c>.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded via CORE-MATH <c>hypot</c>.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::abs")]
    public static double abs(CudaComplexDouble value) => hypot(value.real(), value.imag());

    /// <summary>Returns the complex exponential of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts and special values per C23 Annex G.6.4.1 using CORE-MATH <c>exp</c>/<c>cos</c>/<c>sin</c>.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.4.1; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::exp")]
    public static CudaComplexDouble exp(CudaComplexDouble value) => StdComplexDouble.Exp(value);

    /// <summary>Returns the principal complex natural logarithm of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts and special values per C23 Annex G.6.4.2 using CORE-MATH <c>hypot</c>/<c>log</c>/<c>atan2</c>.</para>
    /// <para>Where <c>|value|</c> is close to 1, the real part has an absolute error of about 2<sup>-53</sup>, not a relative one.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.4.2; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::log")]
    public static CudaComplexDouble log(CudaComplexDouble value) => StdComplexDouble.Log(value);

    /// <summary>Returns the principal complex base-10 logarithm of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>log(value) / log(10)</c> using CORE-MATH.</para>
    /// <para>Where <c>|value|</c> is close to 1, the real part has an absolute error of about 2<sup>-53</sup>, not a relative one.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::log10")]
    public static CudaComplexDouble log10(CudaComplexDouble value) => StdComplexDouble.Log10(value);

    /// <summary>Returns <paramref name="x"/> raised to the complex power <paramref name="y"/>.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>exp(y * log(x))</c> per C23 Annex G.6.5.1.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.5.1; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::pow")]
    public static CudaComplexDouble pow(CudaComplexDouble x, CudaComplexDouble y) =>
        StdComplexDouble.Exp(y * StdComplexDouble.Log(x));

    /// <summary>Returns <paramref name="x"/> raised to the real power <paramref name="y"/>.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>exp(log(x) * y)</c> per C23 Annex G.6.5.1.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.5.1; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::pow")]
    public static CudaComplexDouble pow(CudaComplexDouble x, double y) =>
        StdComplexDouble.Exp(StdComplexDouble.Log(x) * y);

    /// <summary>Returns <paramref name="x"/> raised to the complex power <paramref name="y"/>.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>exp(y * log(complex(x)))</c> per C23 Annex G.6.5.1.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.5.1; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::pow")]
    public static CudaComplexDouble pow(double x, CudaComplexDouble y) =>
        StdComplexDouble.Exp(y * StdComplexDouble.Log(new CudaComplexDouble(x, 0.0)));

    /// <summary>Returns the principal complex square root of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts, signed zeros, and special values per C23 Annex G.6.5.2 using scaled algebraic evaluation and CORE-MATH <c>hypot</c>.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.5.2; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::sqrt")]
    public static CudaComplexDouble sqrt(CudaComplexDouble value) => StdComplexDouble.Sqrt(value);

    /// <summary>Returns the complex sine of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>-i * sinh(i * value)</c> per C23 Annex G.6.1.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::sin")]
    public static CudaComplexDouble sin(CudaComplexDouble value) => StdComplexDouble.Sin(value);

    /// <summary>Returns the complex cosine of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>cosh(i * value)</c> per C23 Annex G.6.1.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::cos")]
    public static CudaComplexDouble cos(CudaComplexDouble value) => StdComplexDouble.Cos(value);

    /// <summary>Returns the complex tangent of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>-i * tanh(i * value)</c> per C23 Annex G.6.1.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::tan")]
    public static CudaComplexDouble tan(CudaComplexDouble value) => StdComplexDouble.Tan(value);

    /// <summary>Returns the complex hyperbolic sine of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: special values per C23 Annex G.6.3.5 using CORE-MATH.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.3.5; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::sinh")]
    public static CudaComplexDouble sinh(CudaComplexDouble value) => StdComplexDouble.Sinh(value);

    /// <summary>Returns the complex hyperbolic cosine of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: special values per C23 Annex G.6.3.4 using CORE-MATH.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.3.4; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::cosh")]
    public static CudaComplexDouble cosh(CudaComplexDouble value) => StdComplexDouble.Cosh(value);

    /// <summary>Returns the complex hyperbolic tangent of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: special values per C23 Annex G.6.3.6 using CORE-MATH.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.3.6; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::tanh")]
    public static CudaComplexDouble tanh(CudaComplexDouble value) => StdComplexDouble.Tanh(value);

    /// <summary>Returns the principal complex arc sine of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts, signed zeros, and special values per C23 Annex G.6.1/G.6.3.2 using Hull-Fairgrieve-Tang (1994) and CORE-MATH.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::asin")]
    public static CudaComplexDouble asin(CudaComplexDouble value) => StdComplexDouble.Asin(value);

    /// <summary>Returns the principal complex arc cosine of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts, signed zeros, and special values per C23 Annex G.6.2.1 using Hull-Fairgrieve-Tang (1994) and CORE-MATH.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.2.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::acos")]
    public static CudaComplexDouble acos(CudaComplexDouble value) => StdComplexDouble.Acos(value);

    /// <summary>Returns the principal complex arc tangent of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>-i * atanh(i * value)</c> per C23 Annex G.6.1.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::atan")]
    public static CudaComplexDouble atan(CudaComplexDouble value) => StdComplexDouble.Atan(value);

    /// <summary>Returns the principal complex inverse hyperbolic sine of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: computed as <c>-i * asin(i * value)</c> with branch cuts and special values per C23 Annex G.6.3.2.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.3.2; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::asinh")]
    public static CudaComplexDouble asinh(CudaComplexDouble value) => StdComplexDouble.Asinh(value);

    /// <summary>Returns the principal complex inverse hyperbolic cosine of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts, signed zeros, and special values per C23 Annex G.6.3.1 using Hull-Fairgrieve-Tang (1994) and CORE-MATH.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.3.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::acosh")]
    public static CudaComplexDouble acosh(CudaComplexDouble value) => StdComplexDouble.Acosh(value);

    /// <summary>Returns the principal complex inverse hyperbolic tangent of a <c>cuda::std::complex&lt;double&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: branch cuts, signed zeros, and special values per C23 Annex G.6.3.3 using CORE-MATH.</para>
    /// <para>Source: ISO C++20 [complex.transcendentals]; C23 Annex G.6.3.3; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::atanh")]
    public static CudaComplexDouble atanh(CudaComplexDouble value) => StdComplexDouble.Atanh(value);

    /// <summary>Returns the real part of a <c>cuda::std::complex&lt;__half&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::real")]
    public static Half real(CudaComplexHalf value) => value.real();

    /// <summary>Returns the imaginary part of a <c>cuda::std::complex&lt;__half&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::imag")]
    public static Half imag(CudaComplexHalf value) => value.imag();

    /// <summary>Returns the complex conjugate of a <c>cuda::std::complex&lt;__half&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: exact sign-bit flip of the imaginary part.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::conj")]
    public static CudaComplexHalf conj(CudaComplexHalf value) =>
        new(value.real(), StdComplexSmallFloat.NegateHalf(value.imag()));

    /// <summary>Returns the squared magnitude of a <c>cuda::std::complex&lt;__half&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: returns +inf if either component is infinite, otherwise <c>re*re + im*im</c> in binary16.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::norm")]
    public static Half norm(CudaComplexHalf value) => StdComplexSmallFloat.NormHalf(value);

    /// <summary>Returns the phase angle of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted to <c>float</c> via <c>atan2f</c>.</summary>
    /// <remarks>
    /// <para>Result: promoted to binary32, computed via CORE-MATH <c>atan2f</c>, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>arg.h</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::arg")]
    public static Half arg(CudaComplexHalf value) => (Half)CudaFloat.atan2f((float)value.imag(), (float)value.real());

    /// <summary>Returns the projection of a <c>cuda::std::complex&lt;__half&gt;</c> value onto the Riemann sphere.</summary>
    /// <remarks>
    /// <para>Result: exact per C23 Annex G.6.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; C23 Annex G.6.</para>
    /// </remarks>
    [CudaName("cuda::std::proj")]
    public static CudaComplexHalf proj(CudaComplexHalf value) => StdComplexSmallFloat.ProjHalf(value);

    /// <summary>Constructs a <c>cuda::std::complex&lt;__half&gt;</c> value from magnitude <paramref name="rho"/> and angle zero.</summary>
    /// <remarks>
    /// <para>Result: promoted to binary32, evaluated via LLVM <c>libc++</c> rules, and rounded to binary16.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::polar")]
    public static CudaComplexHalf polar(Half rho) => StdComplexSmallFloat.PolarHalf(rho, Half.Zero);

    /// <summary>Constructs a <c>cuda::std::complex&lt;__half&gt;</c> value from magnitude <paramref name="rho"/> and phase <paramref name="theta"/>.</summary>
    /// <remarks>
    /// <para>Result: promoted to binary32, evaluated via CORE-MATH <c>cosf</c>/<c>sinf</c> and LLVM <c>libc++</c> rules, and rounded to binary16.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::polar")]
    public static CudaComplexHalf polar(Half rho, Half theta) => StdComplexSmallFloat.PolarHalf(rho, theta);

    /// <summary>Returns the magnitude of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted to <c>float</c> via <c>hypotf</c>.</summary>
    /// <remarks>
    /// <para>Result: promoted to binary32, computed via CORE-MATH <c>hypotf</c>, and rounded to binary16.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::abs")]
    public static Half abs(CudaComplexHalf value) => (Half)CudaFloat.hypotf((float)value.real(), (float)value.imag());

    /// <summary>Returns the complex exponential of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.4.1, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>exponential_functions.h</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::exp")]
    public static CudaComplexHalf exp(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Exp(value);

    /// <summary>Returns the principal complex natural logarithm of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.4.2, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>logarithms.h</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::log")]
    public static CudaComplexHalf log(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Log(value);

    /// <summary>Returns the principal complex base-10 logarithm of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>logarithms.h</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::log10")]
    public static CudaComplexHalf log10(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Log10(value);

    /// <summary>Returns <paramref name="x"/> raised to the complex power <paramref name="y"/>, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.5.1, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>exponential_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::pow")]
    public static CudaComplexHalf pow(CudaComplexHalf x, CudaComplexHalf y) =>
        (CudaComplexHalf)pow((CudaComplexFloat)x, (CudaComplexFloat)y);

    /// <summary>Returns <paramref name="x"/> raised to the real power <paramref name="y"/>, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>/<c>float</c>, evaluated via C23 Annex G.6.5.1, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>exponential_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::pow")]
    public static CudaComplexHalf pow(CudaComplexHalf x, Half y) =>
        (CudaComplexHalf)pow((CudaComplexFloat)x, (float)y);

    /// <summary>Returns <paramref name="x"/> raised to the complex power <paramref name="y"/>, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>float</c>/<c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.5.1, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>exponential_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::pow")]
    public static CudaComplexHalf pow(Half x, CudaComplexHalf y) =>
        (CudaComplexHalf)pow((float)x, (CudaComplexFloat)y);

    /// <summary>Returns the principal complex square root of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.5.2, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>roots.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::sqrt")]
    public static CudaComplexHalf sqrt(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Sqrt(value);

    /// <summary>Returns the complex sine of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.1, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>trigonometric_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::sin")]
    public static CudaComplexHalf sin(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Sin(value);

    /// <summary>Returns the complex cosine of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.1, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>trigonometric_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::cos")]
    public static CudaComplexHalf cos(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Cos(value);

    /// <summary>Returns the complex tangent of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.1, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>trigonometric_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::tan")]
    public static CudaComplexHalf tan(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Tan(value);

    /// <summary>Returns the complex hyperbolic sine of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.3.5, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>hyperbolic_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::sinh")]
    public static CudaComplexHalf sinh(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Sinh(value);

    /// <summary>Returns the complex hyperbolic cosine of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.3.4, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>hyperbolic_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::cosh")]
    public static CudaComplexHalf cosh(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Cosh(value);

    /// <summary>Returns the complex hyperbolic tangent of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.3.6, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>hyperbolic_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::tanh")]
    public static CudaComplexHalf tanh(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Tanh(value);

    /// <summary>Returns the principal complex arc sine of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.1, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>inverse_trigonometric_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::asin")]
    public static CudaComplexHalf asin(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Asin(value);

    /// <summary>Returns the principal complex arc cosine of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.2.1, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>inverse_trigonometric_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::acos")]
    public static CudaComplexHalf acos(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Acos(value);

    /// <summary>Returns the principal complex arc tangent of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.1, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>inverse_trigonometric_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::atan")]
    public static CudaComplexHalf atan(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Atan(value);

    /// <summary>Returns the principal complex inverse hyperbolic sine of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.3.2, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>inverse_hyperbolic_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::asinh")]
    public static CudaComplexHalf asinh(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Asinh(value);

    /// <summary>Returns the principal complex inverse hyperbolic cosine of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.3.1, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>inverse_hyperbolic_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::acosh")]
    public static CudaComplexHalf acosh(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Acosh(value);

    /// <summary>Returns the principal complex inverse hyperbolic tangent of a <c>cuda::std::complex&lt;__half&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.3.3, and rounded to binary16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>inverse_hyperbolic_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::atanh")]
    public static CudaComplexHalf atanh(CudaComplexHalf value) => (CudaComplexHalf)StdComplexSingle.Atanh(value);

    /// <summary>Returns the real part of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::real")]
    public static BFloat16 real(CudaComplexBFloat16 value) => value.real();

    /// <summary>Returns the imaginary part of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::imag")]
    public static BFloat16 imag(CudaComplexBFloat16 value) => value.imag();

    /// <summary>Returns the complex conjugate of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: exact sign-bit flip of the imaginary part.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::conj")]
    public static CudaComplexBFloat16 conj(CudaComplexBFloat16 value) => new(value.real(), -value.imag());

    /// <summary>Returns the squared magnitude of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value.</summary>
    /// <remarks>
    /// <para>Result: returns +inf if either component is infinite, otherwise <c>re*re + im*im</c> in bfloat16.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::norm")]
    public static BFloat16 norm(CudaComplexBFloat16 value) => StdComplexSmallFloat.NormBFloat16(value);

    /// <summary>Returns the phase angle of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted to <c>float</c> via <c>atan2f</c>.</summary>
    /// <remarks>
    /// <para>Result: promoted to binary32, computed via CORE-MATH <c>atan2f</c>, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>arg.h</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::arg")]
    public static BFloat16 arg(CudaComplexBFloat16 value) =>
        BFloat16.FromSingle(CudaFloat.atan2f(value.imag().ToSingle(), value.real().ToSingle()));

    /// <summary>Returns the projection of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value onto the Riemann sphere.</summary>
    /// <remarks>
    /// <para>Result: exact per C23 Annex G.6.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; C23 Annex G.6.</para>
    /// </remarks>
    [CudaName("cuda::std::proj")]
    public static CudaComplexBFloat16 proj(CudaComplexBFloat16 value) => StdComplexSmallFloat.ProjBFloat16(value);

    /// <summary>Constructs a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value from magnitude <paramref name="rho"/> and angle zero.</summary>
    /// <remarks>
    /// <para>Result: promoted to binary32, evaluated via LLVM <c>libc++</c> rules, and rounded to bfloat16.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::polar")]
    public static CudaComplexBFloat16 polar(BFloat16 rho) => StdComplexSmallFloat.PolarBFloat16(rho, default);

    /// <summary>Constructs a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value from magnitude <paramref name="rho"/> and phase <paramref name="theta"/>.</summary>
    /// <remarks>
    /// <para>Result: promoted to binary32, evaluated via CORE-MATH <c>cosf</c>/<c>sinf</c> and LLVM <c>libc++</c> rules, and rounded to bfloat16.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; LLVM <c>libc++</c> <c>6890ab8</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::polar")]
    public static CudaComplexBFloat16 polar(BFloat16 rho, BFloat16 theta) =>
        StdComplexSmallFloat.PolarBFloat16(rho, theta);

    /// <summary>Returns the magnitude of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted to <c>float</c> via <c>hypotf</c>.</summary>
    /// <remarks>
    /// <para>Result: promoted to binary32, computed via CORE-MATH <c>hypotf</c>, and rounded to bfloat16.</para>
    /// <para>Source: ISO C++20 [complex.value.ops]; C23 Annex G.6.1; CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::abs")]
    public static BFloat16 abs(CudaComplexBFloat16 value) =>
        BFloat16.FromSingle(CudaFloat.hypotf(value.real().ToSingle(), value.imag().ToSingle()));

    /// <summary>Returns the complex exponential of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.4.1, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>exponential_functions.h</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::exp")]
    public static CudaComplexBFloat16 exp(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Exp(value);

    /// <summary>Returns the principal complex natural logarithm of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.4.2, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>logarithms.h</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::log")]
    public static CudaComplexBFloat16 log(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Log(value);

    /// <summary>Returns the principal complex base-10 logarithm of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>logarithms.h</c> (Apache-2.0 WITH LLVM-exception); CORE-MATH <c>441f0ee</c>.</para>
    /// </remarks>
    [CudaName("cuda::std::log10")]
    public static CudaComplexBFloat16 log10(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Log10(value);

    /// <summary>Returns <paramref name="x"/> raised to the complex power <paramref name="y"/>, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.5.1, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>exponential_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::pow")]
    public static CudaComplexBFloat16 pow(CudaComplexBFloat16 x, CudaComplexBFloat16 y) =>
        (CudaComplexBFloat16)pow((CudaComplexFloat)x, (CudaComplexFloat)y);

    /// <summary>Returns <paramref name="x"/> raised to the real power <paramref name="y"/>, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>/<c>float</c>, evaluated via C23 Annex G.6.5.1, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>exponential_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::pow")]
    public static CudaComplexBFloat16 pow(CudaComplexBFloat16 x, BFloat16 y) =>
        (CudaComplexBFloat16)pow((CudaComplexFloat)x, y.ToSingle());

    /// <summary>Returns <paramref name="x"/> raised to the complex power <paramref name="y"/>, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>float</c>/<c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.5.1, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>exponential_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::pow")]
    public static CudaComplexBFloat16 pow(BFloat16 x, CudaComplexBFloat16 y) =>
        (CudaComplexBFloat16)pow(x.ToSingle(), (CudaComplexFloat)y);

    /// <summary>Returns the principal complex square root of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.5.2, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>roots.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::sqrt")]
    public static CudaComplexBFloat16 sqrt(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Sqrt(value);

    /// <summary>Returns the complex sine of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.1, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>trigonometric_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::sin")]
    public static CudaComplexBFloat16 sin(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Sin(value);

    /// <summary>Returns the complex cosine of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.1, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>trigonometric_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::cos")]
    public static CudaComplexBFloat16 cos(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Cos(value);

    /// <summary>Returns the complex tangent of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.1, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>trigonometric_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::tan")]
    public static CudaComplexBFloat16 tan(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Tan(value);

    /// <summary>Returns the complex hyperbolic sine of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.3.5, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>hyperbolic_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::sinh")]
    public static CudaComplexBFloat16 sinh(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Sinh(value);

    /// <summary>Returns the complex hyperbolic cosine of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.3.4, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>hyperbolic_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::cosh")]
    public static CudaComplexBFloat16 cosh(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Cosh(value);

    /// <summary>Returns the complex hyperbolic tangent of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.3.6, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>hyperbolic_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::tanh")]
    public static CudaComplexBFloat16 tanh(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Tanh(value);

    /// <summary>Returns the principal complex arc sine of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.1, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>inverse_trigonometric_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::asin")]
    public static CudaComplexBFloat16 asin(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Asin(value);

    /// <summary>Returns the principal complex arc cosine of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.2.1, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>inverse_trigonometric_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::acos")]
    public static CudaComplexBFloat16 acos(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Acos(value);

    /// <summary>Returns the principal complex arc tangent of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.1, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>inverse_trigonometric_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::atan")]
    public static CudaComplexBFloat16 atan(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Atan(value);

    /// <summary>Returns the principal complex inverse hyperbolic sine of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.3.2, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>inverse_hyperbolic_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::asinh")]
    public static CudaComplexBFloat16 asinh(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Asinh(value);

    /// <summary>Returns the principal complex inverse hyperbolic cosine of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.3.1, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>inverse_hyperbolic_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::acosh")]
    public static CudaComplexBFloat16 acosh(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Acosh(value);

    /// <summary>Returns the principal complex inverse hyperbolic tangent of a <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c> value, promoted via <c>complex&lt;float&gt;</c>.</summary>
    /// <remarks>
    /// <para>Result: widened to <c>cuda::std::complex&lt;float&gt;</c>, evaluated via C23 Annex G.6.3.3, and rounded to bfloat16.</para>
    /// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>inverse_hyperbolic_functions.h</c> (Apache-2.0 WITH LLVM-exception).</para>
    /// </remarks>
    [CudaName("cuda::std::atanh")]
    public static CudaComplexBFloat16 atanh(CudaComplexBFloat16 value) =>
        (CudaComplexBFloat16)StdComplexSingle.Atanh(value);
}
