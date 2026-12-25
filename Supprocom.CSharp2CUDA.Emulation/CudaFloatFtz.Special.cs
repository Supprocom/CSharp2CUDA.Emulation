namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaFloatFtz
{
    /// <summary>The length sqrt(a^2 + b^2 + c^2), without undue overflow or underflow.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 3 ulp.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("norm3df")]
    public static float norm3df(float a, float b, float c) =>
        Flush(Special.Norms.Norm([Flush(a), Flush(b), Flush(c)]));

    /// <summary>The length sqrt(a^2 + b^2 + c^2 + d^2), without undue overflow or underflow.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 3 ulp.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("norm4df")]
    public static float norm4df(float a, float b, float c, float d) =>
        Flush(Special.Norms.Norm([Flush(a), Flush(b), Flush(c), Flush(d)]));

    /// <summary>1 / sqrt(x^2 + y^2), without undue overflow or underflow.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 2 ulp.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("rhypotf")]
    public static float rhypotf(float x, float y) => Flush(Special.Norms.ReciprocalNorm([Flush(x), Flush(y)]));

    /// <summary>1 / sqrt(a^2 + b^2 + c^2), without undue overflow or underflow.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 2 ulp.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("rnorm3df")]
    public static float rnorm3df(float a, float b, float c) =>
        Flush(Special.Norms.ReciprocalNorm([Flush(a), Flush(b), Flush(c)]));

    /// <summary>1 / sqrt(a^2 + b^2 + c^2 + d^2), without undue overflow or underflow.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 2 ulp.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("rnorm4df")]
    public static float rnorm4df(float a, float b, float c, float d) =>
        Flush(Special.Norms.ReciprocalNorm([Flush(a), Flush(b), Flush(c), Flush(d)]));

    /// <summary>The length of the vector of the first dim elements of p.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA documents no error bound for its own result.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("normf")]
    public static float normf(int dim, ReadOnlySpan<float> p) => Flush(Special.Norms.Norm(p[..dim], flush: true));

    /// <summary>One over the length of the vector of the first dim elements of p.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA documents no error bound for its own result.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("rnormf")]
    public static float rnormf(int dim, ReadOnlySpan<float> p) =>
        Flush(Special.Norms.ReciprocalNorm(p[..dim], flush: true));

    /// <summary>1 / cube root of x.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 1 ulp.
    /// Source: DLMF 3.8(ii), Newton's rule; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("rcbrtf")]
    public static float rcbrtf(float x) => Flush((float)Special.InverseCubeRoot.Evaluate(Flush(x)));

    /// <summary>The standard normal cumulative distribution function.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 5 ulp.
    /// Source: DLMF 7.2, 7.6.1, 7.12.1; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("normcdff")]
    public static float normcdff(float x) => Flush((float)Special.NormalDistribution.Cdf(Flush(x)));

    /// <summary>The inverse of the standard normal cumulative distribution function; NaN outside [0, 1].</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 5 ulp.
    /// Source: DLMF 7.2, 7.17; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("normcdfinvf")]
    public static float normcdfinvf(float x) => Flush((float)Special.NormalDistribution.InverseCdf(Flush(x)));

    /// <summary>The inverse of the error function; NaN outside [-1, 1].</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 2 ulp.
    /// Source: DLMF 7.17; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("erfinvf")]
    public static float erfinvf(float x) => Flush((float)Special.NormalDistribution.InverseErf(Flush(x)));

    /// <summary>The inverse of the complementary error function; NaN outside [0, 2].</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 4 ulp.
    /// Source: DLMF 7.17; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("erfcinvf")]
    public static float erfcinvf(float x) => Flush((float)Special.NormalDistribution.InverseErfc(Flush(x)));

    /// <summary>The scaled complementary error function e^(x^2) * erfc(x).</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 4 ulp.
    /// Source: DLMF 7.2, 7.12.1; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("erfcxf")]
    public static float erfcxf(float x) => Flush((float)Special.NormalDistribution.Erfcx(Flush(x)));

    /// <summary>The modified Bessel function of the first kind of order 0.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 6 ulp.
    /// Source: DLMF 10.25.2, 10.40.1; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("cyl_bessel_i0f")]
    public static float cyl_bessel_i0f(float x) => Flush((float)Special.ModifiedBessel.Evaluate(0, Flush(x)));

    /// <summary>The modified Bessel function of the first kind of order 1.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 6 ulp.
    /// Source: DLMF 10.25.2, 10.40.1; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("cyl_bessel_i1f")]
    public static float cyl_bessel_i1f(float x) => Flush((float)Special.ModifiedBessel.Evaluate(1, Flush(x)));

    /// <summary>The Bessel function of the first kind of order 0.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 9 ulp for |x| &lt; 8 and by up to 2.2 * 10^-6 absolute otherwise.
    /// Source: DLMF 10.2.2, 10.17.3; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("j0f")]
    public static float j0f(float x) => Flush((float)Special.BesselRecurrence.First(0, Flush(x)));

    /// <summary>The Bessel function of the first kind of order 1.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 9 ulp for |x| &lt; 8 and by up to 2.2 * 10^-6 absolute otherwise.
    /// Source: DLMF 10.2.2, 10.17.3; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("j1f")]
    public static float j1f(float x) => Flush((float)Special.BesselRecurrence.First(1, Flush(x)));

    /// <summary>The Bessel function of the first kind of order n; NaN for n &lt; 0. The time grows in proportion to n.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value, except next to a zero of the function beyond |x| = 25, where it is within 1 ulp plus 10^-20 absolute (tested for n &lt;= 128); for n = 128 CUDA's own result can differ from the exact value by up to 2.2 * 10^-6 absolute.
    /// Source: DLMF 10.6.1, 10.12.4; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("jnf")]
    public static float jnf(int n, float x) => Flush((float)Special.BesselRecurrence.First(n, Flush(x)));

    /// <summary>The Bessel function of the second kind of order 0; NaN for x &lt; 0.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 9 ulp for |x| &lt; 8 and by up to 2.2 * 10^-6 absolute otherwise.
    /// Source: DLMF 10.8.1, 10.17.4; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("y0f")]
    public static float y0f(float x) => Flush((float)Special.BesselRecurrence.Second(0, Flush(x)));

    /// <summary>The Bessel function of the second kind of order 1; NaN for x &lt; 0.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 9 ulp for |x| &lt; 8 and by up to 2.2 * 10^-6 absolute otherwise.
    /// Source: DLMF 10.8.1, 10.17.4; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("y1f")]
    public static float y1f(float x) => Flush((float)Special.BesselRecurrence.Second(1, Flush(x)));

    /// <summary>The Bessel function of the second kind of order n; NaN for n &lt; 0 and for x &lt; 0. The time grows in proportion to n.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value, except next to a zero of the function beyond |x| = 25, where it is within 1 ulp plus 10^-20 absolute (tested for n &lt;= 128); CUDA's own result can differ from the exact value by up to ceil(2 + 2.5 n) ulp for |x| &lt; n and by up to 2.2 * 10^-6 absolute otherwise.
    /// Source: DLMF 10.6.1, 10.8.1, 10.17.4; CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: denormal inputs and results become zeros with their signs.
    /// </remarks>
    [CudaName("ynf")]
    public static float ynf(int n, float x) => Flush((float)Special.BesselRecurrence.Second(n, Flush(x)));
}
