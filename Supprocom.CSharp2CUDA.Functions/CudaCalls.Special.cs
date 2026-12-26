namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>The length sqrt(a^2 + b^2 + c^2), without undue overflow or underflow.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 2 ulp.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("norm3d")]
    public static double norm3d(double a, double b, double c) => Special.Norms.Norm([a, b, c]);

    /// <summary>The length sqrt(a^2 + b^2 + c^2 + d^2), without undue overflow or underflow.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 2 ulp.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("norm4d")]
    public static double norm4d(double a, double b, double c, double d) => Special.Norms.Norm([a, b, c, d]);

    /// <summary>1 / sqrt(x^2 + y^2), without undue overflow or underflow.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 1 ulp.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("rhypot")]
    public static double rhypot(double x, double y) => Special.Norms.ReciprocalNorm([x, y]);

    /// <summary>1 / sqrt(a^2 + b^2 + c^2), without undue overflow or underflow.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 1 ulp.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("rnorm3d")]
    public static double rnorm3d(double a, double b, double c) => Special.Norms.ReciprocalNorm([a, b, c]);

    /// <summary>1 / sqrt(a^2 + b^2 + c^2 + d^2), without undue overflow or underflow.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 1 ulp.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("rnorm4d")]
    public static double rnorm4d(double a, double b, double c, double d) =>
        Special.Norms.ReciprocalNorm([a, b, c, d]);

    /// <summary>The length of the vector of the first dim elements of p.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA documents no error bound for its own result.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("norm")]
    public static double norm(int dim, ReadOnlySpan<double> p) => Special.Norms.Norm(p[..dim]);

    /// <summary>One over the length of the vector of the first dim elements of p.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA documents no error bound for its own result.
    /// Source: IEEE 754-2019, hypot; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("rnorm")]
    public static double rnorm(int dim, ReadOnlySpan<double> p) => Special.Norms.ReciprocalNorm(p[..dim]);

    /// <summary>1 / cube root of x.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 1 ulp.
    /// Source: DLMF 3.8(ii), Newton's rule; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("rcbrt")]
    public static double rcbrt(double x) => Special.InverseCubeRoot.Evaluate(x);

    /// <summary>The standard normal cumulative distribution function.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 5 ulp.
    /// Source: DLMF 7.2, 7.6.1, 7.12.1; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("normcdf")]
    public static double normcdf(double x) => Special.NormalDistribution.Cdf(x);

    /// <summary>The inverse of the standard normal cumulative distribution function; NaN outside [0, 1].</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 8 ulp.
    /// Source: DLMF 7.2, 7.17; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("normcdfinv")]
    public static double normcdfinv(double x) => Special.NormalDistribution.InverseCdf(x);

    /// <summary>The inverse of the error function; NaN outside [-1, 1].</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 5 ulp.
    /// Source: DLMF 7.17; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("erfinv")]
    public static double erfinv(double x) => Special.NormalDistribution.InverseErf(x);

    /// <summary>The inverse of the complementary error function; NaN outside [0, 2].</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 6 ulp.
    /// Source: DLMF 7.17; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("erfcinv")]
    public static double erfcinv(double x) => Special.NormalDistribution.InverseErfc(x);

    /// <summary>The scaled complementary error function e^(x^2) * erfc(x).</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 4 ulp.
    /// Source: DLMF 7.2, 7.12.1; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("erfcx")]
    public static double erfcx(double x) => Special.NormalDistribution.Erfcx(x);

    /// <summary>The modified Bessel function of the first kind of order 0.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 6 ulp.
    /// Source: DLMF 10.25.2, 10.40.1; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("cyl_bessel_i0")]
    public static double cyl_bessel_i0(double x) => Special.ModifiedBessel.Evaluate(0, x);

    /// <summary>The modified Bessel function of the first kind of order 1.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value; CUDA's own result can differ from the exact value by up to 6 ulp.
    /// Source: DLMF 10.25.2, 10.40.1; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("cyl_bessel_i1")]
    public static double cyl_bessel_i1(double x) => Special.ModifiedBessel.Evaluate(1, x);

    /// <summary>The Bessel function of the first kind of order 0.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value for |x| &lt; 25; beyond, next to a zero of the function, the absolute error is below 10^-20; CUDA's own result can differ from the exact value by up to 7 ulp for |x| &lt; 8 and by up to 5 * 10^-12 absolute otherwise.
    /// Source: DLMF 10.2.2, 10.17.3; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("j0")]
    public static double j0(double x) => Special.BesselRecurrence.First(0, x);

    /// <summary>The Bessel function of the first kind of order 1.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value for |x| &lt; 25; beyond, next to a zero of the function, the absolute error is below 10^-20; CUDA's own result can differ from the exact value by up to 7 ulp for |x| &lt; 8 and by up to 5 * 10^-12 absolute otherwise.
    /// Source: DLMF 10.2.2, 10.17.3; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("j1")]
    public static double j1(double x) => Special.BesselRecurrence.First(1, x);

    /// <summary>The Bessel function of the first kind of order n; NaN for n &lt; 0. The time grows in proportion to n.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value, except next to a zero of the function, where the absolute error is below 10^-20 (tested for n &lt;= 128); for n = 128 CUDA's own result can differ from the exact value by up to 5 * 10^-12 absolute.
    /// Source: DLMF 10.6.1, 10.12.4; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("jn")]
    public static double jn(int n, double x) => Special.BesselRecurrence.First(n, x);

    /// <summary>The Bessel function of the second kind of order 0; NaN for x &lt; 0.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value for |x| &lt; 25; beyond, next to a zero of the function, the absolute error is below 10^-20; CUDA's own result can differ from the exact value by up to 7 ulp for |x| &lt; 8 and by up to 5 * 10^-12 absolute otherwise.
    /// Source: DLMF 10.8.1, 10.17.4; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("y0")]
    public static double y0(double x) => Special.BesselRecurrence.Second(0, x);

    /// <summary>The Bessel function of the second kind of order 1; NaN for x &lt; 0.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value for |x| &lt; 25; beyond, next to a zero of the function, the absolute error is below 10^-20; CUDA's own result can differ from the exact value by up to 7 ulp for |x| &lt; 8 and by up to 5 * 10^-12 absolute otherwise.
    /// Source: DLMF 10.8.1, 10.17.4; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("y1")]
    public static double y1(double x) => Special.BesselRecurrence.Second(1, x);

    /// <summary>The Bessel function of the second kind of order n; NaN for n &lt; 0 and for x &lt; 0. The time grows in proportion to n.</summary>
    /// <remarks>
    /// Result: within 1 ulp of the exact value, except next to a zero of the function, where the absolute error is below 10^-20 (tested for n &lt;= 128); CUDA's own result can differ from the exact value by up to 5 * 10^-12 absolute for |x| &gt; 1.5 n.
    /// Source: DLMF 10.6.1, 10.8.1, 10.17.4; CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("yn")]
    public static double yn(int n, double x) => Special.BesselRecurrence.Second(n, x);
}
