using Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class Cuda
{
    /// <summary>The sine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/sin.
    /// </remarks>
    [CudaName("sin")]
    public static double sin(double x) =>
        CoreMathSin.Sin(x);

    /// <summary>The cosine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/cos.
    /// </remarks>
    [CudaName("cos")]
    public static double cos(double x) =>
        CoreMathCos.Cos(x);

    /// <summary>The tangent of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/tan.
    /// </remarks>
    [CudaName("tan")]
    public static double tan(double x) =>
        CoreMathTan.Tan(x);

    /// <summary>The arc sine of x, in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/asin.
    /// </remarks>
    [CudaName("asin")]
    public static double asin(double x) =>
        CoreMathAsin.Asin(x);

    /// <summary>The arc cosine of x, in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/acos.
    /// </remarks>
    [CudaName("acos")]
    public static double acos(double x) =>
        CoreMathAcos.Acos(x);

    /// <summary>The arc tangent of x, in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/atan.
    /// </remarks>
    [CudaName("atan")]
    public static double atan(double x) =>
        CoreMathAtan.Atan(x);

    /// <summary>The angle of the point (x, y), in radians: the arc tangent of y / x in the quadrant of the point. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/atan2.
    /// </remarks>
    [CudaName("atan2")]
    public static double atan2(double y, double x) =>
        CoreMathAtan2.Atan2(y, x);

    /// <summary>The error function of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/erf.
    /// </remarks>
    [CudaName("erf")]
    public static double erf(double x) =>
        CoreMathErf.Erf(x);

    /// <summary>1 minus the error function of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 5 ulp.
    /// Source: CORE-MATH src/binary64/erfc.
    /// </remarks>
    [CudaName("erfc")]
    public static double erfc(double x) =>
        CoreMathErfc.Erfc(x);

    /// <summary>The gamma function of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 10 ulp.
    /// Source: CORE-MATH src/binary64/tgamma.
    /// </remarks>
    [CudaName("tgamma")]
    public static double tgamma(double x) =>
        CoreMathTgamma.Tgamma(x);

    /// <summary>The natural logarithm of the absolute value of the gamma function of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 4 ulp outside [-23.0001, -2.2637]
    /// and by more inside.
    /// Source: CORE-MATH src/binary64/lgamma.
    /// </remarks>
    [CudaName("lgamma")]
    public static double lgamma(double x) =>
        CoreMathLgamma.Lgamma(x);

    /// <summary>The sine of pi times x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/sinpi.
    /// </remarks>
    [CudaName("sinpi")]
    public static double sinpi(double x) =>
        CoreMathSinPi.SinPi(x);

    /// <summary>The cosine of pi times x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/cospi.
    /// </remarks>
    [CudaName("cospi")]
    public static double cospi(double x) =>
        CoreMathCosPi.CosPi(x);

    /// <summary>The sine and cosine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/sincos.
    /// </remarks>
    [CudaName("sincos")]
    public static void sincos(double x, out double sptr, out double cptr) =>
        CoreMathSinCos.SinCos(x, out sptr, out cptr);

    /// <summary>The sine and cosine of pi times x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/sinpi and src/binary64/cospi.
    /// </remarks>
    [CudaName("sincospi")]
    public static void sincospi(double x, out double sptr, out double cptr)
    {
        sptr = sinpi(x);
        cptr = cospi(x);
    }
}
