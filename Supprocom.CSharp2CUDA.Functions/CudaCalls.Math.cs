using Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>e to the power x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary64/exp for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("exp")]
    public static double exp(double x) =>
        CoreMathExp.Exp(x);

    /// <summary>2 to the power x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary64/exp2 for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("exp2")]
    public static double exp2(double x) =>
        CoreMathExp2.Exp2(x);

    /// <summary>10 to the power x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary64/exp10 for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("exp10")]
    public static double exp10(double x) =>
        CoreMathExp10.Exp10(x);

    /// <summary>e to the power x, minus 1. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary64/expm1 for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("expm1")]
    public static double expm1(double x) =>
        CoreMathExpm1.Expm1(x);

    /// <summary>The natural logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary64/log for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("log")]
    public static double log(double x) =>
        CoreMathLog.Log(x);

    /// <summary>The base 2 logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary64/log2 for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("log2")]
    public static double log2(double x) =>
        CoreMathLog2.Log2(x);

    /// <summary>The base 10 logarithm of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary64/log10 for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("log10")]
    public static double log10(double x) =>
        CoreMathLog10.Log10(x);

    /// <summary>The natural logarithm of 1 + x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary64/log1p for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("log1p")]
    public static double log1p(double x) =>
        CoreMathLog1P.Log1P(x);

    /// <summary>x to the power y. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/pow for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("pow")]
    public static double pow(double x, double y) =>
        CoreMathPow.Pow(x, y);

    /// <summary>The cube root of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary64/cbrt.
    /// </remarks>
    [CudaName("cbrt")]
    public static double cbrt(double x) =>
        CoreMathCbrt.Cbrt(x);

    /// <summary>The square root of x * x + y * y. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/hypot.
    /// </remarks>
    [CudaName("hypot")]
    public static double hypot(double x, double y) =>
        CoreMathHypot.Hypot(x, y);

    /// <summary>The sine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/sin for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("sin")]
    public static double sin(double x) =>
        CoreMathSin.Sin(x);

    /// <summary>The cosine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/cos for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("cos")]
    public static double cos(double x) =>
        CoreMathCos.Cos(x);

    /// <summary>The tangent of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/tan for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("tan")]
    public static double tan(double x) =>
        CoreMathTan.Tan(x);

    /// <summary>The arc sine of x, in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/asin for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("asin")]
    public static double asin(double x) =>
        CoreMathAsin.Asin(x);

    /// <summary>The arc cosine of x, in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/acos for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("acos")]
    public static double acos(double x) =>
        CoreMathAcos.Acos(x);

    /// <summary>The arc tangent of x, in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/atan for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("atan")]
    public static double atan(double x) =>
        CoreMathAtan.Atan(x);

    /// <summary>The angle of the point (x, y), in radians: the arc tangent of y / x in the quadrant of the point. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/atan2 for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("atan2")]
    public static double atan2(double y, double x) =>
        CoreMathAtan2.Atan2(y, x);

    /// <summary>The hyperbolic sine of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/sinh for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("sinh")]
    public static double sinh(double x) =>
        CoreMathSinh.Sinh(x);

    /// <summary>The hyperbolic cosine of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary64/cosh for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("cosh")]
    public static double cosh(double x) =>
        CoreMathCosh.Cosh(x);

    /// <summary>The hyperbolic tangent of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary64/tanh for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("tanh")]
    public static double tanh(double x) =>
        CoreMathTanh.Tanh(x);

    /// <summary>The inverse hyperbolic sine of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 3 ulp.
    /// Source: CORE-MATH src/binary64/asinh for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("asinh")]
    public static double asinh(double x) =>
        CoreMathAsinh.Asinh(x);

    /// <summary>The inverse hyperbolic cosine of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 3 ulp.
    /// Source: CORE-MATH src/binary64/acosh for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("acosh")]
    public static double acosh(double x) =>
        CoreMathAcosh.Acosh(x);

    /// <summary>The inverse hyperbolic tangent of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/atanh for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("atanh")]
    public static double atanh(double x) =>
        CoreMathAtanh.Atanh(x);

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

    /// <summary>1 divided by the square root of x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 1 ulp.
    /// Source: CORE-MATH src/binary64/rsqrt.
    /// </remarks>
    [CudaName("rsqrt")]
    public static double rsqrt(double x) =>
        CoreMathRsqrt.Rsqrt(x);

    /// <summary>The sine of pi times x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/sinpi for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("sinpi")]
    public static double sinpi(double x) =>
        CoreMathSinPi.SinPi(x);

    /// <summary>The cosine of pi times x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/cospi for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("cospi")]
    public static double cospi(double x) =>
        CoreMathCosPi.CosPi(x);

    /// <summary>The sine and cosine of x, x in radians. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/sincos for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("sincos")]
    public static void sincos(double x, out double sptr, out double cptr) =>
        CoreMathSinCos.SinCos(x, out sptr, out cptr);

    /// <summary>The sine and cosine of pi times x. It isn't promised to give CUDA's bits.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 2 ulp.
    /// Source: CORE-MATH src/binary64/sinpi and src/binary64/cospi for the first pass; the others are this package's own.
    /// </remarks>
    [CudaName("sincospi")]
    public static void sincospi(double x, out double sptr, out double cptr)
    {
        sptr = sinpi(x);
        cptr = cospi(x);
    }
}
