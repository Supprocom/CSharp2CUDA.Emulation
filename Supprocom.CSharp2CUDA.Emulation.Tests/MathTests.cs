using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>
/// The public double functions: each line of the Math API's "Returns" list, and one ordinary argument whose value,
/// taken from .NET's own library as an independent reference, tells the functions apart. The ports have their own
/// tests of correct rounding.
/// </summary>
public sealed class MathTests
{
    private const double Inf = double.PositiveInfinity;
    private const double NaN = double.NaN;

    private static readonly double[] QuietAndSignaling =
        [double.NaN, BitConverter.UInt64BitsToDouble(0x7FF0000000000001)];

    [Fact]
    public void EachMemberCallsItsOwnFunction()
    {
        const double x = 0.3;
        Near(Math.Sin(x), CudaCalls.sin(x));
        Near(Math.Cos(x), CudaCalls.cos(x));
        Near(Math.Sin(Math.PI * x), CudaCalls.sinpi(x));
        Near(Math.Cos(Math.PI * x), CudaCalls.cospi(x));
        Near(Math.Asin(x), CudaCalls.asin(x));
        Near(Math.Acos(x), CudaCalls.acos(x));
        Near(Math.Tan(x), CudaCalls.tan(x));
        Near(Math.Atan(x), CudaCalls.atan(x));
        Near(Math.Atan2(0.3, 0.7), CudaCalls.atan2(0.3, 0.7));

        // .NET has no error or gamma function: published values at 0.5 and, for gamma, 4! = 24.
        Near(0.52049987781304653768, CudaCalls.erf(0.5));
        Near(0.47950012218695346232, CudaCalls.erfc(0.5));
        Near(24.0, CudaCalls.tgamma(5.0));
        Near(Math.Sqrt(Math.PI), CudaCalls.tgamma(0.5));
        Near(Math.Log(24.0), CudaCalls.lgamma(5.0));
        Near(Math.Log(Math.Sqrt(Math.PI)), CudaCalls.lgamma(0.5));

        CudaCalls.sincos(x, out var sine, out var cosine);
        Assert.Equal((CudaCalls.sin(x), CudaCalls.cos(x)), (sine, cosine));
        CudaCalls.sincospi(x, out sine, out cosine);
        Assert.Equal((CudaCalls.sinpi(x), CudaCalls.cospi(x)), (sine, cosine));
    }

    [Fact]
    public void EachExponentialLogarithmRootAndHyperbolicCallsItsOwnFunction()
    {
        const double x = 0.3;
        Near(Math.Exp(x), CudaCalls.exp(x));
        Near(Math.Pow(2, x), CudaCalls.exp2(x));
        Near(Math.Pow(10, x), CudaCalls.exp10(x));
        Near(Math.Exp(1) - 1, CudaCalls.expm1(1));
        Near(Math.Log(x), CudaCalls.log(x));
        Near(Math.Log2(x), CudaCalls.log2(x));
        Near(Math.Log10(x), CudaCalls.log10(x));
        Near(Math.Log(2), CudaCalls.log1p(1));
        Near(Math.Pow(x, 0.7), CudaCalls.pow(x, 0.7));
        Near(Math.Cbrt(x), CudaCalls.cbrt(x));
        Near(double.Hypot(x, 0.7), CudaCalls.hypot(x, 0.7));
        Near(1 / Math.Sqrt(x), CudaCalls.rsqrt(x));
        Near(Math.Sinh(x), CudaCalls.sinh(x));
        Near(Math.Cosh(x), CudaCalls.cosh(x));
        Near(Math.Tanh(x), CudaCalls.tanh(x));
        Near(Math.Asinh(x), CudaCalls.asinh(x));
        Near(Math.Acosh(1.5), CudaCalls.acosh(1.5));
        Near(Math.Atanh(x), CudaCalls.atanh(x));
    }

    [Fact]
    public void Exponentials()
    {
        foreach (var function in (Func<double, double>[])[CudaCalls.exp, CudaCalls.exp2, CudaCalls.exp10])
        {
            Returns(function, (0.0, 1.0), (-0.0, 1.0), (-Inf, 0.0), (Inf, Inf), (NaN, NaN));
        }

        Returns(CudaCalls.expm1, (0.0, 0.0), (-0.0, -0.0), (-Inf, -1.0), (Inf, Inf), (NaN, NaN));
    }

    [Fact]
    public void Logarithms()
    {
        foreach (var function in (Func<double, double>[])[CudaCalls.log, CudaCalls.log2, CudaCalls.log10])
        {
            Returns(function, (0.0, -Inf), (-0.0, -Inf), (1.0, 0.0), (-1.0, NaN), (-double.Epsilon, NaN), (-Inf, NaN), (Inf, Inf), (NaN, NaN));
        }

        Returns(CudaCalls.log1p, (0.0, 0.0), (-0.0, -0.0), (-1.0, -Inf), (Math.BitDecrement(-1.0), NaN), (-Inf, NaN), (Inf, Inf), (NaN, NaN));
    }

    [Fact]
    public void Powers()
    {
        // (x, y, result), in the order of the list. -3 and 3 are odd integers; -2, 2 and 0.5 aren't.
        (double X, double Y, double Result)[] lines =
        [
            (0.0, -3.0, Inf), (-0.0, -3.0, -Inf),
            (0.0, -2.0, Inf), (-0.0, -2.0, Inf), (-0.0, -0.5, Inf),
            (0.0, 3.0, 0.0), (-0.0, 3.0, -0.0),
            (0.0, 2.0, 0.0), (-0.0, 2.0, 0.0), (-0.0, 0.5, 0.0),
            (-1.0, Inf, 1.0), (-1.0, -Inf, 1.0),
            (1.0, 7.5, 1.0), (1.0, -Inf, 1.0),
            (7.5, 0.0, 1.0), (-Inf, -0.0, 1.0),
            (-2.0, 0.5, NaN),
            (0.5, -Inf, Inf), (-0.5, -Inf, Inf),
            (2.0, -Inf, 0.0), (-2.0, -Inf, 0.0),
            (0.5, Inf, 0.0), (-0.5, Inf, 0.0),
            (2.0, Inf, Inf), (-2.0, Inf, Inf),
            (-Inf, -3.0, -0.0), (-Inf, -2.0, 0.0),
            (-Inf, 3.0, -Inf), (-Inf, 2.0, Inf),
            (Inf, -2.0, 0.0), (Inf, 2.0, Inf),
            (NaN, 1.0, NaN), (2.0, NaN, NaN), (NaN, NaN, NaN),
        ];
        foreach (var (x, y, expected) in lines)
        {
            Same(expected, CudaCalls.pow(x, y), $"pow({x:R}, {y:R})");
        }

        // "Even a NaN": a quiet one and a signaling one.
        foreach (var nan in QuietAndSignaling)
        {
            Same(1.0, CudaCalls.pow(1.0, nan), "pow(1, NaN)");
            Same(1.0, CudaCalls.pow(nan, 0.0), "pow(NaN, 0)");
            Same(1.0, CudaCalls.pow(nan, -0.0), "pow(NaN, -0)");
            Same(NaN, CudaCalls.pow(2.0, nan), "pow(2, NaN)");
            Same(NaN, CudaCalls.pow(nan, 2.0), "pow(NaN, 2)");
        }
    }

    [Fact]
    public void Roots()
    {
        Returns(CudaCalls.cbrt, (0.0, 0.0), (-0.0, -0.0), (Inf, Inf), (-Inf, -Inf), (NaN, NaN), (-8.0, -2.0));
        Returns(CudaCalls.rsqrt, (Inf, 0.0), (0.0, Inf), (-0.0, -Inf), (-1.0, NaN), (-Inf, NaN), (NaN, NaN), (0.25, 2.0));

        foreach (var (x, y) in ((double X, double Y)[])[(3.0, 4.0), (1e300, 3e-300), (0.1, 0.7)])
        {
            var length = CudaCalls.hypot(x, y);
            Assert.Equal((length, length), (CudaCalls.hypot(y, x), CudaCalls.hypot(x, -y)));
        }

        Same(2.5, CudaCalls.hypot(-2.5, 0.0), "hypot(-2.5, 0)");
        Same(2.5, CudaCalls.hypot(-2.5, -0.0), "hypot(-2.5, -0)");
        foreach (var nan in QuietAndSignaling)
        {
            foreach (var infinity in (double[])[Inf, -Inf])
            {
                Same(Inf, CudaCalls.hypot(infinity, nan), "hypot(inf, NaN)");
                Same(Inf, CudaCalls.hypot(nan, infinity), "hypot(NaN, inf)");
            }

            Same(NaN, CudaCalls.hypot(nan, 1.0), "hypot(NaN, 1)");
        }
    }

    [Fact]
    public void Hyperbolics()
    {
        Returns(CudaCalls.sinh, (0.0, 0.0), (-0.0, -0.0), (Inf, Inf), (-Inf, -Inf), (NaN, NaN));
        Returns(CudaCalls.cosh, (0.0, 1.0), (-0.0, 1.0), (Inf, Inf), (-Inf, Inf), (NaN, NaN));
        Returns(CudaCalls.tanh, (0.0, 0.0), (-0.0, -0.0), (Inf, 1.0), (-Inf, -1.0), (NaN, NaN));
        Returns(CudaCalls.asinh, (0.0, 0.0), (-0.0, -0.0), (Inf, Inf), (-Inf, -Inf), (NaN, NaN));
        Returns(CudaCalls.acosh, (1.0, 0.0), (Math.BitDecrement(1.0), NaN), (0.0, NaN), (-Inf, NaN), (Inf, Inf), (NaN, NaN));
        Returns(CudaCalls.atanh, (0.0, 0.0), (-0.0, -0.0), (1.0, Inf), (-1.0, -Inf), (Math.BitIncrement(1.0), NaN), (-2.0, NaN), (Inf, NaN), (NaN, NaN));
    }

    [Fact]
    public void SineAndCosine()
    {
        Returns(CudaCalls.sin, (0.0, 0.0), (-0.0, -0.0), (Inf, NaN), (-Inf, NaN), (NaN, NaN));
        Returns(CudaCalls.cos, (0.0, 1.0), (-0.0, 1.0), (Inf, NaN), (-Inf, NaN), (NaN, NaN));
        Returns(CudaCalls.sinpi, (0.0, 0.0), (-0.0, -0.0), (Inf, NaN), (-Inf, NaN), (NaN, NaN));
        Returns(CudaCalls.cospi, (0.0, 1.0), (-0.0, 1.0), (Inf, NaN), (-Inf, NaN), (NaN, NaN));
    }

    [Fact]
    public void ArcSineAndArcCosine()
    {
        Returns(CudaCalls.asin, (0.0, 0.0), (-0.0, -0.0), (1.0, Math.PI / 2), (-1.0, -Math.PI / 2), (Math.BitIncrement(1.0), NaN), (-2.0, NaN), (Inf, NaN), (NaN, NaN));
        Returns(CudaCalls.acos, (1.0, 0.0), (-1.0, Math.PI), (Math.BitIncrement(1.0), NaN), (-2.0, NaN), (-Inf, NaN), (NaN, NaN));
    }

    [Fact]
    public void TangentAndArcTangent()
    {
        Returns(CudaCalls.tan, (0.0, 0.0), (-0.0, -0.0), (Inf, NaN), (-Inf, NaN), (NaN, NaN));
        Returns(CudaCalls.atan, (0.0, 0.0), (-0.0, -0.0), (Inf, Math.PI / 2), (-Inf, -Math.PI / 2), (NaN, NaN));
    }

    [Fact]
    public void ArcTangentOfTwoArguments()
    {
        // (y, x, result), line by line.
        (double Y, double X, double Result)[] lines =
        [
            (0.0, -0.0, Math.PI), (-0.0, -0.0, -Math.PI),
            (0.0, 0.0, 0.0), (-0.0, 0.0, -0.0),
            (0.0, -2.0, Math.PI), (-0.0, -2.0, -Math.PI),
            (0.0, 2.0, 0.0), (-0.0, 2.0, -0.0),
            (-2.0, 0.0, -Math.PI / 2), (-2.0, -0.0, -Math.PI / 2),
            (2.0, 0.0, Math.PI / 2), (2.0, -0.0, Math.PI / 2),
            (2.0, -Inf, Math.PI), (-2.0, -Inf, -Math.PI),
            (2.0, Inf, 0.0), (-2.0, Inf, -0.0),
            (Inf, 2.0, Math.PI / 2), (-Inf, 2.0, -Math.PI / 2),
            (Inf, -Inf, 3 * Math.PI / 4), (-Inf, -Inf, -3 * Math.PI / 4),
            (Inf, Inf, Math.PI / 4), (-Inf, Inf, -Math.PI / 4),
            (NaN, 1.0, NaN), (1.0, NaN, NaN), (NaN, NaN, NaN), (NaN, Inf, NaN), (Inf, NaN, NaN),
        ];
        foreach (var (y, x, expected) in lines)
        {
            Same(expected, CudaCalls.atan2(y, x), $"atan2({y:R}, {x:R})");
        }
    }

    [Fact]
    public void ErrorAndGammaFunctions()
    {
        Returns(CudaCalls.erf, (0.0, 0.0), (-0.0, -0.0), (Inf, 1.0), (-Inf, -1.0), (NaN, NaN));
        Returns(CudaCalls.erfc, (-Inf, 2.0), (Inf, 0.0), (NaN, NaN));
        Returns(CudaCalls.tgamma, (0.0, Inf), (-0.0, -Inf), (-1.0, NaN), (-2.0, NaN), (-1e300, NaN), (-Inf, NaN), (Inf, Inf), (NaN, NaN));
        Returns(CudaCalls.lgamma, (1.0, 0.0), (2.0, 0.0), (0.0, Inf), (-0.0, Inf), (-1.0, Inf), (-2.0, Inf), (-1e300, Inf), (-Inf, Inf), (Inf, Inf), (NaN, NaN));
    }

    // The same bits, the sign of a zero included; for NaN, any NaN.
    private static void Returns(Func<double, double> function, params ReadOnlySpan<(double X, double Result)> lines)
    {
        foreach (var (x, expected) in lines)
        {
            Same(expected, function(x), $"f({x:R})");
        }
    }

    private static void Same(double expected, double actual, string call)
    {
        if (double.IsNaN(expected))
        {
            Assert.True(double.IsNaN(actual), $"{call} = {actual:R}");
        }
        else
        {
            Assert.True(BitConverter.DoubleToInt64Bits(expected) == BitConverter.DoubleToInt64Bits(actual), $"{call} = {actual:R}, not {expected:R}");
        }
    }

    private static void Near(double expected, double actual) =>
        Assert.Equal(expected, actual, 1e-15);
}
