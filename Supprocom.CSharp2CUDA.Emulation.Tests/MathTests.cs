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

    [Fact]
    public void EachMemberCallsItsOwnFunction()
    {
        const double x = 0.3;
        Near(Math.Sin(x), Cuda.sin(x));
        Near(Math.Cos(x), Cuda.cos(x));
        Near(Math.Sin(Math.PI * x), Cuda.sinpi(x));
        Near(Math.Cos(Math.PI * x), Cuda.cospi(x));
        Near(Math.Asin(x), Cuda.asin(x));
        Near(Math.Acos(x), Cuda.acos(x));
        Near(Math.Tan(x), Cuda.tan(x));
        Near(Math.Atan(x), Cuda.atan(x));
        Near(Math.Atan2(0.3, 0.7), Cuda.atan2(0.3, 0.7));

        // .NET has no error or gamma function: published values at 0.5 and, for gamma, 4! = 24.
        Near(0.52049987781304653768, Cuda.erf(0.5));
        Near(0.47950012218695346232, Cuda.erfc(0.5));
        Near(24.0, Cuda.tgamma(5.0));
        Near(Math.Sqrt(Math.PI), Cuda.tgamma(0.5));
        Near(Math.Log(24.0), Cuda.lgamma(5.0));
        Near(Math.Log(Math.Sqrt(Math.PI)), Cuda.lgamma(0.5));

        Cuda.sincos(x, out var sine, out var cosine);
        Assert.Equal((Cuda.sin(x), Cuda.cos(x)), (sine, cosine));
        Cuda.sincospi(x, out sine, out cosine);
        Assert.Equal((Cuda.sinpi(x), Cuda.cospi(x)), (sine, cosine));
    }

    [Fact]
    public void SineAndCosine()
    {
        Returns(Cuda.sin, (0.0, 0.0), (-0.0, -0.0), (Inf, NaN), (-Inf, NaN), (NaN, NaN));
        Returns(Cuda.cos, (0.0, 1.0), (-0.0, 1.0), (Inf, NaN), (-Inf, NaN), (NaN, NaN));
        Returns(Cuda.sinpi, (0.0, 0.0), (-0.0, -0.0), (Inf, NaN), (-Inf, NaN), (NaN, NaN));
        Returns(Cuda.cospi, (0.0, 1.0), (-0.0, 1.0), (Inf, NaN), (-Inf, NaN), (NaN, NaN));
    }

    [Fact]
    public void ArcSineAndArcCosine()
    {
        Returns(Cuda.asin, (0.0, 0.0), (-0.0, -0.0), (1.0, Math.PI / 2), (-1.0, -Math.PI / 2), (Math.BitIncrement(1.0), NaN), (-2.0, NaN), (Inf, NaN), (NaN, NaN));
        Returns(Cuda.acos, (1.0, 0.0), (-1.0, Math.PI), (Math.BitIncrement(1.0), NaN), (-2.0, NaN), (-Inf, NaN), (NaN, NaN));
    }

    [Fact]
    public void TangentAndArcTangent()
    {
        Returns(Cuda.tan, (0.0, 0.0), (-0.0, -0.0), (Inf, NaN), (-Inf, NaN), (NaN, NaN));
        Returns(Cuda.atan, (0.0, 0.0), (-0.0, -0.0), (Inf, Math.PI / 2), (-Inf, -Math.PI / 2), (NaN, NaN));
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
            Same(expected, Cuda.atan2(y, x), $"atan2({y:R}, {x:R})");
        }
    }

    [Fact]
    public void ErrorAndGammaFunctions()
    {
        Returns(Cuda.erf, (0.0, 0.0), (-0.0, -0.0), (Inf, 1.0), (-Inf, -1.0), (NaN, NaN));
        Returns(Cuda.erfc, (-Inf, 2.0), (Inf, 0.0), (NaN, NaN));
        Returns(Cuda.tgamma, (0.0, Inf), (-0.0, -Inf), (-1.0, NaN), (-2.0, NaN), (-1e300, NaN), (-Inf, NaN), (Inf, Inf), (NaN, NaN));
        Returns(Cuda.lgamma, (1.0, 0.0), (2.0, 0.0), (0.0, Inf), (-0.0, Inf), (-1.0, Inf), (-2.0, Inf), (-1e300, Inf), (-Inf, Inf), (Inf, Inf), (NaN, NaN));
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
