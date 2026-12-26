using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Functions.Tests.Special;

public class InverseCubeRootTests(ITestOutputHelper output)
{
    // The error of a candidate y for x^(-1/3): |y - y*| is |x y^3 - 1| y / 3 to first order.
    private static double Ulps(double x, double y, int fractionBits, int smallestExponent)
    {
        const int precision = 220;
        var value = BigFloat.Of(y, precision);
        var residual = (BigFloat.Of(x, precision) * value * value * value) - SpecialReference.Int(1, precision);
        var exact = value - (value * residual / 3);
        return exact.Ulps(y, fractionBits, smallestExponent);
    }

    [Fact]
    public void Error()
    {
        double[] inputs =
        [
            .. Samples.Spread(11, 800, -1074, 1023),
            .. Samples.Uniform(12, 600, 1, 8),
            .. Samples.Around(1), .. Samples.Around(2), .. Samples.Around(4), .. Samples.Around(8),
            .. Samples.Around(0.125), double.Epsilon, double.MaxValue,
        ];
        var (ulps, at) = Samples.Worst(inputs.BothSigns(), x => Ulps(x, CudaCalls.rcbrt(x), 52, -1022));
        output.WriteLine($"rcbrt: {ulps:F4} ulp at {at:R}");
        var (single, atSingle) = Samples.Worst(
            inputs.Select(x => (float)x).Where(x => x != 0 && float.IsFinite(x)),
            x => Ulps(x, CudaFloat.rcbrtf(x), 23, -126));
        output.WriteLine($"rcbrtf: {single:F4} ulp at {atSingle:R}");
        Assert.True(ulps <= 0.51 && single <= 0.51);
    }

    [Fact]
    public void SpecialValues()
    {
        Assert.Equal(double.PositiveInfinity, CudaCalls.rcbrt(0));
        Assert.Equal(double.NegativeInfinity, CudaCalls.rcbrt(-0.0));
        Assert.Equal(0L, BitConverter.DoubleToInt64Bits(CudaCalls.rcbrt(double.PositiveInfinity)));
        Assert.Equal(long.MinValue, BitConverter.DoubleToInt64Bits(CudaCalls.rcbrt(double.NegativeInfinity)));
        Assert.True(double.IsNaN(CudaCalls.rcbrt(double.NaN)));
        Assert.Equal(0.5, CudaCalls.rcbrt(8));
        Assert.Equal(-2, CudaCalls.rcbrt(-0.125));
        Assert.Equal(float.NegativeInfinity, CudaFloat.rcbrtf(-0f));
        Assert.Equal(float.PositiveInfinity, CudaFloatFtz.rcbrtf(float.Epsilon));
        Assert.Equal(float.NegativeInfinity, CudaFloatFtz.rcbrtf(-float.Epsilon));
    }
}
