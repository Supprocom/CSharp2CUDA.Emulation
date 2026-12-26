using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Functions.Tests.Special;

public class ErrorFunctionTests(ITestOutputHelper output)
{
    private const int Precision = 200;

    private static BigFloat Of(double x) => BigFloat.Of(x, Precision);

    private static BigFloat Erfcx(double x) => x >= 0
        ? SpecialReference.Erfcx(Of(x))
        : (SpecialReference.Exp(Of(x) * Of(x)) * 2) - SpecialReference.Erfcx(Of(-x));

    private static BigFloat Cdf(double x) =>
        SpecialReference.Erfc(-(Of(x) * SpecialReference.Int(2, Precision).Sqrt().Scale(-1))).Scale(-1);

    // The reference solves for the root from the result under test.
    private static BigFloat InverseErf(double x, double result) => Math.Abs(x) <= 0.5
        ? SpecialReference.InverseErf(Of(x), result)
        : InverseErfcOf(SpecialReference.Int(1, Precision) - Of(Math.Abs(x)), Math.Abs(result), x < 0);

    private static BigFloat InverseErfcOf(BigFloat t, double guess, bool negate)
    {
        var y = SpecialReference.InverseErfc(t, guess);
        return negate ? -y : y;
    }

    private static BigFloat InverseErfc(BigFloat t, double result)
    {
        var value = t.ToDouble();
        if (value < 0.5)
        {
            return SpecialReference.InverseErfc(t, result);
        }

        return value > 1.5
            ? -SpecialReference.InverseErfc(SpecialReference.Int(2, Precision) - t, -result)
            : SpecialReference.InverseErf(SpecialReference.Int(1, Precision) - t, result);
    }

    private static BigFloat InverseCdf(double p, double result)
    {
        var root = SpecialReference.Int(2, Precision).Sqrt();
        return -(root * InverseErfc(Of(p).Scale(1), -result * Math.Sqrt(0.5)));
    }

    private static double[] ErfcxInputs() =>
    [
        .. Samples.Spread(21, 300, -1074, 1023).BothSigns().Where(x => x > -27),
        .. Samples.Uniform(22, 400, -26.7, 12), .. Samples.Uniform(23, 200, 0, 40),
        .. Samples.Around(10), .. Samples.Around(0.0625), .. Samples.Around(9.9375), .. Samples.Around(26.0),
        .. Samples.Around(-26.628735713751487, 8), .. Samples.Around(1e154), 0, double.MaxValue,
    ];

    private static double[] CdfInputs() =>
    [
        .. Samples.Spread(31, 300, -1074, 6).BothSigns().Where(x => Math.Abs(x) < 40),
        .. Samples.Uniform(32, 500, -38.6, 9), .. Samples.Uniform(33, 150, -3, 3),
        .. Samples.Around(-37.5), .. Samples.Around(-38.4), .. Samples.Around(-14.142135623730951),
        .. Samples.Around(8.2), 0,
    ];

    private static double[] ErfInvInputs() =>
    [
        .. Samples.Spread(41, 300, -1074, -1).BothSigns(), .. Samples.Uniform(42, 400, -1, 1),
        .. Samples.Spread(43, 200, -53, -2).Select(d => 1 - d).BothSigns(),
        .. Samples.Around(0.5, 8).BothSigns(), .. Samples.Around(Math.ScaleB(1, -40)),
        Math.BitDecrement(1.0), -Math.BitDecrement(1.0), double.Epsilon,
    ];

    private static double[] ErfcInvInputs() =>
    [
        .. Samples.Spread(51, 400, -1074, -1), .. Samples.Uniform(52, 300, 0, 2),
        .. Samples.Spread(53, 150, -52, -2).Select(d => 2 - d), .. Samples.Spread(54, 100, -52, -2).Select(d => 1 - d),
        .. Samples.Around(0.5, 8), .. Samples.Around(1.5, 8), .. Samples.Around(1), double.Epsilon,
        Math.BitDecrement(2.0),
    ];

    private static double[] ProbabilityInputs() =>
    [
        .. Samples.Spread(61, 400, -1074, -2), .. Samples.Uniform(62, 300, 0, 1),
        .. Samples.Spread(63, 150, -53, -2).Select(d => 1 - d), .. Samples.Spread(64, 100, -52, -3).Select(d => 0.5 - d),
        .. Samples.Around(0.25, 8), .. Samples.Around(0.75, 8), .. Samples.Around(0.5), double.Epsilon,
        Math.BitDecrement(1.0),
    ];

    private void Check(
        string name, double[] inputs, Func<double, double> call, Func<double, double, BigFloat> exact)
    {
        var (ulps, at) = Samples.Worst(inputs, x =>
        {
            var result = call(x);
            return result == 0 && x == 0 ? 0 : exact(x, result).Ulps(result);
        });
        output.WriteLine($"{name}: {ulps:F4} ulp at {at:R}");
        Assert.True(ulps <= 0.51, $"{name}: {ulps} ulp at {at:R}");
    }

    private void CheckSingle(
        string name, double[] inputs, Func<float, float> call, Func<double, double, BigFloat> exact)
    {
        var floats = inputs.Select(x => (float)x).Where(float.IsFinite).ToArray();
        var (ulps, at) = Samples.Worst(floats, x =>
        {
            var result = call(x);
            return result == 0 && x == 0 ? 0 : exact(x, result).Ulps(result, 23, -126, 127);
        });
        output.WriteLine($"{name}: {ulps:F4} ulp at {at:R}");
        Assert.True(ulps <= 0.51, $"{name}: {ulps} ulp at {at:R}");
    }

    [Fact]
    public void ScaledComplement()
    {
        Check("erfcx", ErfcxInputs(), CudaCalls.erfcx, (x, _) => Erfcx(x));
        CheckSingle("erfcxf", [.. ErfcxInputs().Where(x => x > -9.3)], CudaFloat.erfcxf, (x, _) => Erfcx(x));
    }

    [Fact]
    public void NormalDistribution()
    {
        Check("normcdf", CdfInputs(), CudaCalls.normcdf, (x, _) => Cdf(x));
        CheckSingle("normcdff", [.. CdfInputs().Where(x => x > -14.2)], CudaFloat.normcdff, (x, _) => Cdf(x));
    }

    [Fact]
    public void InverseError()
    {
        Check("erfinv", ErfInvInputs(), CudaCalls.erfinv, InverseErf);
        CheckSingle(
            "erfinvf",
            [.. ErfInvInputs().Where(x => Math.Abs((float)x) is < 1 and > 1e-40f)],
            CudaFloat.erfinvf,
            InverseErf);
    }

    [Fact]
    public void InverseComplement()
    {
        Check("erfcinv", ErfcInvInputs(), CudaCalls.erfcinv, (t, y) => InverseErfc(Of(t), y));
        CheckSingle(
            "erfcinvf",
            [.. ErfcInvInputs().Where(x => (float)x is > 0 and < 2)],
            CudaFloat.erfcinvf,
            (t, y) => InverseErfc(Of(t), y));
    }

    [Fact]
    public void InverseNormalDistribution()
    {
        Check("normcdfinv", ProbabilityInputs(), CudaCalls.normcdfinv, InverseCdf);
        CheckSingle(
            "normcdfinvf",
            [.. ProbabilityInputs().Where(x => (float)x is > 0 and < 1)],
            CudaFloat.normcdfinvf,
            InverseCdf);
    }

    [Fact]
    public void ReferenceAgrees()
    {
        // The reference's series and continued fraction for erfcx meet.
        var low = SpecialReference.Erfcx(Of(6 - Math.ScaleB(1, -40)));
        var high = SpecialReference.Erfcx(Of(6));
        Assert.True(Math.Abs(((low - high) / high).ToDouble()) < 1e-11);
        var series = SpecialReference.Exp(Of(36)) * (SpecialReference.Int(1, 260) - SpecialReference.Erf(SpecialReference.Int(6, 260)));
        Assert.True(Math.Abs(((series - high) / high).ToDouble()) < 1e-30);
    }

    [Fact]
    public void SpecialValues()
    {
        var infinity = double.PositiveInfinity;
        Assert.Equal(1, CudaCalls.normcdf(infinity));
        AssertBits(0.0, CudaCalls.normcdf(-infinity));
        Assert.Equal(1, CudaCalls.normcdf(1e300));
        AssertBits(0.0, CudaCalls.normcdf(-1e300));
        Assert.Equal(0.5, CudaCalls.normcdf(-0.0));
        Assert.Equal(-infinity, CudaCalls.normcdfinv(0));
        Assert.Equal(-infinity, CudaCalls.normcdfinv(-0.0));
        Assert.Equal(infinity, CudaCalls.normcdfinv(1));
        AssertBits(0.0, CudaCalls.normcdfinv(0.5));
        AssertNaN(CudaCalls.normcdfinv(Math.BitIncrement(1.0)), CudaCalls.normcdfinv(-double.Epsilon), CudaCalls.normcdfinv(infinity));
        AssertBits(0.0, CudaCalls.erfinv(0.0));
        AssertBits(-0.0, CudaCalls.erfinv(-0.0));
        Assert.Equal(infinity, CudaCalls.erfinv(1));
        Assert.Equal(-infinity, CudaCalls.erfinv(-1));
        AssertNaN(CudaCalls.erfinv(Math.BitIncrement(1.0)), CudaCalls.erfinv(-2), CudaCalls.erfinv(infinity));
        Assert.Equal(infinity, CudaCalls.erfcinv(0));
        Assert.Equal(infinity, CudaCalls.erfcinv(-0.0));
        Assert.Equal(-infinity, CudaCalls.erfcinv(2));
        AssertBits(0.0, CudaCalls.erfcinv(1));
        AssertNaN(CudaCalls.erfcinv(-double.Epsilon), CudaCalls.erfcinv(Math.BitIncrement(2.0)), CudaCalls.erfcinv(-infinity));
        Assert.Equal(infinity, CudaCalls.erfcx(-infinity));
        Assert.Equal(infinity, CudaCalls.erfcx(-1e300));
        Assert.Equal(infinity, CudaCalls.erfcx(-27));
        AssertBits(0.0, CudaCalls.erfcx(infinity));
        Assert.Equal(1, CudaCalls.erfcx(-0.0));
        AssertNaN(CudaCalls.erfcx(double.NaN), CudaCalls.normcdf(double.NaN), CudaCalls.normcdfinv(double.NaN));
        AssertNaN(CudaCalls.erfinv(double.NaN), CudaCalls.erfcinv(double.NaN), CudaFloat.erfcxf(float.NaN));
        Assert.Equal(-0f, CudaFloat.erfinvf(-0f));
        Assert.True(float.IsNegative(CudaFloatFtz.erfinvf(-float.Epsilon)));
        Assert.Equal(0, CudaFloatFtz.erfinvf(float.Epsilon));
        Assert.Equal(float.PositiveInfinity, CudaFloatFtz.erfcinvf(float.Epsilon));
        Assert.Equal(float.NegativeInfinity, CudaFloatFtz.normcdfinvf(float.Epsilon));
        Assert.Equal(0, CudaFloatFtz.normcdff(-13.5f));
        Assert.NotEqual(0, CudaFloat.normcdff(-13.5f));
    }

    private static void AssertBits(double expected, double actual) =>
        Assert.Equal(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(actual));

    private static void AssertNaN(params double[] values) => Assert.All(values, x => Assert.True(double.IsNaN(x)));
}
