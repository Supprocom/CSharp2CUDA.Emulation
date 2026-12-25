using Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;
using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

public sealed class CoreMathTrigonometricTests
{
    private const double NaN = double.NaN, Infinity = double.PositiveInfinity, NegativeInfinity = double.NegativeInfinity;

    // Each line of Data/<name>.txt: the arguments and the results of CORE-MATH's C function, as the bits in hex.
    // The first lines are edge values and the neighbours of the port's thresholds, the rest are CORE-MATH's hard cases.
    [Theory]
    [InlineData("sin")]
    [InlineData("cos")]
    [InlineData("sincos")]
    [InlineData("sinpi")]
    [InlineData("cospi")]
    [InlineData("asin")]
    [InlineData("acos")]
    [InlineData("atan")]
    [InlineData("atan2")]
    [InlineData("tan")]
    public void GivesTheResultsOfTheCSource(string name) =>
        CoreMathTestData.AssertFileResults(name, string.Equals(name, "atan2", StringComparison.Ordinal) ? 2 : 1, Call);

    // The "Returns" lists of CUDA's Math API, group__CUDA__MATH__DOUBLE: function, x, y (0 if unused), results (the second one only where there are two).
    public static TheoryData<string, double, double, double, double> SpecialValues => new()
    {
        { "sin", 0.0, 0, 0.0, 0 },
        { "sin", -0.0, 0, -0.0, 0 },
        { "sin", Infinity, 0, NaN, 0 },
        { "sin", NegativeInfinity, 0, NaN, 0 },
        { "sin", NaN, 0, NaN, 0 },
        { "cos", 0.0, 0, 1.0, 0 },
        { "cos", -0.0, 0, 1.0, 0 },
        { "cos", Infinity, 0, NaN, 0 },
        { "cos", NegativeInfinity, 0, NaN, 0 },
        { "cos", NaN, 0, NaN, 0 },
        { "sincos", 0.0, 0, 0.0, 1.0 },
        { "sincos", -0.0, 0, -0.0, 1.0 },
        { "sincos", Infinity, 0, NaN, NaN },
        { "sincos", NegativeInfinity, 0, NaN, NaN },
        { "sincos", NaN, 0, NaN, NaN },
        { "sinpi", 0.0, 0, 0.0, 0 },
        { "sinpi", -0.0, 0, -0.0, 0 },
        { "sinpi", Infinity, 0, NaN, 0 },
        { "sinpi", NegativeInfinity, 0, NaN, 0 },
        { "sinpi", NaN, 0, NaN, 0 },
        { "cospi", 0.0, 0, 1.0, 0 },
        { "cospi", -0.0, 0, 1.0, 0 },
        { "cospi", Infinity, 0, NaN, 0 },
        { "cospi", NegativeInfinity, 0, NaN, 0 },
        { "cospi", NaN, 0, NaN, 0 },
        { "tan", 0.0, 0, 0.0, 0 },
        { "tan", -0.0, 0, -0.0, 0 },
        { "tan", Infinity, 0, NaN, 0 },
        { "tan", NegativeInfinity, 0, NaN, 0 },
        { "tan", NaN, 0, NaN, 0 },
    };

    public static TheoryData<string, double, double, double, double> InverseSpecialValues => new()
    {
        { "asin", 0.0, 0, 0.0, 0 },
        { "asin", -0.0, 0, -0.0, 0 },
        { "asin", 1.5, 0, NaN, 0 },
        { "asin", -1.5, 0, NaN, 0 },
        { "asin", Infinity, 0, NaN, 0 },
        { "asin", NaN, 0, NaN, 0 },
        { "asin", 1.0, 0, 1.5707963267948966, 0 },
        { "asin", -1.0, 0, -1.5707963267948966, 0 },
        { "acos", 1.0, 0, 0.0, 0 },
        { "acos", 1.5, 0, NaN, 0 },
        { "acos", -1.5, 0, NaN, 0 },
        { "acos", Infinity, 0, NaN, 0 },
        { "acos", NaN, 0, NaN, 0 },
        { "acos", -1.0, 0, Math.PI, 0 },
        { "acos", 0.0, 0, 1.5707963267948966, 0 },
        { "atan", 0.0, 0, 0.0, 0 },
        { "atan", -0.0, 0, -0.0, 0 },
        { "atan", Infinity, 0, 1.5707963267948966, 0 },
        { "atan", NegativeInfinity, 0, -1.5707963267948966, 0 },
        { "atan", NaN, 0, NaN, 0 },
        { "atan2", 0.0, -0.0, Math.PI, 0 },
        { "atan2", -0.0, -0.0, -Math.PI, 0 },
        { "atan2", 0.0, 0.0, 0.0, 0 },
        { "atan2", -0.0, 0.0, -0.0, 0 },
        { "atan2", 0.0, -2, Math.PI, 0 },
        { "atan2", -0.0, -2, -Math.PI, 0 },
        { "atan2", 0.0, 2, 0.0, 0 },
        { "atan2", -0.0, 2, -0.0, 0 },
        { "atan2", -2, 0.0, -1.5707963267948966, 0 },
        { "atan2", -2, -0.0, -1.5707963267948966, 0 },
        { "atan2", 2, 0.0, 1.5707963267948966, 0 },
        { "atan2", 2, -0.0, 1.5707963267948966, 0 },
        { "atan2", 2, NegativeInfinity, Math.PI, 0 },
        { "atan2", -2, NegativeInfinity, -Math.PI, 0 },
        { "atan2", 2, Infinity, 0.0, 0 },
        { "atan2", -2, Infinity, -0.0, 0 },
        { "atan2", Infinity, 2, 1.5707963267948966, 0 },
        { "atan2", NegativeInfinity, -2, -1.5707963267948966, 0 },
        { "atan2", Infinity, NegativeInfinity, 2.356194490192345, 0 },
        { "atan2", NegativeInfinity, NegativeInfinity, -2.356194490192345, 0 },
        { "atan2", Infinity, Infinity, 0.7853981633974483, 0 },
        { "atan2", NegativeInfinity, Infinity, -0.7853981633974483, 0 },
        { "atan2", NaN, 1, NaN, 0 },
        { "atan2", 1, NaN, NaN, 0 },
    };

    [Theory]
    [MemberData(nameof(SpecialValues))]
    [MemberData(nameof(InverseSpecialValues))]
    public void GivesCudasSpecialValues(string name, double x, double y, double first, double second)
    {
        var results = Call(name, x, y);
        double[] expected = [first, second];
        for (var i = 0; i < results.Length; i++)
        {
            Assert.True(CoreMathTestData.Same(expected[i], results[i]), $"{name}({x:R}, {y:R}): {results[i]:R}");
        }
    }

    // .NET's functions come from another implementation, so they show that the results are those of the right function.
    [Theory]
    [InlineData("sin", 3)]
    [InlineData("cos", 3)]
    [InlineData("sincos", 3)]
    [InlineData("sinpi", 3)]
    [InlineData("cospi", 3)]
    [InlineData("asin", 3)]
    [InlineData("acos", 3)]
    [InlineData("atan", 3)]
    [InlineData("atan2", 3)]
    [InlineData("tan", 3)]
    public void IsCloseToDotNet(string name, long ulps)
    {
        var worst = 0L;
        foreach (var (x, y) in Arguments(name, 100_000))
        {
            var expected = Reference(name, x, y);
            var results = Call(name, x, y);
            for (var i = 0; i < results.Length; i++)
            {
                worst = Math.Max(worst, Math.Abs(CoreMathTestData.Ordinal(expected[i]) - CoreMathTestData.Ordinal(results[i])));
            }
        }

        Assert.InRange(worst, 0, ulps);
    }

    private static double[] Call(string name, double x, double y)
    {
        switch (name)
        {
            case "sin":
                return [CoreMathSin.Sin(x)];
            case "cos":
                return [CoreMathCos.Cos(x)];
            case "sinpi":
                return [CoreMathSinPi.SinPi(x)];
            case "cospi":
                return [CoreMathCosPi.CosPi(x)];
            case "sincos":
                CoreMathSinCos.SinCos(x, out var sine, out var cosine);
                return [sine, cosine];
            case "asin":
                return [CoreMathAsin.Asin(x)];
            case "acos":
                return [CoreMathAcos.Acos(x)];
            case "atan":
                return [CoreMathAtan.Atan(x)];
            case "atan2":
                return [CoreMathAtan2.Atan2(x, y)];
            case "tan":
                return [CoreMathTan.Tan(x)];
            default:
                throw new ArgumentOutOfRangeException(nameof(name), name, "No such function.");
        }
    }

    private static double[] Reference(string name, double x, double y) => name switch
    {
        "sin" => [Math.Sin(x)],
        "cos" => [Math.Cos(x)],
        "sincos" => [Math.Sin(x), Math.Cos(x)],
        "sinpi" => [double.SinPi(x)],
        "cospi" => [double.CosPi(x)],
        "asin" => [Math.Asin(x)],
        "acos" => [Math.Acos(x)],
        "atan" => [Math.Atan(x)],
        "atan2" => [Math.Atan2(x, y)],
        "tan" => [Math.Tan(x)],
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No such function."),
    };

    // Half of the arguments are spread evenly over [-100, 100], half over the binary exponents of the domain.
    private static IEnumerable<(double X, double Y)> Arguments(string name, int count)
    {
        using var random = Inputs.Random(4, 2 * count).GetEnumerator();
        for (var i = 0; i < count; i++)
        {
            ulong a = CoreMathTestData.Next(random), b = CoreMathTestData.Next(random);
            var even = (i & 1) == 0;
            yield return name switch
            {
                "sin" or "cos" or "sincos" => (even ? CoreMathTestData.Uniform(a, -100, 100) : CoreMathTestData.Magnitude(a, b, -30, 1023), 0),
                "sinpi" or "cospi" => (even ? CoreMathTestData.Uniform(a, -4, 4) : CoreMathTestData.Magnitude(a, b, -60, 40), 0),
                "asin" => (even ? CoreMathTestData.Uniform(a, -1, 1) : CoreMathTestData.Magnitude(a, b, -60, 0), 0),
                "acos" => (even ? CoreMathTestData.Uniform(a, -1, 1) : CoreMathTestData.Magnitude(a, b, -60, 0), 0),
                "atan" => (even ? CoreMathTestData.Uniform(a, -100, 100) : CoreMathTestData.Magnitude(a, b, -40, 60), 0),
                "atan2" => (CoreMathTestData.Magnitude(a, b, -30, 30), CoreMathTestData.Magnitude(b, a, -30, 30)),
                "tan" => (even ? CoreMathTestData.Uniform(a, -100, 100) : CoreMathTestData.Magnitude(a, b, -30, 1023), 0),
                _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No such function."),
            };
        }
    }
}
