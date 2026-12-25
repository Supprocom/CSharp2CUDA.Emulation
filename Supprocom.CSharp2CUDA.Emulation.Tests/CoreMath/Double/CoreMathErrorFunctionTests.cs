using Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;
using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

public sealed class CoreMathErrorFunctionTests
{
    private const double NaN = double.NaN, Infinity = double.PositiveInfinity, NegativeInfinity = double.NegativeInfinity;

    [Theory]
    [InlineData("erf")]
    [InlineData("erfc")]
    public void GivesTheResultsOfTheCSource(string name) => CoreMathTestData.AssertFileResults(name, 1, Call);

    // The "Returns" lists of CUDA's Math API, group__CUDA__MATH__DOUBLE, and known values of the functions.
    public static TheoryData<string, double, double> SpecialValues => new()
    {
        { "erf", 0.0, 0.0 },
        { "erf", -0.0, -0.0 },
        { "erf", Infinity, 1.0 },
        { "erf", NegativeInfinity, -1.0 },
        { "erf", NaN, NaN },
        { "erf", 0.5, 0.5204998778130465 },
        { "erf", 1.0, 0.8427007929497149 },
        { "erf", -2.0, -0.9953222650189527 },
        { "erfc", NegativeInfinity, 2.0 },
        { "erfc", Infinity, 0.0 },
        { "erfc", NaN, NaN },
        { "erfc", 0.0, 1.0 },
        { "erfc", 1.0, 0.15729920705028513 },
        { "erfc", 10.0, 2.088487583762545e-45 },
    };

    [Theory]
    [MemberData(nameof(SpecialValues))]
    public void GivesSpecialAndKnownValues(string name, double x, double expected)
    {
        var result = Call(name, x, 0)[0];
        Assert.True(CoreMathTestData.Same(expected, result), $"{name}({x:R}): {result:R}");
    }

    // The bound is CUDA's documented one; the reference formulas are independent of CORE-MATH.
    [Theory]
    [InlineData("erf", 2, -6, 6)]
    [InlineData("erfc", 5, -6, 27)]
    public void IsCloseToATextbookFormula(string name, long ulps, double low, double high)
    {
        var worst = 0L;
        var at = 0.0;
        foreach (var x in Arguments(low, high, 20_000))
        {
            var expected = string.Equals(name, "erf", StringComparison.Ordinal)
                ? CoreMathReference.Erf(x)
                : CoreMathReference.Erfc(x);
            var distance = Math.Abs(CoreMathTestData.Ordinal(expected) - CoreMathTestData.Ordinal(Call(name, x, 0)[0]));
            if (distance > worst)
            {
                (worst, at) = (distance, x);
            }
        }

        Assert.True(worst <= ulps, $"{name}({at:R}) is {worst} ulp from the formula.");
    }

    private static double[] Call(string name, double x, double y) => name switch
    {
        "erf" => [CoreMathErf.Erf(x)],
        "erfc" => [CoreMathErfc.Erfc(x)],
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No such function."),
    };

    // Half of the arguments are spread evenly over [low, high], half over the binary exponents up to 2^2.
    private static IEnumerable<double> Arguments(double low, double high, int count)
    {
        using var random = Inputs.Random(5, 2 * count).GetEnumerator();
        for (var i = 0; i < count; i++)
        {
            var a = CoreMathTestData.Next(random);
            var b = CoreMathTestData.Next(random);
            yield return (i & 1) == 0 ? CoreMathTestData.Uniform(a, low, high) : CoreMathTestData.Magnitude(a, b, -30, 2);
        }
    }
}
