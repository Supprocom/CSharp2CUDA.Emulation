using Supprocom.CSharp2CUDA.Functions.CoreMath.Double;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

public sealed class CoreMathGammaTests
{
    private const double NaN = double.NaN, Infinity = double.PositiveInfinity, NegativeInfinity = double.NegativeInfinity;

    [Theory]
    [InlineData("tgamma")]
    [InlineData("lgamma")]
    public void GivesTheResultsOfTheCSource(string name) => CoreMathTestData.AssertFileResults(name, 1, Call);

    // The "Returns" lists of CUDA's Math API, group__CUDA__MATH__DOUBLE, and known values of the functions.
    public static TheoryData<string, double, double> SpecialValues => new()
    {
        { "tgamma", 0.0, Infinity },
        { "tgamma", -0.0, NegativeInfinity },
        { "tgamma", -1.0, NaN },
        { "tgamma", -200.0, NaN },
        { "tgamma", NegativeInfinity, NaN },
        { "tgamma", Infinity, Infinity },
        { "tgamma", NaN, NaN },
        { "tgamma", 0.5, 1.772453850905516 },
        { "tgamma", -0.5, -3.544907701811032 },
        { "tgamma", 1.0, 1.0 },
        { "tgamma", 5.0, 24.0 },
        { "tgamma", 10.0, 362880.0 },
        { "lgamma", 1.0, 0.0 },
        { "lgamma", 2.0, 0.0 },
        { "lgamma", 0.0, Infinity },
        { "lgamma", -0.0, Infinity },
        { "lgamma", -3.0, Infinity },
        { "lgamma", NegativeInfinity, Infinity },
        { "lgamma", Infinity, Infinity },
        { "lgamma", NaN, NaN },
        { "lgamma", 0.5, 0.5723649429247001 },
        { "lgamma", 10.0, 12.801827480081469 },
    };

    [Theory]
    [MemberData(nameof(SpecialValues))]
    public void GivesSpecialAndKnownValues(string name, double x, double expected)
    {
        var result = Call(name, x, 0)[0];
        Assert.True(CoreMathTestData.Same(expected, result), $"{name}({x:R}): {result:R}");
    }

    // The bound is CUDA's documented one; the reference is Stirling's series in decimal arithmetic.
    [Theory]
    [InlineData("tgamma", 10, -170, 171)]
    [InlineData("lgamma", 4, -100, 100)]
    public void IsCloseToATextbookFormula(string name, long ulps, double low, double high)
    {
        var worst = 0L;
        var at = 0.0;
        foreach (var x in Arguments(low, high, 10_000))
        {
            var expected = string.Equals(name, "tgamma", StringComparison.Ordinal)
                ? CoreMathReference.Tgamma(x)
                : CoreMathReference.Lgamma(x);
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
        "tgamma" => [CoreMathTgamma.Tgamma(x)],
        "lgamma" => [CoreMathLgamma.Lgamma(x)],
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No such function."),
    };

    // Half of the arguments are spread evenly over [low, high], half over the binary exponents from 2^-20 to 2^6.
    private static IEnumerable<double> Arguments(double low, double high, int count)
    {
        using var random = Inputs.Random(6, 2 * count).GetEnumerator();
        for (var i = 0; i < count; i++)
        {
            var a = CoreMathTestData.Next(random);
            var b = CoreMathTestData.Next(random);
            yield return (i & 1) == 0 ? CoreMathTestData.Uniform(a, low, high) : CoreMathTestData.Magnitude(a, b, -20, 6);
        }
    }
}
