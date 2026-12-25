using Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

[Collection("EveryInput")]
public sealed class ErrorFunctionTests(ITestOutputHelper output)
{
    [Fact]
    public void ErfHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathErff.Erf,
            (0.0f, 0.0f),
            (-0.0f, -0.0f),
            (float.NegativeInfinity, -1.0f),
            (float.PositiveInfinity, 1.0f),
            (float.NaN, float.NaN));

    [Fact]
    public void ErfIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathErff.Erf, References.Erf, References.SeriesError);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void ErfIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathErff.Erf, References.Erf, References.SeriesError);

    [Fact]
    public void ErfcHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathErfcf.Erfc,
            (float.NegativeInfinity, 2.0f),
            (float.PositiveInfinity, 0.0f),
            (float.NaN, float.NaN),
            (0.0f, 1.0f));

    [Fact]
    public void ErfcIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathErfcf.Erfc, References.Erfc, References.SeriesError);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void ErfcIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathErfcf.Erfc, References.Erfc, References.SeriesError);
}
