using Supprocom.CSharp2CUDA.Functions.CoreMath.Single;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

public sealed class ErrorFunctionTests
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
    public void ErfIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathErff.Erf, References.Erf, "ErfHardCases.txt", References.SeriesError);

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
    public void ErfcIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathErfcf.Erfc, References.Erfc, "ErfcHardCases.txt", References.SeriesError);
}
