using Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

[Collection("EveryInput")]
public sealed class TrigonometricTests(ITestOutputHelper output)
{
    [Fact]
    public void SinHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathSinf.Sin,
            (0.0f, 0.0f),
            (-0.0f, -0.0f),
            (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.NaN),
            (float.NaN, float.NaN));

    [Fact]
    public void SinIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathSinf.Sin, Math.Sin);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void SinIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathSinf.Sin, Math.Sin);

    [Fact]
    public void CosHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathCosf.Cos,
            (0.0f, 1.0f),
            (-0.0f, 1.0f),
            (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.NaN),
            (float.NaN, float.NaN));

    [Fact]
    public void CosIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathCosf.Cos, Math.Cos);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void CosIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathCosf.Cos, Math.Cos);

    [Fact]
    public void TanHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathTanf.Tan,
            (0.0f, 0.0f),
            (-0.0f, -0.0f),
            (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.NaN),
            (float.NaN, float.NaN));

    [Fact]
    public void TanIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathTanf.Tan, Math.Tan);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void TanIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathTanf.Tan, Math.Tan);

    [Fact]
    public void SinPiHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathSinpif.SinPi,
            (0.0f, 0.0f),
            (-0.0f, -0.0f),
            (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.NaN),
            (float.NaN, float.NaN));

    [Fact]
    public void SinPiIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathSinpif.SinPi, References.SinPi);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void SinPiIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathSinpif.SinPi, References.SinPi);

    [Fact]
    public void CosPiHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathCospif.CosPi,
            (0.0f, 1.0f),
            (-0.0f, 1.0f),
            (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.NaN),
            (float.NaN, float.NaN));

    [Fact]
    public void CosPiIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathCospif.CosPi, References.CosPi);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void CosPiIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathCospif.CosPi, References.CosPi);

    [Fact]
    public void SinCosGivesTheValuesOfSinAndCos()
    {
        foreach (var bits in Rounding.EdgeBits)
        {
            var x = BitConverter.UInt32BitsToSingle(bits);
            Assert.True(CheckSinCos(x) != Verdict.Wrong, $"input 0x{bits:x8}");
        }
    }

    [Fact]
    [Trait("Category", "EveryInput")]
    public void SinCosIsCorrectlyRoundedOnEveryInput() => Rounding.AssertEveryInput(output, CheckSinCos);

    private static Verdict CheckSinCos(float x)
    {
        float sine = 0;
        float cosine = 0;
        CoreMathSincosf.SinCos(x, ref sine, ref cosine);
        var (sineLow, sineHigh) = Rounding.Bounds(Math.Sin(x), Rounding.Library, 0);
        var (cosineLow, cosineHigh) = Rounding.Bounds(Math.Cos(x), Rounding.Library, 0);
        return Rounding.Judge(sine, sineLow, sineHigh) | Rounding.Judge(cosine, cosineLow, cosineHigh);
    }
}
