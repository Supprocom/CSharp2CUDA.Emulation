using Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;
using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

public sealed class TrigonometricTests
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
    public void SinIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathSinf.Sin, Math.Sin, "SinHardCases.txt");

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
    public void CosIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathCosf.Cos, Math.Cos, "CosHardCases.txt");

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
    public void TanIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathTanf.Tan, Math.Tan, "TanHardCases.txt");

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
    public void SinPiIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathSinpif.SinPi, References.SinPi, "SinPiHardCases.txt");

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
    public void CosPiIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathCospif.CosPi, References.CosPi, "CosPiHardCases.txt");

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
    public void SinCosIsCorrectlyRoundedOnHardCasesAndASample()
    {
        Rounding.AssertHardCases("SincosHardCases.txt", (x, expected) =>
        {
            float sine = 0;
            float cosine = 0;
            CoreMathSincosf.SinCos(x, ref sine, ref cosine);
            Assert.True(Rounding.Same(expected[0], sine) && Rounding.Same(expected[1], cosine), $"input {x:R}");
        });
        Rounding.AssertSample(CheckSinCos);
    }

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
