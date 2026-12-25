using Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;
using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

public sealed class GammaTests
{
    [Fact]
    public void TgammaHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathTgammaf.Tgamma,
            (0.0f, float.PositiveInfinity),
            (-0.0f, float.NegativeInfinity),
            (-1.0f, float.NaN),
            (-2.0f, float.NaN),
            (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN),
            (1.0f, 1.0f),
            (5.0f, 24.0f),
            (11.0f, 3628800.0f));

    [Fact]
    public void TgammaIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathTgammaf.Tgamma, References.Gamma, References.SeriesError);

    [Fact]
    public void TgammaIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathTgammaf.Tgamma, References.Gamma, "TgammaHardCases.txt", References.SeriesError);

    [Fact]
    public void LgammaHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathLgammaf.Lgamma,
            (1.0f, 0.0f),
            (2.0f, 0.0f),
            (0.0f, float.PositiveInfinity),
            (-0.0f, float.PositiveInfinity),
            (-1.0f, float.PositiveInfinity),
            (-10.0f, float.PositiveInfinity),
            (float.NegativeInfinity, float.PositiveInfinity),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN));

    [Fact]
    public void LgammaIsCorrectlyRoundedAtEdges()
    {
        foreach (var bits in Rounding.EdgeBits)
        {
            Assert.True(CheckLgamma(BitConverter.UInt32BitsToSingle(bits)) != Verdict.Wrong, $"input 0x{bits:x8}");
        }
    }

    [Fact]
    public void LgammaIsCorrectlyRoundedOnHardCasesAndASample()
    {
        Rounding.AssertHardCases("LgammaHardCases.txt", (x, expected) => Assert.True(Rounding.Same(expected[0], CoreMathLgammaf.Lgamma(x)), $"input {x:R}"));
        Rounding.AssertSample(CheckLgamma);
    }

    private static Verdict CheckLgamma(float x)
    {
        // below zero the reference subtracts terms near 1 from each other, so its error there has an absolute part
        var (low, high) = Rounding.Bounds(References.LogGamma(x), References.SeriesError, x < 0 ? 1.0 / (1L << 48) : 0);
        return Rounding.Judge(CoreMathLgammaf.Lgamma(x), low, high);
    }
}
