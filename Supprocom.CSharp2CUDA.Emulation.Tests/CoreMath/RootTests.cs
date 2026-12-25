using Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;
using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

public sealed class RootTests
{
    [Fact]
    public void CbrtHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathCbrtf.Cbrt,
            (0.0f, 0.0f),
            (-0.0f, -0.0f),
            (float.NegativeInfinity, float.NegativeInfinity),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN),
            (8.0f, 2.0f),
            (-27.0f, -3.0f));

    [Fact]
    public void CbrtIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathCbrtf.Cbrt, Math.Cbrt);

    [Fact]
    public void CbrtIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathCbrtf.Cbrt, Math.Cbrt, "CbrtHardCases.txt");

    [Fact]
    public void RsqrtHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathRsqrtf.Rsqrt,
            (0.0f, float.PositiveInfinity),
            (-0.0f, float.NegativeInfinity),
            (float.PositiveInfinity, 0.0f),
            (-1.0f, float.NaN),
            (float.NegativeInfinity, float.NaN),
            (float.NaN, float.NaN),
            (4.0f, 0.5f));

    [Fact]
    public void RsqrtIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathRsqrtf.Rsqrt, x => 1 / Math.Sqrt(x));

    [Fact]
    public void RsqrtIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathRsqrtf.Rsqrt, x => 1 / Math.Sqrt(x), "RsqrtHardCases.txt");
}
