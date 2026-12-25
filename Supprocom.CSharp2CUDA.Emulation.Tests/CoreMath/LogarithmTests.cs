using Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

[Collection("EveryInput")]
public sealed class LogarithmTests(ITestOutputHelper output)
{
    [Fact]
    public void LogHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathLogf.Log,
            (0.0f, float.NegativeInfinity),
            (-0.0f, float.NegativeInfinity),
            (1.0f, 0.0f),
            (-1.0f, float.NaN),
            (-float.Epsilon, float.NaN),
            (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN));

    [Fact]
    public void LogIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathLogf.Log, Math.Log);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void LogIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathLogf.Log, Math.Log);

    [Fact]
    public void Log2HasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathLog2f.Log2,
            (0.0f, float.NegativeInfinity),
            (-0.0f, float.NegativeInfinity),
            (1.0f, 0.0f),
            (-1.0f, float.NaN),
            (-float.Epsilon, float.NaN),
            (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN));

    [Fact]
    public void Log2IsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathLog2f.Log2, Math.Log2);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void Log2IsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathLog2f.Log2, Math.Log2);

    [Fact]
    public void Log10HasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathLog10f.Log10,
            (0.0f, float.NegativeInfinity),
            (-0.0f, float.NegativeInfinity),
            (1.0f, 0.0f),
            (-1.0f, float.NaN),
            (-float.Epsilon, float.NaN),
            (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN));

    [Fact]
    public void Log10IsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathLog10f.Log10, Math.Log10);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void Log10IsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathLog10f.Log10, Math.Log10);

    [Fact]
    public void Log1pHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathLog1pf.Log1p,
            (0.0f, 0.0f),
            (-0.0f, -0.0f),
            (-1.0f, float.NegativeInfinity),
            (-2.0f, float.NaN),
            (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN));

    [Fact]
    public void Log1pIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathLog1pf.Log1p, References.LogOnePlus);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void Log1pIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathLog1pf.Log1p, References.LogOnePlus);
}
