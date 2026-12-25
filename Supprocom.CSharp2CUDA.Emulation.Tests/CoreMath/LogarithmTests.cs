using Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;
using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

public sealed class LogarithmTests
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
    public void LogIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathLogf.Log, Math.Log, "LogHardCases.txt");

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
    public void Log2IsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathLog2f.Log2, Math.Log2, "Log2HardCases.txt");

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
    public void Log10IsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathLog10f.Log10, Math.Log10, "Log10HardCases.txt");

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
    public void Log1pIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathLog1pf.Log1p, References.LogOnePlus, "Log1pHardCases.txt");
}
