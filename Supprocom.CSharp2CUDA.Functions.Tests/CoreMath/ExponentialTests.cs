using Supprocom.CSharp2CUDA.Functions.CoreMath.Single;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

public sealed class ExponentialTests
{
    [Fact]
    public void ExpHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathExpf.Exp,
            (0.0f, 1.0f),
            (-0.0f, 1.0f),
            (float.NegativeInfinity, 0.0f),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN));

    [Fact]
    public void ExpIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathExpf.Exp, Math.Exp);

    [Fact]
    public void ExpIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathExpf.Exp, Math.Exp, "ExpHardCases.txt");

    [Fact]
    public void Exp2HasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathExp2f.Exp2,
            (0.0f, 1.0f),
            (-0.0f, 1.0f),
            (float.NegativeInfinity, 0.0f),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN));

    [Fact]
    public void Exp2IsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathExp2f.Exp2, x => Math.Pow(2, x));

    [Fact]
    public void Exp2IsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathExp2f.Exp2, x => Math.Pow(2, x), "Exp2HardCases.txt");

    [Fact]
    public void Exp10HasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathExp10f.Exp10,
            (0.0f, 1.0f),
            (-0.0f, 1.0f),
            (float.NegativeInfinity, 0.0f),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN));

    [Fact]
    public void Exp10IsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathExp10f.Exp10, x => Math.Pow(10, x));

    [Fact]
    public void Exp10IsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathExp10f.Exp10, x => Math.Pow(10, x), "Exp10HardCases.txt");

    [Fact]
    public void Expm1HasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathExpm1f.Expm1,
            (0.0f, 0.0f),
            (-0.0f, -0.0f),
            (float.NegativeInfinity, -1.0f),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN));

    [Fact]
    public void Expm1IsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathExpm1f.Expm1, References.ExpMinusOne);

    [Fact]
    public void Expm1IsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathExpm1f.Expm1, References.ExpMinusOne, "Expm1HardCases.txt");
}
