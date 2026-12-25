using Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

[Collection("EveryInput")]
public sealed class ExponentialTests(ITestOutputHelper output)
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
    [Trait("Category", "EveryInput")]
    public void ExpIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathExpf.Exp, Math.Exp);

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
    [Trait("Category", "EveryInput")]
    public void Exp2IsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathExp2f.Exp2, x => Math.Pow(2, x));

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
    [Trait("Category", "EveryInput")]
    public void Exp10IsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathExp10f.Exp10, x => Math.Pow(10, x));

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
    [Trait("Category", "EveryInput")]
    public void Expm1IsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathExpm1f.Expm1, References.ExpMinusOne);
}
