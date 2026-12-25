using Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

[Collection("EveryInput")]
public sealed class InverseTrigonometricTests(ITestOutputHelper output)
{
    [Fact]
    public void AsinHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathAsinf.Asin,
            (0.0f, 0.0f),
            (-0.0f, -0.0f),
            (2.0f, float.NaN),
            (-2.0f, float.NaN),
            (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.NaN),
            (float.NaN, float.NaN));

    [Fact]
    public void AsinIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathAsinf.Asin, Math.Asin);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void AsinIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathAsinf.Asin, Math.Asin);

    [Fact]
    public void AcosHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathAcosf.Acos,
            (1.0f, 0.0f),
            (2.0f, float.NaN),
            (-2.0f, float.NaN),
            (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.NaN),
            (float.NaN, float.NaN));

    [Fact]
    public void AcosIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathAcosf.Acos, Math.Acos);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void AcosIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathAcosf.Acos, Math.Acos);

    [Fact]
    public void AtanHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathAtanf.Atan,
            (0.0f, 0.0f),
            (-0.0f, -0.0f),
            (float.NegativeInfinity, -float.Pi / 2),
            (float.PositiveInfinity, float.Pi / 2),
            (float.NaN, float.NaN));

    [Fact]
    public void AtanIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathAtanf.Atan, Math.Atan);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void AtanIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathAtanf.Atan, Math.Atan);
}
