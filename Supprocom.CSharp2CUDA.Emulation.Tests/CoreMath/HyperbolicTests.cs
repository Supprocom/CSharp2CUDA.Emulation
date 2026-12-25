using Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

[Collection("EveryInput")]
public sealed class HyperbolicTests(ITestOutputHelper output)
{
    [Fact]
    public void SinhHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathSinhf.Sinh,
            (0.0f, 0.0f),
            (-0.0f, -0.0f),
            (float.NegativeInfinity, float.NegativeInfinity),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN));

    [Fact]
    public void SinhIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathSinhf.Sinh, Math.Sinh);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void SinhIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathSinhf.Sinh, Math.Sinh);

    [Fact]
    public void CoshHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathCoshf.Cosh,
            (0.0f, 1.0f),
            (-0.0f, 1.0f),
            (float.NegativeInfinity, float.PositiveInfinity),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN));

    [Fact]
    public void CoshIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathCoshf.Cosh, Math.Cosh);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void CoshIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathCoshf.Cosh, Math.Cosh);

    [Fact]
    public void TanhHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathTanhf.Tanh,
            (0.0f, 0.0f),
            (-0.0f, -0.0f),
            (float.NegativeInfinity, -1.0f),
            (float.PositiveInfinity, 1.0f),
            (float.NaN, float.NaN));

    [Fact]
    public void TanhIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathTanhf.Tanh, Math.Tanh);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void TanhIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathTanhf.Tanh, Math.Tanh);

    [Fact]
    public void AsinhHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathAsinhf.Asinh,
            (0.0f, 0.0f),
            (-0.0f, -0.0f),
            (float.NegativeInfinity, float.NegativeInfinity),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN));

    [Fact]
    public void AsinhIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathAsinhf.Asinh, Math.Asinh);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void AsinhIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathAsinhf.Asinh, Math.Asinh);

    [Fact]
    public void AcoshHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathAcoshf.Acosh,
            (1.0f, 0.0f),
            (0.5f, float.NaN),
            (-1.0f, float.NaN),
            (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.PositiveInfinity),
            (float.NaN, float.NaN));

    [Fact]
    public void AcoshIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathAcoshf.Acosh, Math.Acosh);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void AcoshIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathAcoshf.Acosh, Math.Acosh);

    [Fact]
    public void AtanhHasTheDocumentedSpecialValues() =>
        Rounding.AssertValues(
            CoreMathAtanhf.Atanh,
            (0.0f, 0.0f),
            (-0.0f, -0.0f),
            (1.0f, float.PositiveInfinity),
            (-1.0f, float.NegativeInfinity),
            (2.0f, float.NaN),
            (-2.0f, float.NaN),
            (float.PositiveInfinity, float.NaN),
            (float.NaN, float.NaN));

    [Fact]
    public void AtanhIsCorrectlyRoundedAtEdges() => Rounding.AssertAtEdges(CoreMathAtanhf.Atanh, Math.Atanh);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void AtanhIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathAtanhf.Atanh, Math.Atanh);
}
