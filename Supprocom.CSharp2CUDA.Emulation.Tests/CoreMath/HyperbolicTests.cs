using Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;
using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

public sealed class HyperbolicTests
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
    public void SinhIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathSinhf.Sinh, Math.Sinh, "SinhHardCases.txt");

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
    public void CoshIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathCoshf.Cosh, Math.Cosh, "CoshHardCases.txt");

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
    public void TanhIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathTanhf.Tanh, Math.Tanh, "TanhHardCases.txt");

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
    public void AsinhIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathAsinhf.Asinh, Math.Asinh, "AsinhHardCases.txt");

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
    public void AcoshIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathAcoshf.Acosh, Math.Acosh, "AcoshHardCases.txt");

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
    public void AtanhIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathAtanhf.Atanh, Math.Atanh, "AtanhHardCases.txt");
}
