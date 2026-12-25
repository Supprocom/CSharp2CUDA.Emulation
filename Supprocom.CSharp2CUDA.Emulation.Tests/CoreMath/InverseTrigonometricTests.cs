using Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;
using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

public sealed class InverseTrigonometricTests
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
    public void AsinIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathAsinf.Asin, Math.Asin, "AsinHardCases.txt");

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
    public void AcosIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathAcosf.Acos, Math.Acos, "AcosHardCases.txt");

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
    public void AtanIsCorrectlyRoundedOnHardCasesAndASample() =>
        Rounding.AssertPort(CoreMathAtanf.Atan, Math.Atan, "AtanHardCases.txt");
}
