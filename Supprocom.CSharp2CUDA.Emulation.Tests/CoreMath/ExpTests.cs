using Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

[Collection("EveryInput")]
public sealed class ExpTests(ITestOutputHelper output)
{
    // .NET's double exponential is within a few ulp (2^-52) of the exact value.
    private const double Margin = 1.0 / (1L << 45);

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
    public void ExpIsCorrectlyRoundedAtEdges() =>
        Rounding.AssertAtEdges(CoreMathExpf.Exp, Math.Exp, Margin, 0x42b17217, 0x42cff1b4, 0x3793813e, 0x42c4f1a0);

    [Fact]
    [Trait("Category", "EveryInput")]
    public void ExpIsCorrectlyRoundedOnEveryInput() =>
        Rounding.AssertEveryInput(output, CoreMathExpf.Exp, Math.Exp, Margin);
}
