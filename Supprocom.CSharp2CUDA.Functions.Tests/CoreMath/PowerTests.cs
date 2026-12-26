using System.Globalization;
using Supprocom.CSharp2CUDA.Functions.CoreMath.Single;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

/// <summary>The functions of two arguments: the documented special values and CORE-MATH's hard cases.</summary>
public sealed class PowerTests
{
    private const float Inf = float.PositiveInfinity;
    private const float NaN = float.NaN;
    private const float Pi = float.Pi;

    [Fact]
    public void PowHasTheDocumentedSpecialValues() =>
        AssertValues(
            CoreMathPowf.Pow,
            (0.0f, -3.0f, Inf), (-0.0f, -3.0f, -Inf),
            (0.0f, -2.0f, Inf), (-0.0f, -2.5f, Inf),
            (0.0f, 3.0f, 0.0f), (-0.0f, 3.0f, -0.0f),
            (0.0f, 2.0f, 0.0f), (-0.0f, 2.5f, 0.0f),
            (-1.0f, Inf, 1.0f), (-1.0f, -Inf, 1.0f),
            (1.0f, 2.5f, 1.0f), (1.0f, NaN, 1.0f), (1.0f, -Inf, 1.0f),
            (2.5f, 0.0f, 1.0f), (NaN, 0.0f, 1.0f), (NaN, -0.0f, 1.0f), (-Inf, 0.0f, 1.0f),
            (-2.0f, 0.5f, NaN), (-0.5f, -1.5f, NaN),
            (0.5f, -Inf, Inf), (-0.5f, -Inf, Inf), (2.0f, -Inf, 0.0f), (-2.0f, -Inf, 0.0f),
            (0.5f, Inf, 0.0f), (-0.5f, Inf, 0.0f), (2.0f, Inf, Inf), (-2.0f, Inf, Inf),
            (-Inf, -3.0f, -0.0f), (-Inf, -2.0f, 0.0f), (-Inf, -2.5f, 0.0f),
            (-Inf, 3.0f, -Inf), (-Inf, 2.0f, Inf), (-Inf, 2.5f, Inf),
            (Inf, -2.0f, 0.0f), (Inf, 2.0f, Inf),
            (NaN, 2.0f, NaN), (2.0f, NaN, NaN), (NaN, NaN, NaN), (-1.0f, NaN, NaN),
            (BitConverter.Int32BitsToSingle(0x7F800001), 0.0f, 1.0f), (1.0f, BitConverter.Int32BitsToSingle(0x7F800001), 1.0f));

    [Fact]
    public void PowGivesExactResultsWhereTheyExist() =>
        AssertValues(
            CoreMathPowf.Pow,
            (2.0f, 10.0f, 1024.0f), (-3.0f, 3.0f, -27.0f), (-3.0f, 2.0f, 9.0f), (4.0f, 0.5f, 2.0f), (81.0f, 0.25f, 3.0f),
            (2.0f, -149.0f, float.Epsilon), (2.0f, -150.0f, 0.0f), (-2.0f, -151.0f, -0.0f), (2.0f, 128.0f, Inf), (-2.0f, 129.0f, -Inf),
            (5.0f, 1.0f, 5.0f), (16.0f, -0.25f, 0.5f));

    [Fact]
    public void Atan2HasTheDocumentedSpecialValues() =>
        AssertValues(
            CoreMathAtan2f.Atan2,
            (0.0f, -0.0f, Pi), (-0.0f, -0.0f, -Pi), (0.0f, 0.0f, 0.0f), (-0.0f, 0.0f, -0.0f),
            (0.0f, -2.0f, Pi), (-0.0f, -2.0f, -Pi), (0.0f, 2.0f, 0.0f), (-0.0f, 2.0f, -0.0f),
            (-2.0f, 0.0f, -Pi / 2), (-2.0f, -0.0f, -Pi / 2), (2.0f, 0.0f, Pi / 2), (2.0f, -0.0f, Pi / 2),
            (2.0f, -Inf, Pi), (-2.0f, -Inf, -Pi), (2.0f, Inf, 0.0f), (-2.0f, Inf, -0.0f),
            (Inf, 2.0f, Pi / 2), (-Inf, -2.0f, -Pi / 2),
            (Inf, -Inf, 3 * Pi / 4), (-Inf, -Inf, -3 * Pi / 4), (Inf, Inf, Pi / 4), (-Inf, Inf, -Pi / 4),
            (NaN, 1.0f, NaN), (1.0f, NaN, NaN), (NaN, Inf, NaN), (Inf, NaN, NaN));

    [Fact]
    public void HypotHasTheDocumentedSpecialValues() =>
        AssertValues(
            CoreMathHypotf.Hypot,
            (3.0f, 4.0f, 5.0f), (4.0f, 3.0f, 5.0f), (3.0f, -4.0f, 5.0f), (-3.0f, 4.0f, 5.0f),
            (-2.5f, 0.0f, 2.5f), (-2.5f, -0.0f, 2.5f), (-0.0f, -0.0f, 0.0f),
            (Inf, NaN, Inf), (-Inf, NaN, Inf), (NaN, -Inf, Inf), (Inf, 1.0f, Inf),
            (NaN, 1.0f, NaN), (1.0f, NaN, NaN), (NaN, NaN, NaN),
            (BitConverter.Int32BitsToSingle(0x7F800001), Inf, Inf),
            (float.MaxValue, float.MaxValue, Inf), (float.Epsilon, 0.0f, float.Epsilon));

    [Theory]
    [InlineData("PowHardCases.txt")]
    public void PowIsCorrectlyRoundedOnHardCases(string file) => AssertFile(CoreMathPowf.Pow, file);

    [Theory]
    [InlineData("Atan2HardCases.txt")]
    public void Atan2IsCorrectlyRoundedOnHardCases(string file) => AssertFile(CoreMathAtan2f.Atan2, file);

    [Theory]
    [InlineData("HypotHardCases.txt")]
    public void HypotIsCorrectlyRoundedOnHardCases(string file) => AssertFile(CoreMathHypotf.Hypot, file);

    private static void AssertValues(Func<float, float, float> ported, params (float First, float Second, float Expected)[] cases)
    {
        foreach (var (first, second, expected) in cases)
        {
            var actual = ported(first, second);
            Assert.True(Rounding.Same(expected, actual), $"inputs {first:R}, {second:R}: got {actual:R}, expected {expected:R}");
        }
    }

    private static void AssertFile(Func<float, float, float> ported, string file)
    {
        var cases = File.ReadLines(Path.Combine(AppContext.BaseDirectory, "CoreMath", file))
            .Where(line => !line.StartsWith('#'))
            .Select(line => line.Split(' ').Select(number => float.Parse(number, CultureInfo.InvariantCulture)).ToArray())
            .Select(numbers => (numbers[0], numbers[1], numbers[2]))
            .ToArray();
        Assert.Equal(2000, cases.Length);
        AssertValues(ported, cases);
    }
}
