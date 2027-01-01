using System.Numerics;
using Supprocom.CSharp2CUDA.Functions.CoreMath.Double;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.Tests.CoreMath.SecondPassReference;

namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

// The error bounds of pow's second pass against series in BigInteger fixed point: 2^-104 for the logarithm,
// 2^-102 for e^(y log x), which TryRound takes to be below 2^-100.
public sealed class SecondPassPowTests
{
    private const int LogarithmBits = 104, PowBits = 102, Samples = 2000;
    private const ulong Seed = 0x5ec0_0d9a_0000_0909UL;
    private const double Lowest = -745.133, Highest = 709.782;

    [Fact]
    public void LogStaysWithinItsBound()
    {
        var wrong = new List<double>();
        foreach (var (x, _) in Arguments())
        {
            if (!Close(SecondPass.Log(Dint64.FromDouble(x)), NaturalLogarithm(x), -Precision, LogarithmBits))
                wrong.Add(x);
        }

        Assert.Empty(wrong);
    }

    [Fact]
    public void PowStaysWithinItsBound()
    {
        var wrong = new List<(double, double)>();
        foreach (var (x, y) in Arguments())
        {
            var (value, exponent) = Exponential(Fixed(y) * NaturalLogarithm(x) / One);
            var logarithm = SecondPass.Log(Dint64.FromDouble(x));
            var result = SecondPass.Exp(Dint64.Multiply(Dint64.FromDouble(y), logarithm));
            if (!Close(result, value, exponent - Precision, PowBits))
                wrong.Add((x, y));
        }

        Assert.Empty(wrong);
    }

    // Exactly between two doubles, which only the third pass can round: odd powers of 54 bits, and 2^-1075.
    [Theory]
    [InlineData(3.0, 34.0, 16677181699666569L)]
    [InlineData(-5.0, 23.0, -11920928955078125L)]
    [InlineData(5.0, 23.0, 11920928955078125L)]
    [InlineData(7.0, 19.0, 11398895185373143L)]
    [InlineData(9.0, 17.0, 16677181699666569L)]
    [InlineData(81.0, 8.5, 16677181699666569L)]
    public void PowRoundsAnExactPowerToEven(double x, double y, long exact) =>
        Assert.Equal((double)exact, CoreMathPow.Pow(x, y));

    [Theory]
    [InlineData(2.0, -1075.0, 0.0)]
    [InlineData(-2.0, -1075.0, -0.0)]
    [InlineData(4.0, -537.5, 0.0)]
    [InlineData(0.5, 1075.0, 0.0)]
    [InlineData(2.0, -1074.0, double.Epsilon)]
    [InlineData(1.0000000000000002, 1e308, double.PositiveInfinity)]
    [InlineData(0.9999999999999999, 1e308, 0.0)]
    [InlineData(-1.0000000000000002, 1e308, double.PositiveInfinity)]
    [InlineData(-1.0, 1e308, 1.0)]
    [InlineData(2.0, 5e-324, 1.0)]
    public void PowGivesResultsAtTheEndsOfTheRange(double x, double y, double expected) =>
        Assert.Equal(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(CoreMathPow.Pow(x, y)));

    // x next to 1 with large y, x at the border of the logarithm's series and any x, each with y such that y log x
    // lies in the range of finite nonzero results.
    private static List<(double X, double Y)> Arguments()
    {
        var border = Math.ScaleB(1, -6);
        double[] bases =
        [
            Math.BitIncrement(1.0), Math.BitDecrement(1.0), 1 + Math.ScaleB(1, -30), 1 - Math.ScaleB(1, -30),
            Math.BitDecrement(1 + border), 1 + border, Math.BitDecrement(1 - border), 1 - border,
            Math.BitIncrement(1 - border), 0.75, Math.BitDecrement(1.5), 1.5, 0.5, 2.0, 3.0, 10.0,
            double.Epsilon, 2.2250738585072014e-308, double.MaxValue,
        ];
        var result = new List<(double, double)> { (0.9843906754962541, 47205.81697360361) };
        foreach (var x in bases)
        {
            foreach (var target in (double[])[Lowest, -708.4, -1.0, 1.0, Highest])
                result.Add((x, target / Math.Log(x)));
        }

        var state = Seed;
        for (var i = 0; i < Samples; i++)
        {
            var random = Next(ref state);
            var other = Next(ref state);
            var x = (i % 4) switch
            {
                0 => 1 + ((random & 1) == 0 ? 1 : -1) * Math.ScaleB(1 + (double)(random >> 44), -52),
                1 => 1 + CoreMathTestData.Magnitude(random, other, -7, -5),
                2 => 1 + CoreMathTestData.Magnitude(random, other, -45, -1),
                _ => Math.Abs(CoreMathTestData.Magnitude(random, other, -1073, 1023)),
            };
            if (x != 1)
                result.Add((x, CoreMathTestData.Uniform(Next(ref state), Lowest, Highest) / Math.Log(x)));
        }

        return result;
    }

    // ln x = e ln 2 + 2 artanh((m - d) / (m + d)) for x = mantissa * 2^scale, d the power of two with m/d in
    // [0.75, 1.5).
    private static BigInteger NaturalLogarithm(double x)
    {
        var bits = BitConverter.DoubleToInt64Bits(x);
        var exponent = (int)(bits >> 52);
        var mantissa = new BigInteger((bits & 0xfffffffffffff) | (exponent == 0 ? 0 : 1L << 52));
        var top = (int)mantissa.GetBitLength() - 1;
        if (2 * mantissa >= 3 * (BigInteger.One << top))
            top++;
        var unit = BigInteger.One << top;
        var power = (mantissa - unit) * One / (mantissa + unit);
        var square = power * power / One;
        var sum = BigInteger.Zero;
        for (var n = 1; !power.IsZero; n += 2)
        {
            sum += power / n;
            power = power * square / One;
        }

        return (2 * sum) + ((top + Math.Max(exponent, 1) - 1075) * Ln2);
    }
}
