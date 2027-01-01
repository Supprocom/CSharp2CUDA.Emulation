using System.Numerics;
using Supprocom.CSharp2CUDA.Functions.CoreMath.Double;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.Tests.CoreMath.SecondPassReference;

namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

// The error bound of the second pass of asin, acos, atan and atan2, 2^-104, against BigInteger series.
public sealed class SecondPassArcTests
{
    private const int ErrorBits = 104, Samples = 2000;
    private const ulong Seed = 0x5ec0_0d9a_a5c7_a411UL;

    private static readonly BigInteger UnitsOfOne = Units(1.0);

    [Fact]
    public void AsinStaysWithinItsBound()
    {
        var wrong = new List<double>();
        foreach (var x in BelowOne())
        {
            var (value, scale) = Angle(Units(x), OtherLeg(x));
            if (!Close(SecondPass.Asin(Dint64.FromDouble(x)), x < 0 ? -value : value, scale, ErrorBits))
                wrong.Add(x);
        }

        Assert.Empty(wrong);
    }

    [Fact]
    public void AcosStaysWithinItsBound()
    {
        var wrong = new List<double>();
        foreach (var x in BelowOne())
        {
            var (value, scale) = Angle(OtherLeg(x), Units(x));
            if (x < 0)
                (value, scale) = FromPi(value, scale);
            if (!Close(SecondPass.Acos(Dint64.FromDouble(x)), value, scale, ErrorBits))
                wrong.Add(x);
        }

        Assert.Empty(wrong);
    }

    [Fact]
    public void AtanStaysWithinItsBound()
    {
        var wrong = new List<double>();
        foreach (var x in Finite())
        {
            var (value, scale) = Angle(Units(x), UnitsOfOne);
            if (!Close(SecondPass.Atan(Dint64.FromDouble(x)), x < 0 ? -value : value, scale, ErrorBits))
                wrong.Add(x);
        }

        Assert.Empty(wrong);
    }

    [Fact]
    public void Atan2StaysWithinItsBound()
    {
        var wrong = new List<(double, double)>();
        foreach (var (y, x) in Pairs())
        {
            var (value, scale) = Angle(Units(y), Units(x));
            if (x < 0)
                (value, scale) = FromPi(value, scale);
            var result = SecondPass.QuadrantAtan2(Dint64.FromDouble(y), Dint64.FromDouble(x));
            if (!Close(result, y < 0 ? -value : value, scale, ErrorBits))
                wrong.Add((y, x));
        }

        Assert.Empty(wrong);
    }

    // y/x is half-way between two subnormal numbers and the arctangent just below it: only the third pass sees that.
    [Fact]
    public void Atan2RoundsDownFromASubnormalTie()
    {
        var unit = double.Epsilon;
        Assert.Equal(BitConverter.DoubleToInt64Bits(unit), BitConverter.DoubleToInt64Bits(CoreMathAtan2.Atan2(3 * unit, 2.0)));
        Assert.Equal(BitConverter.DoubleToInt64Bits(-unit), BitConverter.DoubleToInt64Bits(CoreMathAtan2.Atan2(-3 * unit, 2.0)));
    }

    // sqrt(1 - x^2) in units of 2^-1074, less than one unit too small.
    private static BigInteger OtherLeg(double x) => SquareRoot((UnitsOfOne - Units(x)) * (UnitsOfOne + Units(x)));

    private static (BigInteger Value, int Scale) FromPi(BigInteger value, int scale) =>
        (Pi - (value >> (-Precision - scale)), -Precision);

    // Arguments of asin and acos: 0 < |x| < 1.
    private static List<double> BelowOne()
    {
        var result = new List<double>();
        foreach (var edge in (double[])
            [double.Epsilon * 2, 2.2250738585072014e-308, Math.ScaleB(1, -300), Math.ScaleB(1, -75), Math.ScaleB(1, -54),
             Math.ScaleB(1, -30), Math.ScaleB(1, -26), Math.ScaleB(1, -15), 0.5, Math.Sqrt(0.5), Math.BitDecrement(Math.BitDecrement(1.0))])
        {
            foreach (var x in (double[])[Math.BitDecrement(edge), edge, Math.BitIncrement(edge)])
            {
                result.Add(x);
                result.Add(-x);
            }
        }

        var state = Seed;
        for (var i = 0; i < Samples; i++)
        {
            var random = Next(ref state);
            result.Add(i % 2 == 0
                ? CoreMathTestData.Uniform(random, -1, 1)
                : CoreMathTestData.Magnitude(random, Next(ref state), -1074, 0));
        }

        return result;
    }

    // Arguments of atan: finite and not zero.
    private static List<double> Finite()
    {
        var result = new List<double>();
        foreach (var edge in (double[])
            [double.Epsilon * 2, 2.2250738585072014e-308, Math.ScaleB(1, -30), Math.ScaleB(1, -27), 1.0, Math.ScaleB(1, 54), double.MaxValue])
        {
            foreach (var x in (double[])[Math.BitDecrement(edge), edge, Math.BitIncrement(edge)])
            {
                if (double.IsFinite(x))
                {
                    result.Add(x);
                    result.Add(-x);
                }
            }
        }

        var state = Seed;
        for (var i = 0; i < Samples; i++)
        {
            var random = Next(ref state);
            result.Add(i % 2 == 0
                ? CoreMathTestData.Uniform(random, -100, 100)
                : CoreMathTestData.Magnitude(random, Next(ref state), -60, 60));
        }

        return result;
    }

    // Arguments of atan2, y first: finite and not zero.
    private static List<(double, double)> Pairs()
    {
        double[] edges =
        [
            double.Epsilon, 2.2250738585072014e-308, Math.BitDecrement(Math.ScaleB(1, -30)), Math.ScaleB(1, -30),
            Math.BitIncrement(Math.ScaleB(1, -30)), 1.0, Math.BitIncrement(1.0), Math.ScaleB(1, 53), double.MaxValue,
        ];
        var result = new List<(double, double)>();
        foreach (var y in edges)
        {
            foreach (var x in edges)
            {
                result.Add((y, x));
                result.Add((-y, x));
                result.Add((y, -x));
                result.Add((-y, -x));
            }
        }

        // Half with any exponents, half with exponents near each other.
        var state = Seed;
        for (var i = 0; i < Samples; i++)
        {
            var (low, high) = i % 2 == 0 ? (-1074, 1024) : (-8, 8);
            var y = CoreMathTestData.Magnitude(Next(ref state), Next(ref state), low, high);
            var x = CoreMathTestData.Magnitude(Next(ref state), Next(ref state), low, high);
            result.Add((y, x));
        }

        return result;
    }
}
