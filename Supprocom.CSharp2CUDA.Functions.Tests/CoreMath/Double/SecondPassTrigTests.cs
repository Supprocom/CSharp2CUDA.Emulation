using Supprocom.CSharp2CUDA.Functions.CoreMath.Double;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.Tests.CoreMath.SecondPassReference;

namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

// The error bound of the second pass of the trigonometric functions, 2^-104, against series in BigInteger fixed
// point.
public sealed class SecondPassTrigTests
{
    private const int ErrorBits = 104, Samples = 2000;
    private const ulong Seed = 0x7a16_5ec0_9d0a_11adUL;

    [Fact]
    public void SinCosStaysWithinItsBound()
    {
        var wrong = new List<double>();
        var quarterPi = Math.PI / 4;
        var state = Seed;
        List<double> arguments = [Math.ScaleB(1, -200), Math.ScaleB(1, -27), Math.BitDecrement(quarterPi), quarterPi];
        for (var i = 0; i < Samples; i++)
        {
            var random = Next(ref state);
            arguments.Add(i % 2 == 0
                ? CoreMathTestData.Uniform(random, 0, quarterPi)
                : Math.Abs(CoreMathTestData.Magnitude(random, Next(ref state), -60, -1)));
        }

        foreach (var x in arguments)
        {
            var (sine, cosine) = SecondPass.SinCos(Dint64.FromDouble(x));
            var expected = SineAndCosine(Fixed(x));
            if (!Close(sine, expected.Sine, -Precision, ErrorBits)
                || !Close(cosine, expected.Cosine, -Precision, ErrorBits))
            {
                wrong.Add(x);
            }
        }

        Assert.Empty(wrong);
    }

    // sin, cos and tan, with the reduction modulo pi/2.
    [Fact]
    public void FunctionsOfRadiansStayWithinTheirBound()
    {
        var wrong = new List<double>();
        foreach (var x in Radians())
        {
            var (sine, cosine) = SecondPass.SinCosOfRadians(x);
            var expected = SineAndCosineOfRadians(x);
            if (!Close(sine, expected.Sine, -Precision, ErrorBits)
                || !Close(cosine, expected.Cosine, -Precision, ErrorBits)
                || !Close(SecondPass.Tan(x), expected.Sine * One / expected.Cosine, -Precision, ErrorBits))
            {
                wrong.Add(x);
            }
        }

        Assert.Empty(wrong);
    }

    // sinpi and cospi; their zeros, at multiples of 1/2, are early exits.
    [Fact]
    public void FunctionsOfHalfTurnsStayWithinTheirBound()
    {
        var wrong = new List<double>();
        foreach (var x in HalfTurns())
        {
            var (sine, cosine) = SecondPass.SinCosOfHalfTurns(x);
            var expected = SineAndCosineOfHalfTurns(x);
            if ((!expected.Sine.IsZero && !Close(sine, expected.Sine, -Precision, ErrorBits))
                || (!expected.Cosine.IsZero && !Close(cosine, expected.Cosine, -Precision, ErrorBits)))
            {
                wrong.Add(x);
            }
        }

        Assert.Empty(wrong);
    }

    // Tiny arguments, the multiples of pi/4 where the reduction changes, the double next to a multiple of pi/2
    // that is closest to it, and the largest ones.
    private static List<double> Radians()
    {
        var result = Around(
        [
            Math.ScaleB(1, -200), Math.ScaleB(1, -80), Math.ScaleB(1, -27), Math.ScaleB(1, -26), Math.ScaleB(1, -16),
            Math.PI / 4, Math.PI / 2, 3 * Math.PI / 4, Math.PI, 3 * Math.PI / 2, 2 * Math.PI, 100.5 * Math.PI,
            Math.ScaleB(1, 31), Math.ScaleB(1, 63), Math.ScaleB(1, 64), 1e22, Math.ScaleB(6381956970095103, 797),
            Math.BitDecrement(double.MaxValue),
        ]);
        var state = Seed;
        for (var i = 0; i < Samples; i++)
        {
            var random = Next(ref state);
            result.Add(i % 2 == 0
                ? CoreMathTestData.Uniform(random, -100, 100)
                : CoreMathTestData.Magnitude(random, Next(ref state), -60, 1024));
        }

        return result;
    }

    private static List<double> HalfTurns()
    {
        var result = Around(
        [
            Math.ScaleB(1, -200), Math.ScaleB(1, -54), Math.ScaleB(1, -12), 0.03515625, 0.25, 0.5, 0.75, 1.0, 1.25,
            1.5, 2.0, Math.ScaleB(1, 40) + 0.25, Math.ScaleB(1, 51) + 0.5,
        ]);
        var state = Seed;
        for (var i = 0; i < Samples; i++)
        {
            var random = Next(ref state);
            result.Add(i % 2 == 0
                ? CoreMathTestData.Uniform(random, -4, 4)
                : CoreMathTestData.Magnitude(random, Next(ref state), -60, 40));
        }

        return result;
    }

    // Each edge with its neighbours, and their negatives.
    private static List<double> Around(double[] edges)
    {
        var result = new List<double>();
        foreach (var edge in edges)
        {
            foreach (var x in (double[])[Math.BitDecrement(edge), edge, Math.BitIncrement(edge)])
            {
                result.Add(x);
                result.Add(-x);
            }
        }

        return result;
    }
}
