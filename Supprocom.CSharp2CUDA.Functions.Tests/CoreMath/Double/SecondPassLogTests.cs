using Supprocom.CSharp2CUDA.Functions.CoreMath.Double;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.Tests.CoreMath.SecondPassReference;

namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

// The error bound, 2^-104, of the logarithms of the second pass.
public sealed class SecondPassLogTests
{
    private const int ErrorBits = 104, Samples = 2000;
    private const ulong Seed = 0x106_0d9a_55ba_11adUL;

    // x = 1 is left out: the first pass returns its logarithm.
    [Fact]
    public void LogLog2AndLog10StayWithinTheirBound()
    {
        var wrong = new List<string>();
        foreach (var x in Arguments())
        {
            var argument = Dint64.FromDouble(x);
            var expected = Logarithm(x);
            if (!Close(SecondPass.Log(argument), expected, -Precision, ErrorBits))
                wrong.Add($"log {x:R}");
            if (!Close(SecondPass.Log2(argument), expected * One / Ln2, -Precision, ErrorBits))
                wrong.Add($"log2 {x:R}");
            if (!Close(SecondPass.Log10(argument), expected * One / Ln10, -Precision, ErrorBits))
                wrong.Add($"log10 {x:R}");
        }

        Assert.Empty(wrong);
    }

    [Fact]
    public void Log1PStaysWithinItsBound()
    {
        var wrong = new List<double>();
        foreach (var x in ArgumentsAboveMinusOne())
        {
            if (!Close(SecondPass.Log1P(Dint64.FromDouble(x)), LogarithmOfOnePlus(x), -Precision, ErrorBits))
                wrong.Add(x);
        }

        Assert.Empty(wrong);
    }

    // The ends of the range, subnormal numbers, the ends of the series' interval and of the halving, the neighbours
    // of 1, and pseudo-random ones: half over all positive doubles, half next to 1.
    private static List<double> Arguments()
    {
        double[] edges =
        [
            double.Epsilon * 2, 2.2250738585072014e-308, double.MaxValue / 2,
            1.0, 1 - Math.ScaleB(1, -6), 1 + Math.ScaleB(1, -6), 1 - Math.ScaleB(1, -9), 1 + Math.ScaleB(1, -9),
            0.5, 0.75, 1.5, Math.Sqrt(2), 2.0, 10.0, 1e22, Math.E,
        ];
        var result = WithNeighbours(edges);
        result.RemoveAll(x => x == 1.0);
        var state = Seed;
        for (var i = 0; i < Samples; i++)
        {
            var random = Next(ref state);
            result.Add(i % 2 == 0
                ? BitConverter.UInt64BitsToDouble(1 + (random % 0x7fef_ffff_ffff_ffffUL))
                : 1 + CoreMathTestData.Magnitude(random, Next(ref state), -52, -1));
        }

        result.RemoveAll(x => x == 1.0);
        return result;
    }

    // Next to -1, tiny ones, the end of the series' interval, large ones where 1 + x is no double or no 128 bits,
    // and pseudo-random ones: half in (-1, 1) over the binary exponents, half large.
    private static List<double> ArgumentsAboveMinusOne()
    {
        double[] edges =
        [
            Math.BitIncrement(Math.BitIncrement(-1.0)), -0.5, -0.25, 0.25, 1.0, 3.0,
            Math.ScaleB(1, -6), -Math.ScaleB(1, -6), Math.ScaleB(1, -53), -Math.ScaleB(1, -53),
            Math.ScaleB(1, -80), -Math.ScaleB(1, -80),
            Math.ScaleB(1, 53), Math.ScaleB(1, 75), Math.ScaleB(1, 126), Math.ScaleB(1, 127), Math.ScaleB(1, 128),
            Math.ScaleB(1, 129), Math.ScaleB(1, 600), double.MaxValue / 2,
        ];
        var result = WithNeighbours(edges);
        var state = Seed;
        for (var i = 0; i < Samples; i++)
        {
            var random = Next(ref state);
            result.Add(i % 2 == 0
                ? CoreMathTestData.Magnitude(random, Next(ref state), -60, 0)
                : Math.Abs(CoreMathTestData.Magnitude(random, Next(ref state), 0, 1023)));
        }

        return result;
    }

    private static List<double> WithNeighbours(double[] edges)
    {
        var result = new List<double>();
        foreach (var edge in edges)
            result.AddRange([Math.BitDecrement(edge), edge, Math.BitIncrement(edge)]);
        return result;
    }
}
