using System.Numerics;
using Supprocom.CSharp2CUDA.Functions.CoreMath.Double;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.Tests.CoreMath.SecondPassReference;

namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

// The error bound 2^-104 of the composite formulas of sinh, cosh, tanh, asinh, acosh and atanh, and of the log1p and
// square root they use, against BigInteger series that share nothing with them. Exp and expm1: SecondPassTests.
public sealed class SecondPassHyperbolicTests
{
    private const int ErrorBits = 104, Samples = 2000;
    private const ulong Seed = 0x4779_b01c_2b5f_13a7UL;

    // Below this, sinh, tanh, their inverses and log1p are x, and cosh is 1, far within the bound.
    private static readonly double Tiny = Math.ScaleB(1, -150);

    [Fact]
    public void SinhStaysWithinItsBound() =>
        Check(static x => SecondPass.Sinh(x), Sinh, Arguments(0, 710.4758600739439, 710.4758600739439, -60, 9));

    [Fact]
    public void CoshStaysWithinItsBound()
    {
        var wrong = new List<double>();
        foreach (var x in Arguments(0, 710.4758600739439, 710.4758600739439, -60, 9))
        {
            var expected = x < Tiny ? One : Cosh(Fixed(x));
            if (!Close(SecondPass.Cosh(Dint64.FromDouble(x)), expected, -Precision, ErrorBits))
                wrong.Add(x);
        }

        Assert.Empty(wrong);
    }

    [Fact]
    public void TanhStaysWithinItsBound() =>
        Check(static x => SecondPass.Tanh(x), Tanh, Arguments(0, 40, 19.07, -60, 5));

    [Fact]
    public void AsinhStaysWithinItsBound() =>
        Check(static x => SecondPass.Asinh(x), Asinh, Arguments(0, double.MaxValue, 1000, -60, 1024));

    [Fact]
    public void AcoshStaysWithinItsBound()
    {
        var arguments = Arguments(1, double.MaxValue, 1000, 0, 1024);

        // Next to 1, spread over the binary exponents of x - 1.
        var state = Seed;
        for (var i = 0; i < Samples / 4; i++)
        {
            var random = Next(ref state);
            var x = 1 + Math.Abs(CoreMathTestData.Magnitude(random, Next(ref state), -52, 0));
            arguments.Add(x);
        }

        Check(static x => SecondPass.Acosh(x), Acosh, arguments);
    }

    [Fact]
    public void AtanhStaysWithinItsBound() =>
        Check(static x => SecondPass.Atanh(x), Atanh, Arguments(0, Math.BitDecrement(1.0), 1, -60, 0));

    [Fact]
    public void Log1POfAPositiveArgumentStaysWithinItsBound() =>
        Check(static x => SecondPass.Log1P(x), static y => Logarithm(One + y),
            Arguments(0, double.MaxValue, 4, -60, 1024));

    [Fact]
    public void SqrtStaysWithinItsBound()
    {
        var wrong = new List<double>();
        foreach (var x in Arguments(0, double.MaxValue, 4, -1074, 1024))
        {
            var (mantissa, exponent) = Split(x);
            if ((exponent & 1) != 0)
            {
                mantissa <<= 1;
                exponent--;
            }

            var expected = SquareRoot(mantissa << (2 * Precision));
            if (!Close(SecondPass.Sqrt(Dint64.FromDouble(x)), expected, (exponent / 2) - Precision, ErrorBits))
                wrong.Add(x);
        }

        Assert.Empty(wrong);
    }

    // x = mantissa * 2^exponent, for x > 0.
    private static (BigInteger Mantissa, int Exponent) Split(double x)
    {
        var bits = BitConverter.DoubleToInt64Bits(x);
        var field = (int)(bits >> 52);
        var mantissa = (bits & 0xfffffffffffff) | (field == 0 ? 0 : 1L << 52);
        return (mantissa, Math.Max(field, 1) - 1075);
    }

    private static void Check(Func<Dint64, Dint64> kernel, Func<BigInteger, BigInteger> reference, List<double> arguments)
    {
        var wrong = new List<double>();
        foreach (var x in arguments)
        {
            var result = kernel(Dint64.FromDouble(x));
            var (mantissa, exponent) = Split(x);
            var close = x < Tiny
                ? Close(result, mantissa, exponent, ErrorBits)
                : Close(result, reference(Fixed(x)), -Precision, ErrorBits);
            if (!close)
                wrong.Add(x);
        }

        Assert.Empty(wrong);
    }

    // The ends of the range, the points where a formula changes and tiny arguments, each with its neighbours, and
    // pseudo-random ones: half over [low, span], half over the binary exponents. All in (low, high].
    private static List<double> Arguments(double low, double high, double span, int lowExponent, int highExponent)
    {
        var ln2 = Math.Log(2.0);
        double[] edges =
        [
            low, high, span, double.Epsilon, 2.2250738585072014e-308, Tiny, Math.ScaleB(1, -80), Math.ScaleB(1, -53),
            Math.ScaleB(1, -30), Math.ScaleB(1, -26), Math.ScaleB(1, -6), ln2 / 4, ln2 / 2, 0.105, 0.125, 0.25, 0.5,
            1.0, 1 + Math.ScaleB(1, -6), 1.12, 1.5, 2.0, 3.68, 5.0, 19.06, 36.736801, 111.75, Math.ScaleB(1, 26),
            Math.ScaleB(1, 52), Math.ScaleB(1, 53), Math.ScaleB(1, 127), Math.ScaleB(1, 128), Math.ScaleB(1, 129),
            Math.ScaleB(1, 512), double.MaxValue,
        ];
        var result = new List<double>();
        foreach (var edge in edges)
        {
            foreach (var x in (double[])[Math.BitDecrement(edge), edge, Math.BitIncrement(edge)])
            {
                if (x > low && x <= high)
                    result.Add(x);
            }
        }

        var state = Seed;
        for (var i = 0; i < Samples; i++)
        {
            var random = Next(ref state);
            var x = i % 2 == 0
                ? CoreMathTestData.Uniform(random, low, span)
                : Math.Abs(CoreMathTestData.Magnitude(random, Next(ref state), lowExponent, highExponent));
            if (x > low && x <= high)
                result.Add(x);
        }

        return result;
    }
}
