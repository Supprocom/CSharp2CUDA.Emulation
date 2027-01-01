using System.Numerics;
using Supprocom.CSharp2CUDA.Functions.CoreMath.Double;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

// The error bound of the second pass's kernels, 2^-104, against series in BigInteger fixed point that share
// nothing with them.
public sealed class SecondPassTests
{
    private const int Precision = 400, Guard = 32, ErrorBits = 104, Samples = 2000;
    private const ulong Seed = 0x5ec0_0d9a_55ba_11adUL;

    private static readonly BigInteger One = BigInteger.One << Precision;

    // ln 2 = 2 artanh(1/3), ln 10 = 3 ln 2 + 2 artanh(1/9).
    private static readonly BigInteger GuardedLn2 = TwiceArtanhOfInverse(3);
    private static readonly BigInteger Ln2 = GuardedLn2 >> Guard;
    private static readonly BigInteger Ln10 = ((3 * GuardedLn2) + TwiceArtanhOfInverse(9)) >> Guard;

    [Fact]
    public void ExpStaysWithinItsBound()
    {
        var wrong = new List<double>();
        foreach (var x in Arguments(-745.1332191019411, 709.782712893384))
        {
            var (value, exponent) = Exponential(Fixed(x));
            if (!Close(SecondPass.Exp(Dint64.FromDouble(x)), value, exponent - Precision, ErrorBits))
                wrong.Add(x);
        }

        Assert.Empty(wrong);
    }

    [Fact]
    public void ExpM1StaysWithinItsBound()
    {
        var wrong = new List<double>();
        foreach (var x in Arguments(-37.42994775023705, 709.782712893384))
        {
            var y = Fixed(x);
            BigInteger expected;
            if (Math.Abs(x) < 0.5)
            {
                expected = SeriesMinusOne(y);
            }
            else
            {
                var (value, exponent) = Exponential(y);
                expected = (exponent >= 0 ? value << exponent : value >> -exponent) - One;
            }

            if (!Close(SecondPass.ExpM1(Dint64.FromDouble(x)), expected, -Precision, ErrorBits))
                wrong.Add(x);
        }

        Assert.Empty(wrong);
    }

    // exp2 and exp10: the product with the logarithm of the base goes into Exp.
    [Theory]
    [InlineData(2, -1075.0, 1024.0)]
    [InlineData(10, -323.60724533877976, 308.25471555991675)]
    public void ExpOfAProductStaysWithinItsBound(int radix, double low, double high)
    {
        var (logarithm, guarded) = radix == 2 ? (SecondPass.Ln2, Ln2) : (SecondPass.Ln10, Ln10);
        Assert.True(Close(logarithm, guarded, -Precision, 125));
        var wrong = new List<double>();
        foreach (var x in Arguments(low, high))
        {
            var (value, exponent) = Exponential((Fixed(x) * guarded) / One);
            var result = SecondPass.Exp(Dint64.Multiply(Dint64.FromDouble(x), logarithm));
            if (!Close(result, value, exponent - Precision, ErrorBits))
                wrong.Add(x);
        }

        Assert.Empty(wrong);
    }

    // The series' coefficients 1/n! come from Divide, each from the one before.
    [Fact]
    public void DivideStaysWithinItsBound()
    {
        var quotient = Dint64.FromDouble(1.0);
        var factorial = BigInteger.One;
        var wrong = new List<int>();
        for (var n = 1; n <= 30; n++)
        {
            quotient = SecondPass.Divide(quotient, Dint64.FromDouble(n));
            factorial *= n;
            if (!Close(quotient, One / factorial, -Precision, ErrorBits))
                wrong.Add(n);
        }

        Assert.Empty(wrong);
    }

    // Around the tie between 1 and the next double, and around the one between 0 and the smallest subnormal.
    [Fact]
    public void TryRoundDecidesOnBothSidesOfATieAndNotOnIt()
    {
        var step = (UInt128)1 << 37;
        var tie = ((UInt128)1 << 127) | ((UInt128)1 << 74);
        AssertRounds(new Dint64(tie + step, 0, 0), Math.BitIncrement(1.0));
        AssertRounds(new Dint64(tie - step, 0, 0), 1.0);
        AssertRounds(new Dint64(tie + step, 0, 1), -Math.BitIncrement(1.0));
        AssertRounds(new Dint64(tie - step, 0, 1), -1.0);
        Assert.False(SecondPass.TryRound(new Dint64(tie, 0, 0), out _));
        Assert.False(SecondPass.TryRound(new Dint64(tie, 0, 1), out _));

        var half = (UInt128)1 << 127;
        AssertRounds(new Dint64(half + step, -1075, 0), double.Epsilon);
        AssertRounds(new Dint64(UInt128.MaxValue - step, -1076, 0), 0.0);
        Assert.False(SecondPass.TryRound(new Dint64(half, -1075, 0), out _));
    }

    private static void AssertRounds(Dint64 value, double expected)
    {
        Assert.True(SecondPass.TryRound(value, out var result));
        Assert.Equal(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(result));
    }

    // The ends of the function's and of the kernel's range, the points where the reduction changes, tiny arguments,
    // each with its neighbours, and pseudo-random ones: half over [low, high], half over the binary exponents.
    private static List<double> Arguments(double low, double high)
    {
        var ln2 = Math.Log(2.0);
        double[] edges =
        [
            low, high, -2047.9999999999998, 2047.9999999999998, -708.3964185322641, -37.42994775023705,
            ln2 / 2, -ln2 / 2, ln2, -ln2, 1.5 * ln2, -1.5 * ln2, 100.5 * ln2, -100.5 * ln2,
            0.25, -0.25, 0.5, -0.5, 1.0, -1.0,
            Math.ScaleB(1, -6), Math.ScaleB(1, -30), Math.ScaleB(1, -53), -Math.ScaleB(1, -53),
            Math.ScaleB(1, -54), -Math.ScaleB(1, -54), Math.ScaleB(1, -80), -Math.ScaleB(1, -80),
        ];
        var result = new List<double>();
        foreach (var edge in edges)
        {
            foreach (var x in (double[])[Math.BitDecrement(edge), edge, Math.BitIncrement(edge)])
            {
                if (Math.Abs(x) < 2048)
                    result.Add(x);
            }
        }

        var state = Seed;
        for (var i = 0; i < Samples; i++)
        {
            var random = Next(ref state);
            result.Add(i % 2 == 0
                ? CoreMathTestData.Uniform(random, low, high)
                : CoreMathTestData.Magnitude(random, Next(ref state), -60, 9));
        }

        return result;
    }

    // SplitMix64.
    private static ulong Next(ref ulong state)
    {
        state += 0x9e3779b97f4a7c15UL;
        var z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
        return z ^ (z >> 31);
    }

    // x in fixed point; exact for every argument used here.
    private static BigInteger Fixed(double x)
    {
        var bits = BitConverter.DoubleToInt64Bits(x);
        var exponent = (int)((bits >> 52) & 0x7ff);
        var mantissa = (bits & 0xfffffffffffff) | (exponent == 0 ? 0 : 1L << 52);
        var value = new BigInteger(mantissa) << (Precision + Math.Max(exponent, 1) - 1075);
        return bits < 0 ? -value : value;
    }

    // e^y = value * 2^exponent, with y and value in fixed point and value near 1.
    private static (BigInteger Value, int Exponent) Exponential(BigInteger y)
    {
        var k = (int)Math.Round((double)y / (double)Ln2);
        var r = y - ((k * GuardedLn2) >> Guard);
        return (One + SeriesMinusOne(r), k);
    }

    // The sum of r^n / n! from n = 1 on; the divisions round toward zero, so the terms reach zero.
    private static BigInteger SeriesMinusOne(BigInteger r)
    {
        BigInteger term = One, sum = BigInteger.Zero;
        for (var n = 1; !term.IsZero; n++)
        {
            term = term * r / One / n;
            sum += term;
        }

        return sum;
    }

    // 2 artanh(1/d) with Guard more bits than the fixed point has.
    private static BigInteger TwiceArtanhOfInverse(int d)
    {
        var power = (BigInteger.One << (Precision + Guard)) / d;
        var sum = BigInteger.Zero;
        for (var n = 1; !power.IsZero; n += 2)
        {
            sum += power / n;
            power /= d * d;
        }

        return 2 * sum;
    }

    // |result - expected * 2^scale| < 2^-bits * |expected * 2^scale|, computed exactly.
    private static bool Close(Dint64 result, BigInteger expected, int scale, int bits)
    {
        var got = (BigInteger)result.Mantissa * (result.Sign == 0 ? 1 : -1);
        var power = (int)result.Exponent - 127;
        var common = Math.Min(power, scale);
        var reference = expected << (scale - common);
        var difference = BigInteger.Abs((got << (power - common)) - reference);
        return difference << bits < BigInteger.Abs(reference);
    }
}
