using System.Numerics;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>
/// The arithmetic with a chosen rounding direction, against exact rational arithmetic in BigInteger. Each case
/// is worked out once and rounded in the four directions, for float and for double.
/// </summary>
public abstract class RoundingTests
{
    private const int RandomCases = 20_000;

    private static readonly Rounding[] Modes =
        [Rounding.NearestEven, Rounding.TowardZero, Rounding.Up, Rounding.Down];

    private readonly Format format;
    private readonly double[] edges;

    private protected RoundingTests(Format format, double[] edges)
    {
        this.format = format;
        this.edges = edges;
    }

    private int Precision => format.Precision;

    [Fact]
    public void AddAndSubtract()
    {
        foreach (var (x, y, _) in Cases(1, AddNear))
        {
            CheckSum(AddOf, x, y, Exact.Of(x), Exact.Of(y));
            CheckSum(SubtractOf, x, y, Exact.Of(x), Exact.Of(-y));
        }
    }

    [Fact]
    public void Multiply()
    {
        foreach (var (x, y, _) in Cases(2, MultiplyNear))
        {
            if (!double.IsFinite(x) || !double.IsFinite(y) || x == 0 || y == 0)
            {
                Check(MultiplyOf, x, y, x * y);
                continue;
            }

            var (a, b) = (Number.Of(x), Number.Of(y));
            var negative = a.Negative != b.Negative;
            CheckRounded(MultiplyOf, x, y, negative, a.Significand * b.Significand, 1, a.Exponent + b.Exponent);
        }
    }

    [Fact]
    public void Divide()
    {
        foreach (var (x, y, _) in Cases(3, DivideNear))
        {
            CheckQuotient(QuotientOf, x, y);
        }
    }

    [Fact]
    public void Reciprocal()
    {
        foreach (var x in Operands(4, DivideNear))
        {
            CheckQuotient((mode, value, _) => ReciprocalOf(mode, value), 1, x, x);
        }
    }

    [Fact]
    public void FusedMultiplyAdd()
    {
        var triples = from x in edges from y in edges from z in edges select (x, y, z);
        foreach (var (x, y, z) in triples.Concat(Random(5, FusedNear)))
        {
            if (!double.IsFinite(x) || !double.IsFinite(y) || !double.IsFinite(z))
            {
                foreach (var mode in Modes)
                {
                    Expect(Math.FusedMultiplyAdd(x, y, z), FusedOf(mode, x, y, z), mode, x, y, z);
                }

                continue;
            }

            var (a, b) = (Number.Of(x), Number.Of(y));
            var product = new Exact(a.Negative != b.Negative, a.Significand * b.Significand, a.Exponent + b.Exponent);
            CheckSum((mode, _, _) => FusedOf(mode, x, y, z), x, y, product, Exact.Of(z));
        }
    }

    [Fact]
    public void SquareRoot()
    {
        foreach (var x in Operands(6, MultiplyNear))
        {
            // The number itself, for the signs, and two that have a root: its magnitude and a square next to one.
            foreach (var value in (double[])[x, Math.Abs(x), Squared(x)])
            {
                if (!(value > 0) || double.IsInfinity(value))
                {
                    foreach (var mode in Modes)
                    {
                        Expect(Math.Sqrt(value), RootOf(mode, value), mode, value);
                    }

                    continue;
                }

                var number = Number.Of(value);
                foreach (var mode in Modes)
                {
                    CheckRoot(RootOf(mode, value), mode, number, reciprocal: false);
                }
            }
        }
    }

    // c * c compared with x, or c * c * x with 1, decides on which side of the exact root c lies.
    private protected void CheckRoot(double result, Rounding mode, Number x, bool reciprocal)
    {
        if (!(result > 0) || !double.IsFinite(result))
        {
            Assert.Fail($"{mode} root of {x} gave {result:R}");
        }

        var (below, above) = (Next(result, -1), Next(result, 1));
        var holds = mode switch
        {
            Rounding.NearestEven => Side(Middle(below, result), x, reciprocal) < 0
                && Side(Middle(result, above), x, reciprocal) > 0,
            Rounding.Up => Side(Number.Of(below), x, reciprocal) < 0
                && Side(Number.Of(result), x, reciprocal) >= 0,
            _ => Side(Number.Of(result), x, reciprocal) <= 0 && Side(Number.Of(above), x, reciprocal) > 0,
        };
        if (!holds)
        {
            Assert.Fail($"{mode} root of {x} gave {result:R}");
        }
    }

    private protected IEnumerable<(double X, double Y, double Z)> Cases(
        ulong seed, Func<ulong, ulong, (double, double, double)> near) =>
        (from x in edges from y in edges select (x, y, 0.0)).Concat(Random(seed, near));

    // For an operation of one operand: each edge value once.
    private IEnumerable<double> Operands(ulong seed, Func<ulong, ulong, (double, double, double)> near) =>
        edges.Concat(Random(seed, near).Select(c => c.X));

    private protected abstract double Value(ulong bits);

    private protected abstract double Next(double x, int steps);

    private protected abstract double AddOf(Rounding mode, double x, double y);

    private protected abstract double SubtractOf(Rounding mode, double x, double y);

    private protected abstract double MultiplyOf(Rounding mode, double x, double y);

    private protected abstract double QuotientOf(Rounding mode, double x, double y);

    private protected abstract double ReciprocalOf(Rounding mode, double x);

    private protected abstract double FusedOf(Rounding mode, double x, double y, double z);

    private protected abstract double RootOf(Rounding mode, double x);

    private static int Side(Number c, Number x, bool reciprocal)
    {
        var square = c.Significand * c.Significand;
        var exponent = 2 * c.Exponent;
        var (other, otherExponent) = (x.Significand, x.Exponent);
        if (reciprocal)
        {
            (square, exponent) = (square * x.Significand, exponent + x.Exponent);
            (other, otherExponent) = (BigInteger.One, 0);
        }

        var low = Math.Min(exponent, otherExponent);
        return (square << (exponent - low)).CompareTo(other << (otherExponent - low));
    }

    private static Number Middle(double a, double b)
    {
        var (low, high) = (Number.Of(a), Number.Of(b));
        var exponent = Math.Min(low.Exponent, high.Exponent);
        var sum = (low.Significand << (low.Exponent - exponent)) + (high.Significand << (high.Exponent - exponent));
        return new(false, sum, exponent - 1);
    }

    private static void Expect(double expected, double actual, Rounding mode, params ReadOnlySpan<double> operands)
    {
        if (!Reference.IsSame(expected, actual))
        {
            Assert.Fail($"{mode} of {string.Join(", ", operands.ToArray())}: expected {expected:R}, got {actual:R}");
        }
    }

    // Half random bit patterns, half cases built to be close to a tie or to cancel.
    private IEnumerable<(double X, double Y, double Z)> Random(
        ulong seed, Func<ulong, ulong, (double, double, double)> near)
    {
        var bits = Inputs.Random(seed, 3 * RandomCases).ToArray();
        for (var i = 0; i < RandomCases; i++)
        {
            yield return (Value(bits[3 * i]), Value(bits[(3 * i) + 1]), Value(bits[(3 * i) + 2]));
        }

        for (var i = 0; i < RandomCases; i++)
        {
            yield return near(bits[2 * i], bits[(2 * i) + 1]);
        }
    }

    // A number with a random exponent and only the top and bottom few bits of the significand in use.
    private double Sparse(ulong bits, int exponent)
    {
        var significand = 8 | (int)(bits & 7);
        var tail = (int)((bits >> 3) & 7) - 3;
        var x = ((double)((long)significand << (Precision - 4)) + tail) * Math.ScaleB(1, exponent - (Precision - 1));
        return Next((bits & 64) == 0 ? x : -x, 0);
    }

    private static int Exponent(ulong bits, int spread) => (int)(bits % (ulong)((2 * spread) + 1)) - spread;

    private (double, double, double) AddNear(ulong a, ulong b)
    {
        var x = Value(a);
        if ((b & 1) == 0)
        {
            // Close to x or to -x: cancellation.
            var y = Next(x, (int)((b >> 1) % 9) - 4);
            return ((b & 32) == 0 ? (x, -y, 0) : (x, y, 0));
        }

        // Around half a unit of the last place of x: ties.
        var exponent = double.IsFinite(x) && x != 0 ? Math.ILogB(x) : 0;
        var small = Sparse(b >> 8, exponent - Precision + (int)((b >> 1) % 5) - 2);
        return (x, small, 0);
    }

    private (double, double, double) MultiplyNear(ulong a, ulong b)
    {
        // Short significands give exact halves; the exponents reach into the denormals and past the top.
        var x = Sparse(a >> 8, Exponent(a >> 16, 8));
        var target = (a & 3) switch
        {
            0 => format.MinExponent - (int)(a >> 32 & 63),
            1 => format.MaxExponent - (int)(a >> 32 & 3),
            _ => Exponent(a >> 32, 40),
        };
        var y = Sparse(b >> 8, target);
        return (x, y, 0);
    }

    private (double, double, double) DivideNear(ulong a, ulong b)
    {
        // A quotient of short numbers, moved by a few units of the last place.
        var (x, y, _) = MultiplyNear(a, b);
        var product = Next(x * y, (int)(b % 5) - 2);
        return ((b & 8) == 0 ? (product, x, 0) : (x, y, 0));
    }

    private (double, double, double) FusedNear(ulong a, ulong b)
    {
        var (x, y, _) = MultiplyNear(a, b);
        if ((b & 1) == 0)
        {
            // Against the rounded product: what is left is the part a product alone would lose.
            return (x, y, Next(-(x * y), (int)((b >> 1) % 5) - 2));
        }

        var exponent = Math.ILogB(x) + Math.ILogB(y);
        return (x, y, Sparse(b >> 4, exponent + (int)((b >> 1) % 7) - 3 - ((b & 64) == 0 ? Precision : -Precision)));
    }

    private double Squared(double x) => Next(x * x, 0);

    private void CheckSum(
        Func<Rounding, double, double, double> operation, double x, double y, Exact a, Exact b)
    {
        if (!double.IsFinite(x) || !double.IsFinite(y) || !a.Finite || !b.Finite)
        {
            var expected = a.Special + b.Special;
            foreach (var mode in Modes)
            {
                Expect(expected, operation(mode, x, y), mode, x, y);
            }

            return;
        }

        var exponent = Math.Min(a.Exponent, b.Exponent);
        var sum = (a.Signed << (a.Exponent - exponent)) + (b.Signed << (b.Exponent - exponent));
        var (negative, magnitude) = (sum.Sign < 0, BigInteger.Abs(sum));
        foreach (var mode in Modes)
        {
            // IEEE 754, 6.3: an exact zero sum is -0 when both are negative, or when rounding down unless
            // both are positive.
            var sign = sum.IsZero
                ? (a.Negative == b.Negative ? a.Negative : mode == Rounding.Down)
                : negative;
            Expect(Reference.Round(sign, magnitude, 1, exponent, format, mode), operation(mode, x, y), mode, x, y);
        }
    }

    private void CheckQuotient(
        Func<Rounding, double, double, double> operation, double x, double y, double? argument = null)
    {
        if (!double.IsFinite(x) || !double.IsFinite(y) || x == 0 || y == 0)
        {
            Check((mode, _, _) => operation(mode, argument ?? x, y), x, y, x / y);
            return;
        }

        var (a, b) = (Number.Of(x), Number.Of(y));
        foreach (var mode in Modes)
        {
            var negative = a.Negative != b.Negative;
            var expected = Reference.Round(
                negative, a.Significand, b.Significand, a.Exponent - b.Exponent, format, mode);
            Expect(expected, operation(mode, argument ?? x, y), mode, x, y);
        }
    }

    private static void Check(Func<Rounding, double, double, double> operation, double x, double y, double expected)
    {
        foreach (var mode in Modes)
        {
            Expect(expected, operation(mode, x, y), mode, x, y);
        }
    }

    private void CheckRounded(
        Func<Rounding, double, double, double> operation, double x, double y,
        bool negative, BigInteger numerator, BigInteger denominator, int exponent)
    {
        foreach (var mode in Modes)
        {
            var expected = Reference.Round(negative, numerator, denominator, exponent, format, mode);
            Expect(expected, operation(mode, x, y), mode, x, y);
        }
    }
}
