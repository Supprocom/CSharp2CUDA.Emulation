using System.Numerics;
using System.Runtime.InteropServices;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;
using static Supprocom.CSharp2CUDA.Functions.Tests.Reference;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>The exact functions of CudaCalls: the pages' special values line by line, then an exact oracle.</summary>
public sealed class ExactTests
{
    private const double Inf = double.PositiveInfinity;
    private const double NaN = double.NaN;
    private const double Tiny = double.Epsilon;
    private const double Max = double.MaxValue;
    private const float InfF = float.PositiveInfinity;
    private const float TinyF = float.Epsilon;
    private static readonly bool HasWideCLong = !OperatingSystem.IsWindows() && Environment.Is64BitProcess;

    [Fact]
    public void AbsoluteValue()
    {
        Same(Inf, fabs(Inf));
        Same(Inf, fabs(-Inf));
        Same(0.0, fabs(0.0));
        Same(0.0, fabs(-0.0));
        Same(NaN, fabs(NaN));
        Same(Tiny, fabs(-Tiny));
        Same(3, fabs(-3));
    }

    [Fact]
    public void Fmod()
    {
        (double x, double y, double expected)[] rows =
        [
            (0.0, 3, 0.0),
            (-0.0, 3, -0.0),
            (0.0, Inf, 0.0),
            (5, Inf, 5),
            (-5, -Inf, -5),
            (Inf, 3, NaN),
            (-Inf, 3, NaN),
            (3, 0.0, NaN),
            (3, -0.0, NaN),
            (NaN, 3, NaN),
            (3, NaN, NaN),
            (7, 3, 1),
            (-7, 3, -1),
            (7, -3, 1),
            (-6, 3, -0.0),
        ];
        foreach (var (x, y, expected) in rows)
        {
            Same(expected, fmod(x, y));
            Same(expected, fmodf((float)x, (float)y));
        }
    }

    [Fact]
    public void RemainderAndQuotient()
    {
        (double x, double y, double expected, int quotient)[] rows =
        [
            (3, 0.0, NaN, 0),
            (3, -0.0, NaN, 0),
            (Inf, 3, NaN, 0),
            (-Inf, 3, NaN, 0),
            (NaN, 3, NaN, 0),
            (3, NaN, NaN, 0),
            (5, Inf, 5, 0),
            (-5, -Inf, -5, 0),
            (5, 3, -1, 2),
            (-5, 3, 1, -2),
            (5, -3, -1, -2),
            (1, 2, 1, 0),
            (3, 2, -1, 2),
            (5, 2, 1, 2),
            (-4, 2, -0.0, -2),
            (27, 3, 0.0, 1),
        ];
        foreach (var (x, y, expected, quotient) in rows)
        {
            Same(expected, remainder(x, y));
            Same(expected, remquo(x, y, out var quo));
            Assert.Equal(quotient, quo);
            Same(expected, remainderf((float)x, (float)y));
            Same(expected, remquof((float)x, (float)y, out var quof));
            Assert.Equal(quotient, quof);
        }
    }

    [Fact]
    public void RemaindersMatchExactArithmetic()
    {
        var doubles = from x in DoubleEdges from y in DoubleEdges select (x, y);
        var random = RandomDoubles(11, 20_000).Zip(RandomDoubles(12, 20_000));

        // Quotients of every size up to 2^60 with random low bits, and ties.
        var near = Inputs.Random(13, 20_000).Select(bits =>
        {
            var y = 1 + (bits & 0xFFF);
            return ((double)((bits >> 12) & 0xFFF_FFFF) * y / ((bits >> 62) + 1), (double)y);
        });
        foreach (var (x, y) in doubles.Concat(random).Concat(near))
        {
            CheckRemainders(x, y);
        }

        var singles = from x in SingleEdges from y in SingleEdges select (x, y);
        foreach (var (x, y) in singles.Concat(RandomSingles(14, 20_000).Zip(RandomSingles(15, 20_000))))
        {
            CheckRemainders(x, y);
            if (float.IsFinite(x) && float.IsFinite(y) && y != 0)
            {
                Same(Remainders(x, y).Modulo, fmodf(x, y));
                Same(Remainders(x, y).Nearest, remainderf(x, y));
                remquof(x, y, out var quo);
                Assert.Equal(Remainders(x, y).Quotient, quo);
            }
        }
    }

    [Fact]
    public void FusedMultiplyAdd()
    {
        Same(NaN, fma(Inf, 0, 1));
        Same(NaN, fma(-Inf, -0.0, 1));
        Same(NaN, fma(0, Inf, 1));
        Same(NaN, fma(Inf, 1, -Inf));
        Same(NaN, fma(-Inf, 1, Inf));
        Same(0.0, fma(0, 1, 0.0));
        Same(-0.0, fma(-0.0, 1, -0.0));
        Same(0.0, fma(0, 1, -0.0));
        Same(0.0, fma(-0.0, 1, 0.0));
        Same(0.0, fma(2, 3, -6));
        Same(NaN, fma(NaN, 1, 1));
        Same(NaN, fma(1, NaN, 1));
        Same(NaN, fma(1, 1, NaN));
        Same(Max, fma(Max, 2, -Max));
        var x = 1 + Math.ScaleB(1, -30);
        Same(Math.ScaleB(1, -60), fma(x, x, -(1 + Math.ScaleB(1, -29))));
    }

    [Fact]
    public void MaximumAndMinimum()
    {
        foreach (var x in DoubleEdges)
        {
            foreach (var y in DoubleEdges)
            {
                var (small, large) = Order(x, y);
                Same(large, fmax(x, y));
                Same(large, max(x, y));
                Same(small, fmin(x, y));
                Same(small, min(x, y));
            }
        }

        Same(0.0, fmax(-0.0, 0.0));
        Same(-0.0, fmin(0.0, -0.0));
        Same(2, fmax(NaN, 2));
        Same(2, fmin(2, NaN));
        Same(NaN, fmax(NaN, NaN));
        Same(NaN, fmin(NaN, NaN));
    }

    [Fact]
    public void PositiveDifference()
    {
        (double x, double y, double expected)[] rows =
        [
            (5, 3, 2),
            (3, 5, 0.0),
            (3, 3, 0.0),
            (-0.0, 0.0, 0.0),
            (0.0, -0.0, 0.0),
            (Inf, Inf, 0.0),
            (-Inf, -Inf, 0.0),
            (Inf, 1, Inf),
            (NaN, 1, NaN),
            (1, NaN, NaN),
        ];
        foreach (var (x, y, expected) in rows)
        {
            Same(expected, fdim(x, y));
            Same(expected, fdimf((float)x, (float)y));
        }
    }

    [Fact]
    public void NotANumber()
    {
        Assert.True(double.IsNaN(nan(string.Empty)));
        Assert.True(float.IsNaN(nanf("1")));
    }

    [Fact]
    public void SquareRoot()
    {
        Same(0.0, sqrt(0.0));
        Same(-0.0, sqrt(-0.0));
        Same(Inf, sqrt(Inf));
        Same(NaN, sqrt(-1));
        Same(NaN, sqrt(-Tiny));
        Same(NaN, sqrt(-Inf));
        Same(NaN, sqrt(NaN));
        Same(3, sqrt(9));
        Same(1.4142135623730951, sqrt(2));
    }

    [Fact]
    public void RoundingToAnInteger()
    {
        (double x, double ceiled, double floored, double truncated, double away, double even)[] rows =
        [
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (-0.0, -0.0, -0.0, -0.0, -0.0, -0.0),
            (Inf, Inf, Inf, Inf, Inf, Inf),
            (-Inf, -Inf, -Inf, -Inf, -Inf, -Inf),
            (NaN, NaN, NaN, NaN, NaN, NaN),
            (0.5, 1, 0.0, 0.0, 1, 0.0),
            (-0.5, -0.0, -1, -0.0, -1, -0.0),
            (2.5, 3, 2, 2, 3, 2),
            (-2.5, -2, -3, -2, -3, -2),
            (1.5, 2, 1, 1, 2, 2),
            (0.49999999999999994, 1, 0.0, 0.0, 0.0, 0.0),
            (-0.49999999999999994, -0.0, -1, -0.0, -0.0, -0.0),
        ];
        foreach (var (x, ceiled, floored, truncated, away, even) in rows)
        {
            Same(ceiled, ceil(x));
            Same(floored, floor(x));
            Same(truncated, trunc(x));
            Same(away, round(x));
            Same(even, nearbyint(x));
            Same(even, rint(x));
        }
    }

    [Fact]
    public void RoundingToAnIntegerMatchesExactArithmetic()
    {
        var small = Inputs.Random(21, 20_000).Select(bits => ((long)bits >> 40) / 4.0).ToArray();
        var longLimit = HasWideCLong ? 9.2e18 : 2.1e9;
        foreach (var x in DoubleEdges.Concat(RandomDoubles(22, 20_000)).Concat(small).Where(double.IsFinite))
        {
            Same(Integral(x, Rounding.Up, false), ceil(x));
            Same(Integral(x, Rounding.Down, false), floor(x));
            Same(Integral(x, Rounding.TowardZero, false), trunc(x));
            Same(Integral(x, Rounding.NearestEven, true), round(x));
            Same(Integral(x, Rounding.NearestEven, false), rint(x));
            if (Math.Abs(x) < 9.2e18)
            {
                Assert.Equal((long)Integral(x, Rounding.NearestEven, false), llrint(x));
                Assert.Equal((long)Integral(x, Rounding.NearestEven, true), llround(x));
            }

            if (Math.Abs(x) < longLimit)
            {
                Assert.Equal(CLongOf((long)Integral(x, Rounding.NearestEven, false)), lrint(x));
                Assert.Equal(CLongOf((long)Integral(x, Rounding.NearestEven, true)), lround(x));
            }
        }

        var quarters = small.Select(x => (float)x);
        var singleLongLimit = HasWideCLong ? 9.2e18f : 2.1e9f;
        foreach (var x in SingleEdges.Concat(RandomSingles(23, 20_000)).Concat(quarters).Where(float.IsFinite))
        {
            Same(Integral(x, Rounding.TowardZero, false), truncf(x));
            Same(Integral(x, Rounding.NearestEven, true), roundf(x));
            Same(Integral(x, Rounding.NearestEven, false), rintf(x));
            Same(Integral(x, Rounding.NearestEven, false), nearbyintf(x));
            if (MathF.Abs(x) < 9.2e18f)
            {
                Assert.Equal((long)Integral(x, Rounding.NearestEven, false), llrintf(x));
                Assert.Equal((long)Integral(x, Rounding.NearestEven, true), llroundf(x));
            }

            if (MathF.Abs(x) < singleLongLimit)
            {
                Assert.Equal(CLongOf((long)Integral(x, Rounding.NearestEven, false)), lrintf(x));
                Assert.Equal(CLongOf((long)Integral(x, Rounding.NearestEven, true)), lroundf(x));
            }
        }
    }

    [Fact]
    public void RoundingToLongLong()
    {
        Assert.Equal(2L, llrint(2.5));
        Assert.Equal(3L, llround(2.5));
        Assert.Equal(-3L, llround(-2.5));
        Assert.Equal(0L, llround(0.49999999999999994));
        Assert.Equal(long.MinValue, llrint(-9223372036854775808.0));
        Assert.Equal(long.MinValue, llround(-9223372036854775808.0));
        Assert.Equal(2L, llrintf(2.5f));
        Assert.Equal(3L, llroundf(2.5f));
    }

    [Fact]
    public void RoundingToLong()
    {
        Assert.Equal(new CLong(0), lrint(0.5));
        Assert.Equal(new CLong(0), lrint(-0.5));
        Assert.Equal(new CLong(2), lrint(1.5));
        Assert.Equal(new CLong(2), lrint(2.5));
        Assert.Equal(new CLong(-2), lrint(-2.5));
        Assert.Equal(new CLong(0), lrint(0.49999999999999994));
        Assert.Equal(new CLong(1), lround(0.5));
        Assert.Equal(new CLong(-1), lround(-0.5));
        Assert.Equal(new CLong(2), lround(1.5));
        Assert.Equal(new CLong(3), lround(2.5));
        Assert.Equal(new CLong(-3), lround(-2.5));
        Assert.Equal(new CLong(0), lround(0.49999999999999994));
        Assert.Equal(new CLong(int.MinValue), lrint(-2147483648.0));
        Assert.Equal(new CLong(int.MinValue), lround(-2147483648.0));
        Assert.Equal(new CLong(0), lrintf(0.5f));
        Assert.Equal(new CLong(0), lrintf(-0.5f));
        Assert.Equal(new CLong(2), lrintf(1.5f));
        Assert.Equal(new CLong(2), lrintf(2.5f));
        Assert.Equal(new CLong(-2), lrintf(-2.5f));
        Assert.Equal(new CLong(0), lrintf(MathF.BitDecrement(0.5f)));
        Assert.Equal(new CLong(1), lroundf(0.5f));
        Assert.Equal(new CLong(-1), lroundf(-0.5f));
        Assert.Equal(new CLong(2), lroundf(1.5f));
        Assert.Equal(new CLong(3), lroundf(2.5f));
        Assert.Equal(new CLong(-3), lroundf(-2.5f));
        Assert.Equal(new CLong(0), lroundf(MathF.BitDecrement(0.5f)));
        Assert.Equal(new CLong(int.MinValue), lrintf(-2147483648.0f));
        Assert.Equal(new CLong(int.MinValue), lroundf(-2147483648.0f));
        if (HasWideCLong)
        {
            Assert.Equal(CLongOf(long.MinValue), lrint(-9223372036854775808.0));
            Assert.Equal(CLongOf(long.MinValue), lround(-9223372036854775808.0));
            Assert.Equal(CLongOf(long.MinValue), lrintf(-9223372036854775808.0f));
            Assert.Equal(CLongOf(long.MinValue), lroundf(-9223372036854775808.0f));
        }
    }

    [Fact]
    public void FractionAndExponent()
    {
        (double x, double fraction, int exponent)[] rows =
        [
            (0.0, 0.0, 0),
            (-0.0, -0.0, 0),
            (1, 0.5, 1),
            (-3, -0.75, 2),
            (0.5, 0.5, 0),
            (Tiny, 0.5, -1073),
            (Inf, Inf, 0),
            (-Inf, -Inf, 0),
            (NaN, NaN, 0),
        ];
        foreach (var (x, fraction, exponent) in rows)
        {
            Same(fraction, frexp(x, out var n));
            Assert.Equal(exponent, n);
        }
    }

    [Fact]
    public void ExponentsMatchExactArithmetic()
    {
        foreach (var x in DoubleEdges.Concat(RandomDoubles(31, 20_000)).Where(x => x != 0 && double.IsFinite(x)))
        {
            CheckExponent(x, frexp(x, out var n), n, ilogb(x), logb(x));
        }

        foreach (var x in SingleEdges.Concat(RandomSingles(32, 20_000)).Where(x => x != 0 && float.IsFinite(x)))
        {
            CheckExponent(x, frexpf(x, out var n), n, ilogbf(x), logbf(x));
        }

        Assert.Equal(-148, FrexpExponent(TinyF));
        Assert.Equal(0, FrexpExponent(InfF));
    }

    [Fact]
    public void ExponentOfSpecialValues()
    {
        Assert.Equal(int.MinValue, ilogb(0.0));
        Assert.Equal(int.MinValue, ilogb(-0.0));
        Assert.Equal(int.MinValue, ilogb(NaN));
        Assert.Equal(int.MaxValue, ilogb(Inf));
        Assert.Equal(int.MaxValue, ilogb(-Inf));
        Assert.Equal(int.MinValue, ilogbf(-0f));
        Assert.Equal(int.MinValue, ilogbf(float.NaN));
        Assert.Equal(int.MaxValue, ilogbf(-InfF));
        Same(-Inf, logb(0.0));
        Same(-Inf, logb(-0.0));
        Same(Inf, logb(Inf));
        Same(Inf, logb(-Inf));
        Same(NaN, logb(NaN));
        Same(-Inf, logbf(0));
        Same(Inf, logbf(-InfF));
        Same(NaN, logbf(float.NaN));
    }

    [Fact]
    public void ScalingByPowersOfTwoRoundsOnce()
    {
        int[] exponents =
        [
            int.MinValue, -3000, -2099, -1100, -1076, -1075, -1074, -1073, -1023, -1022, -150, -149, -126, -54,
            -53, -2, -1, 0, 1, 2, 53, 127, 128, 1022, 1023, 1024, 2099, 3000, int.MaxValue,
        ];
        var random = Inputs.Random(41, 10_000).Select(bits =>
            (BitConverter.UInt64BitsToDouble(bits), (int)(bits % 4400) - 2200));

        // Results in and just below the denormals, where a second rounding would show.
        var low = Inputs.Random(42, 10_000).Select(bits =>
        {
            var x = BitConverter.UInt64BitsToDouble((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
            return (x, -1022 - (int)(bits >> 58));
        });
        foreach (var (x, n) in (from x in DoubleEdges from n in exponents select (x, n)).Concat(random).Concat(low))
        {
            var expected = Scaled(x, n, Format.Double);
            Same(expected, scalbn(x, n));
            Same(expected, ldexp(x, n));
            Same(expected, scalbln(x, new CLong(n)));
        }

        var singles = Inputs.Random(43, 10_000).Select(bits =>
            (BitConverter.UInt32BitsToSingle((uint)(bits >> 32)), (int)(bits & 0x1FF) - 256));
        foreach (var (x, n) in (from x in SingleEdges from n in exponents select (x, n)).Concat(singles))
        {
            var expected = Scaled(x, n, Format.Single);
            Same(expected, scalbnf(x, n));
            Same(expected, ldexpf(x, n));
            Same(expected, scalblnf(x, new CLong(n)));
        }

        // 1.5 * 2^-1074 is half way between two denormals: the even one.
        Same(2 * Tiny, scalbn(1.5, -1074));
        Same(Tiny, scalbn(Math.BitIncrement(1), -1075));
        Same(0.0, scalbn(1, -1075));
        Same(-0.0, scalbn(-1, -1075));
    }

    [Fact]
    public void ScalingByWideCLongExponentsClampsToIntRange()
    {
        if (!HasWideCLong)
        {
            return;
        }

        CLong[] wideExponents =
        [
            CLongOf(long.MinValue),
            CLongOf((long)int.MinValue - 1),
            CLongOf((long)int.MaxValue + 1),
            CLongOf(long.MaxValue),
        ];
        foreach (var n in wideExponents)
        {
            var bound = n.Value < 0 ? int.MinValue : int.MaxValue;
            foreach (var x in DoubleEdges)
            {
                Same(Scaled(x, bound, Format.Double), scalbln(x, n));
            }

            foreach (var x in SingleEdges)
            {
                Same(Scaled(x, bound, Format.Single), scalblnf(x, n));
            }
        }
    }

    [Fact]
    public void FractionAndIntegralPart()
    {
        (double x, double fraction, double whole)[] rows =
        [
            (2.75, 0.75, 2),
            (-2.75, -0.75, -2),
            (0.5, 0.5, 0.0),
            (-0.5, -0.5, -0.0),
            (2, 0.0, 2),
            (-2, -0.0, -2),
            (0.0, 0.0, 0.0),
            (-0.0, -0.0, -0.0),
            (Inf, 0.0, Inf),
            (-Inf, -0.0, -Inf),
            (NaN, NaN, NaN),
        ];
        foreach (var (x, fraction, whole) in rows)
        {
            Same(fraction, modf(x, out var integral));
            Same(whole, integral);
            Same(fraction, modff((float)x, out var single));
            Same(whole, single);
        }
    }

    [Fact]
    public void NextValue()
    {
        Same(-0.0, nextafter(0.0, -0.0));
        Same(0.0, nextafter(-0.0, 0.0));
        Same(3, nextafter(3, 3));
        Same(NaN, nextafter(NaN, 1));
        Same(NaN, nextafter(1, NaN));
        Same(Tiny, nextafter(0.0, 1));
        Same(Tiny, nextafter(-0.0, 1));
        Same(-Tiny, nextafter(0.0, -1));
        Same(-0.0, nextafter(-Tiny, 1));
        Same(Inf, nextafter(Max, Inf));
        Same(-Max, nextafter(-Inf, 0));
        Same(-0f, nextafterf(0, -0f));
        Same(float.NaN, nextafterf(float.NaN, 1));
        Same(float.NaN, nextafterf(1, float.NaN));
        Same(TinyF, nextafterf(-0f, 1));
        Same(-TinyF, nextafterf(0, -1));
        Same(InfF, nextafterf(float.MaxValue, InfF));
        Same(MathF.BitDecrement(1), nextafterf(1, 0));
        Same(Math.BitIncrement(1), nextafter(1, 2));
    }

    [Fact]
    public void SignCopyingAndClassification()
    {
        foreach (var x in DoubleEdges)
        {
            var negative = BitConverter.DoubleToInt64Bits(x) < 0;
            Assert.Equal(negative ? 1 : 0, signbit(x));
            Assert.Equal(double.IsNaN(x) || double.IsInfinity(x) ? 0 : 1, isfinite(x));
            Assert.Equal(Math.Abs(x) == Inf ? 1 : 0, isinf(x));
            Assert.Equal(double.IsNaN(x) ? 1 : 0, isnan(x));
            foreach (var y in DoubleEdges)
            {
                var copied = copysign(x, y);
                Assert.Equal(BitConverter.DoubleToInt64Bits(y) < 0, BitConverter.DoubleToInt64Bits(copied) < 0);
                Same(Math.Abs(x), Math.Abs(copied));
            }
        }

        foreach (var x in SingleEdges)
        {
            Assert.Equal(BitConverter.SingleToInt32Bits(x) < 0 ? 1 : 0, signbit(x));
            Assert.Equal(float.IsNaN(x) || float.IsInfinity(x) ? 0 : 1, isfinite(x));
            Assert.Equal(MathF.Abs(x) == InfF ? 1 : 0, isinf(x));
            Assert.Equal(float.IsNaN(x) ? 1 : 0, isnan(x));
            foreach (var y in SingleEdges)
            {
                var copied = copysignf(x, y);
                Assert.Equal(BitConverter.SingleToInt32Bits(y) < 0, BitConverter.SingleToInt32Bits(copied) < 0);
                Same(MathF.Abs(x), MathF.Abs(copied));
            }
        }
    }

    private static int FrexpExponent(float x)
    {
        frexpf(x, out var exponent);
        return exponent;
    }

    private static (double Small, double Large) Order(double x, double y)
    {
        if (double.IsNaN(x))
        {
            return (y, y);
        }

        if (double.IsNaN(y))
        {
            return (x, x);
        }

        return x < y || (x == y && double.IsNegative(x)) ? (x, y) : (y, x);
    }

    private static void CheckRemainders(double x, double y)
    {
        if (!double.IsFinite(x) || !double.IsFinite(y) || y == 0)
        {
            return;
        }

        var (modulo, nearest, quotient) = Remainders(x, y);
        Same(modulo, fmod(x, y));
        Same(nearest, remainder(x, y));
        Same(nearest, remquo(x, y, out var quo));
        Assert.Equal(quotient, quo);
    }

    private static (double Modulo, double Nearest, int Quotient) Remainders(double x, double y)
    {
        var (a, b) = (Number.Of(x), Number.Of(y));
        var exponent = Math.Min(a.Exponent, b.Exponent);
        var dividend = a.Significand << (a.Exponent - exponent);
        var divisor = b.Significand << (b.Exponent - exponent);
        var quotient = BigInteger.DivRem(dividend, divisor, out var rest);
        var modulo = Exactly(a.Negative, rest, exponent);
        if (2 * rest > divisor || (2 * rest == divisor && !quotient.IsEven))
        {
            rest -= divisor;
            quotient++;
        }

        // A zero remainder has the sign of x.
        var nearest = Exactly(a.Negative != (rest.Sign < 0), BigInteger.Abs(rest), exponent);
        var low = (int)(quotient % 8);
        return (modulo, nearest, a.Negative == b.Negative ? low : -low);
    }

    private static double Exactly(bool negative, BigInteger significand, int exponent) =>
        Reference.Round(negative, significand, 1, exponent, Format.Double, Rounding.NearestEven);

    private static double Integral(double x, Rounding mode, bool tiesAway)
    {
        var number = Number.Of(x);
        if (number.Exponent >= 0)
        {
            return x;
        }

        var unit = BigInteger.One << -number.Exponent;
        var whole = BigInteger.DivRem(number.Significand, unit, out var rest);
        var away = mode switch
        {
            Rounding.NearestEven => 2 * rest > unit || (2 * rest == unit && (tiesAway || !whole.IsEven)),
            Rounding.Up => !number.Negative && !rest.IsZero,
            Rounding.Down => number.Negative && !rest.IsZero,
            _ => false,
        };
        return Exactly(number.Negative, away ? whole + 1 : whole, 0);
    }

    private static void CheckExponent(double x, double fraction, int exponent, int ilogb, double logb)
    {
        Assert.InRange(Math.Abs(fraction), 0.5, Math.BitDecrement(1));
        var (whole, part) = (Number.Of(x), Number.Of(fraction));
        var shift = part.Exponent + exponent - whole.Exponent;
        Assert.Equal(whole.Signed << Math.Max(-shift, 0), part.Signed << Math.Max(shift, 0));
        Assert.Equal(exponent - 1, ilogb);
        Same(exponent - 1, logb);
    }

    private static double Scaled(double x, int n, Format format)
    {
        if (x == 0 || !double.IsFinite(x))
        {
            return x;
        }

        // Exponents beyond this range give the same results as its ends.
        var number = Number.Of(x);
        var exponent = number.Exponent + Math.Clamp(n, -5000, 5000);
        return Reference.Round(number.Negative, number.Significand, 1, exponent, format, Rounding.NearestEven);
    }

    private static CLong CLongOf(long value) =>
        OperatingSystem.IsWindows() ? new CLong((int)value) : new CLong((nint)value);
}
