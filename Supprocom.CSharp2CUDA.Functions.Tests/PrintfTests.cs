using System.Globalization;
using System.Runtime.InteropServices;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

[CollectionDefinition("Console", DisableParallelization = true)]
[Collection("Console")]
public sealed class PrintfTests
{
    [Fact]
    public void P1SignedAndUnsignedIntegers() =>
        AssertOutput("%d %i %u", [-5, 7, 4294967295u], "-5 7 4294967295", 3);

    [Fact]
    public void P2HexAndOctal() =>
        AssertOutput("%x %X %o", [-1, 255, 8], "ffffffff FF 10", 3);

    [Fact]
    public void P3WidthAndPrecisionFixed() =>
        AssertOutput("[%5.2f]", [3.14159], "[ 3.14]", 1);

    [Fact]
    public void P3UsesDecimalPointUnderGermanCulture()
    {
        var previous = CultureInfo.CurrentCulture;
        CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("de-DE");
        try
        {
            AssertOutput("[%5.2f]", [3.14159], "[ 3.14]", 1);
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }
    }

    [Fact]
    public void P4RoundsBinaryValuesToNearestEven() =>
        AssertOutput("%.2f %.2f %.2f %.0f %.0f", [0.125, 0.375, 2.675, 0.5, 2.5], "0.12 0.38 2.67 0 2", 5);

    [Fact]
    public void P5Characters() =>
        AssertOutput("%c%c%c", [67, 117, 100], "Cud", 3);

    [Fact]
    public void P6PercentAndStrings() =>
        AssertOutput("100%% %5s|%-5s|%.2s", ["ab", "cd", "efgh"], "100%    ab|cd   |ef", 3);

    [Fact]
    public void P7ScientificNotation() =>
        AssertOutput("%e %E", [1234.5, -0.000012345], "1.234500e+03 -1.234500E-05", 2);

    [Fact]
    public void P8GeneralNotation() =>
        AssertOutput("%g %g %g %g %g", [100000.0, 1000000.0, 0.0001, 0.00001, 1.0 / 3.0], "100000 1e+06 0.0001 1e-05 0.333333", 5);

    [Fact]
    public void P9InfinitiesAndNegativeZero() =>
        AssertOutput("%f %f %F %f", [double.PositiveInfinity, double.NegativeInfinity, double.PositiveInfinity, -0.0], "inf -inf INF -0.000000", 4);

    [Fact]
    public void P10FlagsAndAlternateForms() =>
        AssertOutput("%+d % d %05d %-4d| %#x %#o", [5, 5, -42, 7, 255, 8], "+5  5 -0042 7   | 0xff 010", 6);

    [Fact]
    public void P11LongLongIntegers() =>
        AssertOutput("%lld %llu %llx", [long.MinValue, ulong.MaxValue, 1UL << 40], "-9223372036854775808 18446744073709551615 10000000000", 3);

    [Fact]
    public void P12ShortAndByteLengthModifiers() =>
        AssertOutput("%hd %hhu %hhd", [70000, 257, 200], "4464 1 -56", 3);

    [Fact]
    public void P13DynamicWidthAndPrecision() =>
        AssertOutput("%*d|%.*f|%-*d|", [6, 42, 3, 1.0, -6, 9], "    42|1.000|9     |", 6);

    [Fact]
    public void P14HexFloatingPoint() =>
        AssertOutput("%a %A", [1.0, -2.5], "0x1p+0 -0X1.4P+1", 2);

    [Fact]
    public void P14HexFloatingPointRoundsTiesToEvenAtPrecisionZero() =>
        AssertOutput(
            "%.0a %.0a %.0a %.0a %.0a %.0a",
            [1.5, 3.0, 0.75, 1.25, 1.75, 2.5],
            "0x1p+1 0x1p+2 0x1p+0 0x1p+0 0x1p+1 0x1p+1",
            6);

    // 2^-1023 is half of the smallest normal number: its leading digit is 0, which is even, so it stays.
    [Fact]
    public void P14HexFloatingPointRoundsASubnormalTieToEven() =>
        AssertOutput("%.0a", [BitConverter.Int64BitsToDouble(0x0008000000000000)], "0x0p-1022", 1);

    [Fact]
    public void P14HexFloatingPointRoundsTiesToEvenAtPrecisionOne() =>
        AssertOutput("%.1a %.1a", [1.03125, 1.09375], "0x1.0p+0 0x1.2p+0", 2);

    [Fact]
    public void P15FloatAndDoubleExactSignificantDigits() =>
        AssertOutput("%.9g %.17g", [0.1f, 0.1], "0.100000001 0.10000000000000001", 2);

    [Fact]
    public void P16LargeExactFixedValue() =>
        AssertOutput("%f", [1e22], "10000000000000000000000.000000", 1);

    [Fact]
    public void P17LiteralTextWithoutArguments() =>
        AssertOutput("hi", [], "hi", 0);

    [Fact]
    public void P18MissingArgumentPrintsSpecifierLiterally() =>
        AssertOutput("%d %d", [1], "1 %d", 1);

    [Fact]
    public void P19LimitsArgumentsToThirtyTwo()
    {
        var format = string.Concat(Enumerable.Repeat("%d,", 33));
        var args = Enumerable.Range(1, 33).Cast<object?>().ToArray();
        var expected = string.Concat(Enumerable.Range(1, 32).Select(n => $"{n},")) + "%d,";
        AssertOutput(format, args, expected, 32);
    }

    [Fact]
    public void P20NullFormatPrintsNothingAndReturnsMinusOne() =>
        AssertOutput(null, [], string.Empty, -1);

    [Fact]
    public void P21NullStringArgumentPrintsNullMarker()
    {
        var (text, returned) = Capture(() => printf("%s", null));
        Assert.Equal("(null)", text);
        Assert.Equal(1, returned);
    }

    [Fact]
    public void KernelFourThreadsFlushCompleteLinesAtLaunchEnd()
    {
        var outs = new int[4];
        var (text, _) = Capture(() =>
        {
            launch(1, 4, () =>
            {
                outs[threadIdx.x] = printf("t=%d v=%.1f\n", threadIdx.x, threadIdx.x * 0.5f);
            });
            return 0;
        });

        var lines = text.Split('\n', StringSplitOptions.RemoveEmptyEntries).Order(StringComparer.Ordinal).ToArray();
        Assert.Equal(["t=0 v=0.0", "t=1 v=0.5", "t=2 v=1.0", "t=3 v=1.5"], lines);
        Assert.Equal([2, 2, 2, 2], outs);
    }

    [Fact]
    public void LaunchWithSixtyFourThreadsKeepsEveryLineWhole()
    {
        var (text, _) = Capture(() =>
        {
            launch(1, 64, () => _ = printf("thread=%02u value=%u\n", threadIdx.x, threadIdx.x * 3u));
            return 0;
        });

        var actual = text.Split('\n', StringSplitOptions.RemoveEmptyEntries).Order(StringComparer.Ordinal).ToArray();
        var expected = Enumerable.Range(0, 64)
            .Select(i => $"thread={i:00} value={i * 3}")
            .Order(StringComparer.Ordinal)
            .ToArray();
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void BufferedOutputStillFlushesWhenLaunchThrows()
    {
        using var writer = new StringWriter(CultureInfo.InvariantCulture);
        var previous = Console.Out;
        Console.SetOut(writer);
        try
        {
            Assert.Throws<InvalidOperationException>(() =>
                launch(1, 1, () =>
                {
                    _ = printf("before-trap\n");
                    __trap();
                }));
        }
        finally
        {
            Console.SetOut(previous);
        }

        Assert.Equal("before-trap\n", writer.ToString());
    }

    [Fact]
    public void InvalidArgumentTypeThrowsAndPrintsNothing()
    {
        var (text, _) = Capture(() =>
        {
            var error = Assert.Throws<ArgumentException>(() => printf("%d", 1.5));
            Assert.Equal("args", error.ParamName);
            return 0;
        });

        Assert.Equal(string.Empty, text);
    }

    [Fact]
    public void SupportsPointersCLongSizeModifiersAndZeroPadHexFloat()
    {
        AssertOutput(
            "%p %p %ld %lu %zd %td %jd %012a %#o %s",
            [(nint)0, (nuint)0x2a, new CLong(-7), new CULong(9), (nint)(-3), (nuint)4, -5L, -2.5, 0, "ok"],
            "(nil) 0x2a -7 9 -3 4 -5 -0x0001.4p+1 0 ok",
            10);
    }

    [Fact]
    public void HandlesSmallIntegerPromotionsBooleansCharsAndNan()
    {
        AssertOutput("%d %d %d %d %d %c", [(sbyte)(-2), (byte)3, (short)(-4), (ushort)5, true, 'Z'], "-2 3 -4 5 1 Z", 6);
        var (nanText, returned) = Capture(() => printf("%f %F", double.NaN, double.NaN));
        Assert.Equal(2, returned);
        var parts = nanText.Split(' ');
        Assert.Equal(2, parts.Length);
        Assert.True(parts[0] is "nan" or "-nan");
        Assert.True(parts[1] is "NAN" or "-NAN");
    }

    [Fact]
    public void OutputOfALaunchAfterAHostEventArrivesInOrder()
    {
        var (text, _) = Capture(() =>
        {
            Assert.Equal(0, cudaEventCreateWithFlags(out var created, cudaEventDisableTiming));
            _ = printf("host-before\n");
            launch(1, 1, () => _ = printf("kernel\n"));
            _ = printf("host-after\n");
            return cudaEventDestroy(created);
        });

        Assert.Equal("host-before\nkernel\nhost-after\n", text);
    }

    [Fact]
    public void OutputAfterAnEventInsideAClusterLaunchArrives()
    {
        var (text, _) = Capture(() =>
        {
            launchCluster(1, 1, new dim3(1), () =>
            {
                _ = printf("first\n");
                _ = cudaEventCreateWithFlags(out var created, cudaEventDisableTiming);
                _ = printf("second\n");
                _ = cudaEventDestroy(created);
            });
            return 0;
        });

        Assert.Equal("first\nsecond\n", text);
    }

    private static void AssertOutput(string? format, object?[] args, string expectedText, int expectedReturn)
    {
        var (text, returned) = Capture(() => printf(format, args));
        Assert.Equal(expectedText, text);
        Assert.Equal(expectedReturn, returned);
    }

    private static (string Text, int Returned) Capture(Func<int> action)
    {
        using var writer = new StringWriter(CultureInfo.InvariantCulture);
        var previous = Console.Out;
        Console.SetOut(writer);
        try
        {
            var returned = action();
            return (writer.ToString(), returned);
        }
        finally
        {
            Console.SetOut(previous);
        }
    }
}
