using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

/// <summary>
/// Proves correct rounding against a double reference r whose relative error is below a margin m:
/// where r(1-m) and r(1+m) round to the same float, the result has to be that float; where they don't,
/// it has to be one of the two, and the input is counted.
/// </summary>
internal static class Rounding
{
    public const int Threads = 4;

    /// <summary>Zeros, ones, the ends of the denormal and normal ranges, infinities and NaNs, with both signs.</summary>
    public static uint[] EdgeBits { get; } =
    [
        .. new uint[] { 0, 1, 2, 0x007FFFFF, 0x00800000, 0x3F7FFFFF, 0x3F800000, 0x3F800001, 0x7F7FFFFF, 0x7F800000, 0x7F800001, 0x7FC00000 }
            .SelectMany(bits => new[] { bits, bits | 0x80000000 }),
    ];

    public static bool Same(float expected, float actual) =>
        BitConverter.SingleToUInt32Bits(expected) == BitConverter.SingleToUInt32Bits(actual)
        || (float.IsNaN(expected) && float.IsNaN(actual));

    /// <summary>Each written input has to give the written result, the sign of a zero included.</summary>
    public static void AssertValues(Func<float, float> ported, params (float Input, float Expected)[] cases)
    {
        foreach (var (input, expected) in cases)
        {
            var actual = ported(input);
            Assert.True(Same(expected, actual), $"input {input:R}: got {actual:R}, expected {expected:R}");
        }
    }

    /// <summary>The edge inputs, and each threshold of the port with its neighbours and their negatives.</summary>
    public static void AssertAtEdges(Func<float, float> ported, Func<double, double> reference, double margin, params uint[] thresholds)
    {
        var inputs = EdgeBits.Concat(thresholds.SelectMany(t => new[] { t - 1, t, t + 1 }).SelectMany(t => new[] { t, t ^ 0x80000000 }));
        foreach (var bits in inputs)
        {
            var x = BitConverter.UInt32BitsToSingle(bits);
            var y = ported(x);
            var r = reference(x);
            var low = (float)(r * (1 - margin));
            var high = (float)(r * (1 + margin));
            Assert.True(Same(low, y) || Same(high, y), $"input 0x{bits:x8}: got {y:R}, the reference gives {r:R}");
        }
    }

    public static void AssertEveryInput(ITestOutputHelper output, Func<float, float> ported, Func<double, double> reference, double margin)
    {
        long wrong = 0;
        long undecided = 0;
        long firstWrong = -1;
        Parallel.For(0, 1 << 12, new ParallelOptions { MaxDegreeOfParallelism = Threads }, block =>
        {
            long blockWrong = 0;
            long blockUndecided = 0;
            var start = (uint)block << 20;
            for (var i = 0u; i < 1u << 20; i++)
            {
                var x = BitConverter.UInt32BitsToSingle(start + i);
                var y = ported(x);
                var r = reference(x);
                var low = (float)(r * (1 - margin));
                var high = (float)(r * (1 + margin));
                if (BitConverter.SingleToUInt32Bits(low) != BitConverter.SingleToUInt32Bits(high) && !float.IsNaN(low))
                {
                    blockUndecided++;
                }

                if (!Same(low, y) && !Same(high, y))
                {
                    blockWrong++;
                    Interlocked.CompareExchange(ref firstWrong, start + i, -1);
                }
            }

            Interlocked.Add(ref wrong, blockWrong);
            Interlocked.Add(ref undecided, blockUndecided);
        });

        output.WriteLine($"inputs where the reference doesn't decide the rounding: {undecided}");
        Assert.True(wrong == 0, $"{wrong} wrong results, the first seen at input 0x{firstWrong:x8}");
    }
}
