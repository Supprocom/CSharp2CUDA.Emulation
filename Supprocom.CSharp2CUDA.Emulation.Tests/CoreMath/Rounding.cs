using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

/// <summary>
/// Proves correct rounding against a double reference r whose error is below a margin m = |r| Relative + Absolute:
/// where r - m and r + m round to the same float, the result has to be that float; where they don't,
/// it has to be one of the two, and the input is counted.
/// </summary>
internal static class Rounding
{
    public const int Threads = 4;

    /// <summary>For references of .NET's double functions, which are within a few ulp (2^-52) of the exact value.</summary>
    public const double Library = 1.0 / (1L << 45);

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

    public static void AssertAtEdges(Func<float, float> ported, Func<double, double> reference, double relative = Library, double absolute = 0)
    {
        foreach (var bits in EdgeBits)
        {
            var x = BitConverter.UInt32BitsToSingle(bits);
            var y = ported(x);
            var r = reference(x);
            var (low, high) = Bounds(r, relative, absolute);
            Assert.True(Same(low, y) || Same(high, y), $"input 0x{bits:x8}: got {y:R}, the reference gives {r:R}");
        }
    }

    public static void AssertEveryInput(
        ITestOutputHelper output, Func<float, float> ported, Func<double, double> reference, double relative = Library, double absolute = 0) =>
        AssertEveryInput(output, x =>
        {
            var y = ported(x);
            var (low, high) = Bounds(reference(x), relative, absolute);
            return Judge(y, low, high);
        });

    /// <summary>Runs the check on all 2^32 bit patterns over four threads; the check returns a verdict for each.</summary>
    public static void AssertEveryInput(ITestOutputHelper output, Func<float, Verdict> check)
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
                var verdict = check(BitConverter.UInt32BitsToSingle(start + i));
                if ((verdict & Verdict.Undecided) != Verdict.Decided)
                {
                    blockUndecided++;
                }

                if ((verdict & Verdict.Wrong) != Verdict.Decided)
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

    /// <summary>The floats the two ends of the reference's error interval round to.</summary>
    public static (float Low, float High) Bounds(double reference, double relative, double absolute)
    {
        // an infinite or NaN reference stands for itself
        if (!double.IsFinite(reference))
        {
            return ((float)reference, (float)reference);
        }

        var margin = (Math.Abs(reference) * relative) + absolute;
        return reference == 0 && absolute == 0
            ? ((float)reference, (float)reference)
            : ((float)(reference - margin), (float)(reference + margin));
    }

    public static Verdict Judge(float actual, float low, float high)
    {
        var verdict = BitConverter.SingleToUInt32Bits(low) == BitConverter.SingleToUInt32Bits(high) || float.IsNaN(low)
            ? Verdict.Decided
            : Verdict.Undecided;
        return Same(low, actual) || Same(high, actual) ? verdict : verdict | Verdict.Wrong;
    }
}
