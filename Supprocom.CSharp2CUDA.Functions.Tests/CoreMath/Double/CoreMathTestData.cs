using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

// What the tests of the CORE-MATH ports share.
internal static class CoreMathTestData
{
    // Each line of Data/<name>.txt: the arguments and the results of CORE-MATH's C function, as the bits
    // in hex. The first lines are edge values and the neighbours of the port's thresholds, the rest are
    // CORE-MATH's hard cases.
    internal static void AssertFileResults(string name, int arguments, Func<string, double, double, double[]> call)
    {
        var wrong = new List<string>();
        var count = 0;
        var path = Path.Combine(AppContext.BaseDirectory, "CoreMath", "Double", "Data", name + ".txt");
        foreach (var line in File.ReadLines(path))
        {
            var values = line.Split(' ').Select(Parse).ToArray();
            var results = call(name, values[0], arguments == 2 ? values[1] : 0);
            for (var i = 0; i < results.Length; i++)
            {
                if (!Same(values[arguments + i], results[i]))
                {
                    wrong.Add($"{line}: got {BitConverter.DoubleToUInt64Bits(results[i]):x16}");
                }
            }

            count++;
        }

        Assert.Empty(wrong);
        Assert.InRange(count, 1000, int.MaxValue);
    }

    internal static ulong Next(IEnumerator<ulong> random) =>
        random.MoveNext() ? random.Current : throw new InvalidOperationException("Too few random numbers.");

    internal static double Uniform(ulong random, double low, double high) =>
        low + ((high - low) * (random >> 11) / (1UL << 53));

    // A signed magnitude between 2^low and 2^high, spread evenly over the binary exponents.
    internal static double Magnitude(ulong random, ulong other, int low, int high)
    {
        var value = Math.ScaleB(1 + ((double)(random >> 12) / (1UL << 52)), low + (int)(other % (ulong)(high - low)));
        return (random & 1) == 0 ? value : -value;
    }

    // Adjacent doubles have adjacent ordinals.
    internal static long Ordinal(double value)
    {
        var bits = BitConverter.DoubleToInt64Bits(value);
        return bits >= 0 ? bits : -(bits & long.MaxValue);
    }

    // Equal bits; any NaN equals any NaN.
    internal static bool Same(double expected, double result) =>
        double.IsNaN(expected)
            ? double.IsNaN(result)
            : BitConverter.DoubleToInt64Bits(expected) == BitConverter.DoubleToInt64Bits(result);

    private static double Parse(string hex) =>
        BitConverter.UInt64BitsToDouble(ulong.Parse(hex, NumberStyles.HexNumber, CultureInfo.InvariantCulture));
}
