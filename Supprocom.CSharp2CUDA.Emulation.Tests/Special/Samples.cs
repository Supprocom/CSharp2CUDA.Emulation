namespace Supprocom.CSharp2CUDA.Emulation.Tests.Special;

/// <summary>Fixed-seed inputs, and the largest error over them.</summary>
internal static class Samples
{
    /// <summary>Random doubles with exponents spread evenly over [from, to].</summary>
    public static IEnumerable<double> Spread(ulong seed, int count, int from, int to) =>
        Inputs.Random(seed, count).Select(bits => Math.ScaleB(
            1 + ((bits & 0xF_FFFF_FFFF_FFFF) * Math.ScaleB(1, -52)),
            from + (int)((bits >>> 52) % (ulong)(to - from + 1))));

    /// <summary>Random doubles spread evenly over [from, to).</summary>
    public static IEnumerable<double> Uniform(ulong seed, int count, double from, double to) =>
        Inputs.Random(seed, count).Select(bits => from + ((to - from) * ((bits >>> 11) * Math.ScaleB(1, -53))));

    /// <summary>A value with its neighbours on both sides.</summary>
    public static IEnumerable<double> Around(double x, int steps = 3)
    {
        var low = x;
        var high = x;
        yield return x;
        for (var i = 0; i < steps; i++)
        {
            low = Math.BitDecrement(low);
            high = Math.BitIncrement(high);
            yield return low;
            yield return high;
        }
    }

    public static IEnumerable<double> BothSigns(this IEnumerable<double> values) =>
        values.SelectMany(x => new[] { x, -x });

    /// <summary>The largest of the errors, and the input where it is.</summary>
    public static (double Ulps, T At) Worst<T>(IEnumerable<T> inputs, Func<T, double> error) =>
        inputs.AsParallel().WithDegreeOfParallelism(2)
            .Select(x => (Ulps: error(x), At: x))
            .Aggregate((a, b) => b.Ulps > a.Ulps ? b : a);
}
