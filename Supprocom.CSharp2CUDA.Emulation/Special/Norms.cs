namespace Supprocom.CSharp2CUDA.Emulation.Special;

// Euclidean lengths and their reciprocals. In double, the coordinates are scaled by a power of two, so
// that no square overflows or vanishes, and the squares are summed in double-double. In float, a double
// holds every square exactly and needs no scaling.
internal static class Norms
{
    public static double Norm(ReadOnlySpan<double> p)
    {
        var largest = Largest(p);
        if (largest == 0 || !double.IsFinite(largest))
        {
            return largest;
        }

        var exponent = Math.ILogB(largest);
        return new Scaled(Length(p, exponent), exponent).ToDouble();
    }

    public static double ReciprocalNorm(ReadOnlySpan<double> p)
    {
        var largest = Largest(p);
        if (largest == 0 || !double.IsFinite(largest))
        {
            return 1 / largest;
        }

        var exponent = Math.ILogB(largest);
        return new Scaled(DoubleWord.Of(1) / Length(p, exponent), -exponent).ToDouble();
    }

    public static float Norm(ReadOnlySpan<float> p, bool flush = false) => (float)Math.Sqrt(SumOfSquares(p, flush));

    public static float ReciprocalNorm(ReadOnlySpan<float> p, bool flush = false) =>
        (float)(1 / Math.Sqrt(SumOfSquares(p, flush)));

    // The largest magnitude; +infinity if any coordinate is infinite, otherwise NaN if any is a NaN.
    private static double Largest(ReadOnlySpan<double> p)
    {
        var largest = 0.0;
        var infinite = false;
        foreach (ref readonly var x in p)
        {
            infinite |= double.IsInfinity(x);
            largest = Math.Max(largest, Math.Abs(x));
        }

        return infinite ? double.PositiveInfinity : largest;
    }

    // The length of p / 2^exponent.
    private static DoubleWord Length(ReadOnlySpan<double> p, int exponent)
    {
        // Two steps, as 2^-exponent itself may be outside the range of a double.
        var first = Scaled.PowerOfTwo(-exponent / 2);
        var second = Scaled.PowerOfTwo(-exponent - (-exponent / 2));
        var sum = DoubleWord.Of(0);
        foreach (ref readonly var x in p)
        {
            var scaled = x * first * second;
            sum += DoubleWord.Product(scaled, scaled);
        }

        return DoubleWord.Sqrt(sum);
    }

    // With flush, a denormal coordinate counts as zero.
    private static double SumOfSquares(ReadOnlySpan<float> p, bool flush)
    {
        var sum = 0.0;
        var infinite = false;
        foreach (ref readonly var x in p)
        {
            infinite |= float.IsInfinity(x);
            var value = flush ? CudaFloatFtz.Flush(x) : x;
            sum += (double)value * value;
        }

        return infinite ? double.PositiveInfinity : sum;
    }
}
