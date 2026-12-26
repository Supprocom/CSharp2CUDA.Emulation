using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Functions.Tests.Special;

public class BesselTests(ITestOutputHelper output)
{
    private static readonly double[] Zeros = [0.0, -0.0];
    private static readonly int[] FarOrders = [2, 3, 5, 10];

    // The double below each zero of the reference in [from, to], by steps of 1/4 and bisection, with its neighbours.
    private static double[] NearZeros(Func<double, BigFloat> exact, double from, double to)
    {
        var found = new List<double>();
        for (var left = from; left < to; left += 0.25)
        {
            var (low, high) = (left, left + 0.25);
            var sign = exact(low).Sign;
            if (sign == exact(high).Sign)
            {
                continue;
            }

            while (Math.BitIncrement(low) < high)
            {
                var middle = low + ((high - low) / 2);
                (low, high) = exact(middle).Sign == sign ? (middle, high) : (low, middle);
            }

            found.AddRange(Samples.Around(low, 4));
        }

        return [.. found];
    }

    private void Check<T>(string name, IEnumerable<T> inputs, Func<T, double> error, double bound = 0.51)
    {
        var (ulps, at) = Samples.Worst(inputs, error);
        output.WriteLine($"{name}: {ulps:F4} ulp at {at}");
        Assert.True(ulps <= bound, $"{name}: {ulps} ulp at {at}");
    }

    // Next to its zeros a function is small: within half an ulp while the power series in three doubles is
    // used, and beyond 25 within an absolute error far inside CUDA's.
    private void CheckZeros(string name, Func<double, BigFloat> exact, Func<double, double> call)
    {
        Check($"{name} at its zeros below 25", NearZeros(exact, 0.5, 25), x => exact(x).Ulps(call(x)));
        var (absolute, at) = Samples.Worst(
            NearZeros(exact, 25, 45).Concat(NearZeros(exact, 1000, 1004)),
            x => Math.Abs((exact(x) - BigFloat.Of(call(x), 200)).ToDouble()));
        output.WriteLine($"{name} at its zeros beyond 25: {absolute:E2} absolute at {at:R}");
        Assert.True(absolute <= 1e-20, $"{name}: {absolute} at {at:R}");
    }

    private void CheckOrder(
        int order, Func<double, double> first, Func<double, double> second, Func<float, float> firstSingle,
        Func<float, float> secondSingle)
    {
        BigFloat First(double x) => SpecialReference.BesselFirst(order, x);
        BigFloat Second(double x) => SpecialReference.BesselSecond(order, x);
        var seed = (ulong)(100 * (order + 1));
        double[] inputs =
        [
            .. Samples.Uniform(seed + 1, 175, 0, 8), .. Samples.Spread(seed + 2, 125, -1074, 5),
            .. Samples.Uniform(seed + 3, 100, 8, 30), .. Samples.Uniform(seed + 4, 50, 30, 1000),
            .. Samples.Spread(seed + 5, 40, 7, 1023), .. Samples.Around(25), .. Samples.Around(8),
            .. Samples.Around(Math.ScaleB(1, -40)), double.Epsilon, double.MaxValue,
        ];
        Check($"j{order}", inputs, x => First(x).Ulps(first(x)));
        Check($"y{order}", inputs, x => Second(x).Ulps(second(x)));

        CheckZeros($"j{order}", First, first);
        CheckZeros($"y{order}", Second, second);

        var floats = inputs.Select(x => (float)x).Where(x => x > 0 && float.IsFinite(x))
            .ToArray();
        Check($"j{order}f", floats, x => First(x).Ulps(firstSingle(x), 23, -126, 127));
        Check($"y{order}f", floats, x => Second(x).Ulps(secondSingle(x), 23, -126, 127));
    }

    [Fact]
    public void OrderZero() => CheckOrder(0, CudaCalls.j0, CudaCalls.y0, CudaFloat.j0f, CudaFloat.y0f);

    [Fact]
    public void OrderOne() => CheckOrder(1, CudaCalls.j1, CudaCalls.y1, CudaFloat.j1f, CudaFloat.y1f);

    [Fact]
    public void HigherOrders()
    {
        int[] orders = [2, 3, 5, 10, 30, 64, 128];
        (int N, double X)[] inputs =
        [
            .. orders.SelectMany(n => Samples.Uniform((ulong)(500 + n), 15, 0, 200)
                .Concat(Samples.Uniform((ulong)(600 + n), 10, 0, 2 * n))
                .Concat(Samples.Spread((ulong)(700 + n), 8, -60, 3))
                .Concat(Samples.Around(n, 2))
                .Select(x => (n, x))),
            .. FarOrders.SelectMany(n => Samples.Spread((ulong)(800 + n), 8, 7, 1023).Select(x => (n, x))),
            (2, double.Epsilon), (2, 1e-200), (3, 1e-105), (200, 3.5), (400, 100), (1200, 100),
        ];
        Check("jn", inputs, p => SpecialReference.BesselFirst(p.N, p.X).Ulps(CudaCalls.jn(p.N, p.X)));
        Check("yn", inputs, p => SpecialReference.BesselSecond(p.N, p.X).Ulps(CudaCalls.yn(p.N, p.X)));
        var floats = inputs.Where(p => (float)p.X > 0 && float.IsFinite((float)p.X)).ToArray();
        Check("jnf", floats, p => SpecialReference.BesselFirst(p.N, (float)p.X)
            .Ulps(CudaFloat.jnf(p.N, (float)p.X), 23, -126, 127));
        Check("ynf", floats, p => SpecialReference.BesselSecond(p.N, (float)p.X)
            .Ulps(CudaFloat.ynf(p.N, (float)p.X), 23, -126, 127));
    }

    // Of all floats from 25 up, these are where |value| is smallest against sqrt(2 / (pi x)), found by a
    // search over every one of them: the hardest inputs for the float forms.
    [Fact]
    public void FloatsNearestTheZeros()
    {
        Check("j0f", [21390802f], x => SpecialReference.BesselFirst(0, x).Ulps(CudaFloat.j0f(x), 23, -126, 127));
        Check("y0f", [154708.52f], x => SpecialReference.BesselSecond(0, x).Ulps(CudaFloat.y0f(x), 23, -126, 127));
        Check("j1f", [3.8645895e28f], x => SpecialReference.BesselFirst(1, x).Ulps(CudaFloat.j1f(x), 23, -126, 127));
        Check("y1f", [7.613945e11f], x => SpecialReference.BesselSecond(1, x).Ulps(CudaFloat.y1f(x), 23, -126, 127));
    }

    [Theory]
    [InlineData(2)]
    [InlineData(10)]
    [InlineData(30)]
    [InlineData(64)]
    [InlineData(128)]
    public void ZerosOfHigherOrders(int n)
    {
        CheckHigherZeros($"j{n}", x => SpecialReference.BesselFirst(n, x), x => CudaCalls.jn(n, x), n);
        CheckHigherZeros($"y{n}", x => SpecialReference.BesselSecond(n, x), x => CudaCalls.yn(n, x), n);
    }

    // The first zeros of an order n lie above n. Next to them the recurrence keeps an absolute error only.
    private void CheckHigherZeros(string name, Func<double, BigFloat> exact, Func<double, double> call, int n)
    {
        var zeros = NearZeros(exact, n + 0.5, n + 22);
        var values = zeros.AsParallel().AsOrdered().WithDegreeOfParallelism(2)
            .Select(x => (X: x, Exact: exact(x), Result: call(x))).ToArray();
        var (absolute, at) = Samples.Worst(
            values, v => Math.Abs((v.Exact - BigFloat.Of(v.Result, 200)).ToDouble()));
        var (ulps, where) = Samples.Worst(values, v => v.Exact.Ulps(v.Result));
        output.WriteLine($"{name} at its zeros: {absolute:E2} absolute at {at.X:R}, {ulps:F1} ulp at {where.X:R}");
        Assert.True(absolute <= 1e-20, $"{name}: {absolute} at {at.X:R}");
    }

    [Fact]
    public void ModifiedOrders()
    {
        double[] inputs =
        [
            .. Samples.Spread(901, 200, -1074, 9), .. Samples.Uniform(902, 200, 0, 25),
            .. Samples.Uniform(903, 150, 25, 714), .. Samples.Around(25), .. Samples.Around(713.987),
            .. Samples.Around(713.986), double.Epsilon,
        ];
        Check("cyl_bessel_i0", inputs, x => SpecialReference.ModifiedBessel(0, x).Ulps(CudaCalls.cyl_bessel_i0(x)));
        Check("cyl_bessel_i1", inputs, x => SpecialReference.ModifiedBessel(1, x).Ulps(CudaCalls.cyl_bessel_i1(x)));
        var floats = inputs.Select(x => (float)x).Where(x => x is > 0 and < 100)
            .ToArray();
        Check("cyl_bessel_i0f", floats,
            x => SpecialReference.ModifiedBessel(0, x).Ulps(CudaFloat.cyl_bessel_i0f(x), 23, -126, 127));
        Check("cyl_bessel_i1f", floats,
            x => SpecialReference.ModifiedBessel(1, x).Ulps(CudaFloat.cyl_bessel_i1f(x), 23, -126, 127));
    }

    [Fact]
    public void ModifiedSpecialValues()
    {
        var infinity = double.PositiveInfinity;
        Assert.Equal(1, CudaCalls.cyl_bessel_i0(0));
        Assert.Equal(1, CudaCalls.cyl_bessel_i0(-0.0));
        Assert.Equal(infinity, CudaCalls.cyl_bessel_i0(-infinity));
        Assert.Equal(infinity, CudaCalls.cyl_bessel_i0(infinity));
        AssertBits(0.0, CudaCalls.cyl_bessel_i1(0));
        AssertBits(-0.0, CudaCalls.cyl_bessel_i1(-0.0));
        Assert.Equal(infinity, CudaCalls.cyl_bessel_i1(infinity));
        Assert.Equal(-infinity, CudaCalls.cyl_bessel_i1(-infinity));
        Assert.Equal(infinity, CudaCalls.cyl_bessel_i0(1e300));
        Assert.Equal(-infinity, CudaCalls.cyl_bessel_i1(-800));
        Assert.Equal(-CudaCalls.cyl_bessel_i1(3), CudaCalls.cyl_bessel_i1(-3));
        AssertNaN(CudaCalls.cyl_bessel_i0(double.NaN), CudaCalls.cyl_bessel_i1(double.NaN));
    }

    [Fact]
    public void FirstKindSpecialValues()
    {
        var infinity = double.PositiveInfinity;
        Assert.Equal(1, CudaCalls.j0(-0.0));
        AssertBits(0.0, CudaCalls.j0(-infinity));
        AssertBits(0.0, CudaCalls.j0(infinity));
        AssertBits(0.0, CudaCalls.j1(0));
        AssertBits(-0.0, CudaCalls.j1(-0.0));
        AssertBits(0.0, CudaCalls.j1(infinity));
        AssertBits(-0.0, CudaCalls.j1(-infinity));
        Assert.Equal(CudaCalls.j0(3), CudaCalls.j0(-3));
        Assert.Equal(-CudaCalls.j1(30), CudaCalls.j1(-30));
        Assert.Equal(-CudaCalls.jn(3, 2), CudaCalls.jn(3, -2));
        Assert.Equal(CudaCalls.jn(4, 2), CudaCalls.jn(4, -2));
        AssertBits(0.0, CudaCalls.jn(5, infinity));
        AssertBits(0.0, CudaCalls.jn(5, 0));
        Assert.Equal(1, CudaCalls.jn(0, 0));
        AssertBits(-0.0, CudaCalls.jn(1, -0.0));
        AssertBits(0.0, CudaCalls.jn(int.MaxValue, 1000));
        AssertNaN(CudaCalls.jn(-1, 1), CudaCalls.jn(2, double.NaN), CudaCalls.jn(-5, 0), CudaCalls.j0(double.NaN), CudaCalls.j1(double.NaN));
    }

    [Fact]
    public void SecondKindSpecialValues()
    {
        var infinity = double.PositiveInfinity;
        foreach (var x in Zeros)
        {
            Assert.Equal(-infinity, CudaCalls.y0(x));
            Assert.Equal(-infinity, CudaCalls.y1(x));
            Assert.Equal(-infinity, CudaCalls.yn(0, x));
            Assert.Equal(-infinity, CudaCalls.yn(7, x));
        }

        AssertNaN(CudaCalls.y0(-1), CudaCalls.y1(-double.Epsilon), CudaCalls.yn(2, -infinity), CudaCalls.yn(-1, 1), CudaCalls.y0(double.NaN));
        AssertNaN(CudaCalls.y1(double.NaN), CudaCalls.yn(2, double.NaN));
        AssertBits(0.0, CudaCalls.y0(infinity));
        AssertBits(0.0, CudaCalls.y1(infinity));
        AssertBits(0.0, CudaCalls.yn(3, infinity));
        Assert.Equal(-infinity, CudaCalls.y1(double.Epsilon));
        Assert.Equal(-infinity, CudaCalls.yn(2, 1e-200));
        Assert.Equal(-infinity, CudaCalls.yn(int.MaxValue, 1));
        Assert.Equal(-infinity, CudaCalls.yn(1000, 3));
        Assert.Equal(float.NegativeInfinity, CudaFloatFtz.y0f(float.Epsilon));
        Assert.Equal(0, CudaFloatFtz.j1f(float.Epsilon));
        Assert.Equal(0, CudaFloatFtz.jnf(2, 1e-22f));
        Assert.NotEqual(0, CudaFloat.jnf(2, 1e-22f));
        Assert.Equal(1, CudaFloatFtz.j0f(float.Epsilon));
    }

    private static void AssertBits(double expected, double actual) =>
        Assert.Equal(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(actual));

    private static void AssertNaN(params double[] values) => Assert.All(values, x => Assert.True(double.IsNaN(x)));
}
