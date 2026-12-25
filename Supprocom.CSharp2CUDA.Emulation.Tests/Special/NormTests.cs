using System.Globalization;
using System.Numerics;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.Special;

public class NormTests(ITestOutputHelper output)
{
    private const int Precision = 200;
    private const int Cases = 500;

    // Vectors of the given length with coordinates of nearly equal or far apart exponents, all over the range.
    private static double[][] Vectors(int length, ulong seed, int lowest, int highest)
    {
        var spread = new[] { 1, 5, 30, 600 };
        var bits = Inputs.Random(seed, Cases * (length + 1)).ToArray();
        return
        [
            .. Enumerable.Range(0, Cases).Select(i =>
            {
                var top = lowest + (int)(bits[i * (length + 1)] % (ulong)(highest - lowest + 1));
                var width = spread[bits[i * (length + 1)] >>> 62];
                return Enumerable.Range(1, length).Select(k =>
                {
                    var b = bits[(i * (length + 1)) + k];
                    var value = Math.ScaleB(
                        1 + ((b & 0xF_FFFF_FFFF_FFFF) * Math.ScaleB(1, -52)),
                        Math.Max(top - (int)((b >>> 52) % (ulong)width), lowest));
                    return b >>> 63 == 0 ? value : -value;
                }).ToArray();
            }),
        ];
    }

    private static BigFloat Length(IEnumerable<double> p)
    {
        var sum = SpecialReference.Int(0, Precision);
        foreach (var x in p)
        {
            var value = BigFloat.Of(x, Precision);
            sum += value * value;
        }

        return sum.Sqrt();
    }

    private static BigFloat Inverse(BigFloat x) => SpecialReference.Int(1, Precision) / x;

    private static double Single(BigFloat expected, float result) => expected.Ulps(result, 23, -126, 127);

    private void Check(string name, double[][] vectors, Func<double[], double> call, bool reciprocal)
    {
        var (ulps, at) = Samples.Worst(vectors, p =>
        {
            var length = Length(p);
            var expected = reciprocal ? Inverse(length) : length;
            return expected.Ulps(call(p));
        });
        output.WriteLine($"{name}: {ulps:F4} ulp at {string.Join(", ", at.Select(x => x.ToString("R", CultureInfo.InvariantCulture)))}");
        Assert.True(ulps <= 0.51, $"{name}: {ulps} ulp");
    }

    [Fact]
    public void DoubleNorms()
    {
        foreach (var (lowest, highest) in new[] { (-1074, 1023), (-1074, -1010), (990, 1023) })
        {
            Check("norm3d", Vectors(3, 1, lowest, highest), p => CudaCalls.norm3d(p[0], p[1], p[2]), reciprocal: false);
            Check("norm4d", Vectors(4, 2, lowest, highest), p => CudaCalls.norm4d(p[0], p[1], p[2], p[3]), reciprocal: false);
            Check("rhypot", Vectors(2, 3, lowest, highest), p => CudaCalls.rhypot(p[0], p[1]), reciprocal: true);
            Check("rnorm3d", Vectors(3, 4, lowest, highest), p => CudaCalls.rnorm3d(p[0], p[1], p[2]), reciprocal: true);
            Check("rnorm4d", Vectors(4, 5, lowest, highest), p => CudaCalls.rnorm4d(p[0], p[1], p[2], p[3]), reciprocal: true);
        }

        Check("norm", Vectors(17, 6, -40, 40), p => CudaCalls.norm(p.Length, p), reciprocal: false);
        Check("rnorm", Vectors(17, 7, -40, 40), p => CudaCalls.rnorm(p.Length, p), reciprocal: true);
    }

    [Fact]
    public void FloatNorms()
    {
        var vectors = Vectors(4, 8, -149, 127).Select(p => p.Select(x => (float)x).ToArray())
            .Where(p => p.All(float.IsFinite));
        var (norm, reciprocal) = (0.0, 0.0);
        foreach (var f in vectors)
        {
            var (two, three, four) = (Length([f[0], f[1]]), Length([f[0], f[1], f[2]]), Length(f.Select(x => (double)x)));
            norm = Math.Max(norm, Single(three, CudaFloat.norm3df(f[0], f[1], f[2])));
            norm = Math.Max(norm, Single(four, CudaFloat.norm4df(f[0], f[1], f[2], f[3])));
            norm = Math.Max(norm, Single(four, CudaFloat.normf(4, f)));
            reciprocal = Math.Max(reciprocal, Single(Inverse(two), CudaFloat.rhypotf(f[0], f[1])));
            reciprocal = Math.Max(reciprocal, Single(Inverse(three), CudaFloat.rnorm3df(f[0], f[1], f[2])));
            reciprocal = Math.Max(reciprocal, Single(Inverse(four), CudaFloat.rnorm4df(f[0], f[1], f[2], f[3])));
            reciprocal = Math.Max(reciprocal, Single(Inverse(four), CudaFloat.rnormf(4, f)));
        }

        output.WriteLine($"normf: {norm:F4} ulp, rnormf: {reciprocal:F4} ulp");
        Assert.True(norm <= 0.51 && reciprocal <= 0.51);
    }

    [Fact]
    public void SpecialValues()
    {
        var infinity = double.PositiveInfinity;
        Assert.Equal(infinity, CudaCalls.norm3d(double.NaN, -infinity, 1));
        Assert.Equal(infinity, CudaCalls.norm4d(1, double.NaN, 2, infinity));
        Assert.Equal(infinity, CudaCalls.norm(3, [double.NaN, infinity, 1]));
        Assert.True(double.IsNaN(CudaCalls.norm3d(1, double.NaN, 1)));
        Assert.True(double.IsNaN(CudaCalls.norm4d(1, 1, 1, double.NaN)));
        AssertZero(CudaCalls.norm3d(-0.0, 0, -0.0));
        AssertZero(CudaCalls.norm4d(-0.0, -0.0, -0.0, -0.0));
        AssertZero(CudaCalls.rhypot(infinity, double.NaN));
        AssertZero(CudaCalls.rhypot(double.NaN, -infinity));
        AssertZero(CudaCalls.rnorm3d(double.NaN, infinity, 0));
        AssertZero(CudaCalls.rnorm4d(0, 0, -infinity, double.NaN));
        Assert.Equal(infinity, CudaCalls.rhypot(-0.0, -0.0));
        Assert.Equal(infinity, CudaCalls.rnorm3d(-0.0, 0, -0.0));
        Assert.Equal(infinity, CudaCalls.rnorm4d(-0.0, -0.0, -0.0, -0.0));
        Assert.True(double.IsNaN(CudaCalls.rhypot(double.NaN, 1)));
        Assert.True(double.IsNaN(CudaCalls.rnorm3d(1, double.NaN, 1)));
        Assert.Equal(infinity, CudaCalls.norm4d(double.MaxValue, double.MaxValue, 0, 0));
        Assert.Equal(double.Epsilon, CudaCalls.norm3d(double.Epsilon, 0, 0));
        Assert.Equal(infinity, CudaCalls.rhypot(double.Epsilon, 0));
        Assert.Equal(3, CudaCalls.norm(2, [3, 0, 4]));
        AssertZero(CudaCalls.norm(0, []));
        Assert.Equal(float.PositiveInfinity, CudaFloat.norm3df(float.NaN, float.PositiveInfinity, 0));
        Assert.Equal(float.PositiveInfinity, CudaFloat.rnorm3df(0, -0f, 0));
        Assert.True(float.IsNaN(CudaFloat.rhypotf(float.NaN, 1)));
        Assert.Equal(float.Epsilon, CudaFloat.norm3df(float.Epsilon, 0, 0));
        Assert.Equal(0, CudaFloatFtz.norm3df(float.Epsilon, -float.Epsilon, 0));
        Assert.Equal(float.PositiveInfinity, CudaFloatFtz.rhypotf(float.Epsilon, 0));
        Assert.Equal(0, CudaFloatFtz.normf(1, [float.Epsilon]));
        Assert.Equal(float.PositiveInfinity, CudaFloatFtz.rnormf(1, [float.Epsilon]));
        Assert.Equal(0, CudaFloatFtz.rhypotf(float.MaxValue, float.MaxValue));
    }

    private static void AssertZero(double x) => Assert.Equal(0L, BitConverter.DoubleToInt64Bits(x));
}
