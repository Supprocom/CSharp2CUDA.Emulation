using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;
using static Supprocom.CSharp2CUDA.Functions.Tests.Reference;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class AtomicFloatTests
{
    private const float SmallestNormal = 1.1754944E-38f;

    [Theory]
    [InlineData(1f, 2f, 3f)]
    [InlineData(1e-40f, 1e-40f, 0f)]
    [InlineData(1e-40f, 1f, 1f)]
    [InlineData(1f, -1e-40f, 1f)]
    [InlineData(-1e-40f, -1e-40f, -0f)]
    [InlineData(SmallestNormal, -1.5f * SmallestNormal, -0f)]
    [InlineData(float.NaN, 1f, float.NaN)]
    [InlineData(float.PositiveInfinity, float.NegativeInfinity, float.NaN)]
    [InlineData(float.MaxValue, float.MaxValue, float.PositiveInfinity)]
    public void FloatOnGlobalMemoryFlushesDenormals(float before, float value, float after)
    {
        var memory = before;

        Same(before, atomicAdd(ref memory, value));
        Same(after, memory);
    }

    [Theory]
    [InlineData(1, 2, 3)]
    [InlineData(1e-320, 1e-320, 2e-320)]
    [InlineData(double.NaN, 1, double.NaN)]
    [InlineData(double.MaxValue, double.MaxValue, double.PositiveInfinity)]
    public void DoubleKeepsDenormals(double before, double value, double after)
    {
        var memory = before;

        Same(before, atomicAdd(ref memory, value));
        Same(after, memory);
    }

    [Fact]
    public void NoAdditionIsLostBetweenThreads()
    {
        var single = 0f;
        var wide = 0.0;

        Parallel.For(0, 4, new ParallelOptions { MaxDegreeOfParallelism = 4 }, _ =>
        {
            for (var i = 0; i < 100_000; i++)
            {
                atomicAdd(ref single, 1f);
                atomicAdd(ref wide, 1.0);
            }
        });

        Assert.Equal(400_000f, single);
        Assert.Equal(400_000.0, wide);
    }

    [Fact]
    public void FloatOnSharedMemoryKeepsDenormals()
    {
        var seen = (Old: 0f, Sum: 0f, Global: 0f);
        var global = 1e-40f;

        CudaCalls.launch(1, 1, () =>
        {
            var memory = CudaCalls.sharedArray<float>("memory", 1);
            memory[0] = 1e-40f;
            var old = atomicAdd(ref memory[0], 1e-40f);
            atomicAdd(ref global, 1e-40f);
            seen = (old, memory[0], global);
        });

        Same(1e-40f, seen.Old);
        Same(1e-40f + 1e-40f, seen.Sum);
        Same(0f, seen.Global);
    }
}
