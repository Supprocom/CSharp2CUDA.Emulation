using Xunit;
using static Supprocom.CSharp2CUDA.Emulation.Cuda;
using static Supprocom.CSharp2CUDA.Emulation.Tests.Reference;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

public sealed class AtomicFloatTests
{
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
        var wide = 0.0;

        Parallel.For(0, 4, new ParallelOptions { MaxDegreeOfParallelism = 4 }, _ =>
        {
            for (var i = 0; i < 100_000; i++)
            {
                atomicAdd(ref wide, 1.0);
            }
        });

        Assert.Equal(400_000.0, wide);
    }
}
