using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class ClusterLaunchTests
{
    [Fact]
    public void C1ClusterBlocksRunConcurrentlyAndNextClusterStartsAfter()
    {
        for (var iteration = 0; iteration < 200; iteration++)
        {
            var counts = new int[2];
            launch(4, 1, new dim3(2), () =>
            {
                var clusterIndex = (int)blockIdx.x / 2;
                atomicAdd(ref counts[clusterIndex], 1);
                while (volatileLoad(ref counts[clusterIndex]) < 2)
                {
                }
            });

            Assert.Equal([2, 2], counts);
        }
    }

    [Fact]
    public void C2GridNotDivisibleByClusterThrowsArgumentException()
    {
        var error = Assert.Throws<ArgumentException>("cluster", () => launch(3, 1, new dim3(2), () => { }));
        Assert.Equal("cluster", error.ParamName);
    }

    [Fact]
    public void ZeroClusterComponentThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>("cluster", () => launch(2, 1, default(dim3), () => { }));
        Assert.Throws<ArgumentException>("cluster", () => launch(2, 1, new dim3(2, 0, 1), () => { }));
    }

    [Fact]
    public void C3ClusterSizeAbovePortableMaxThrowsArgumentOutOfRangeException() =>
        Assert.Throws<ArgumentOutOfRangeException>("cluster", () => launch(18, 1, new dim3(9), () => { }));

    [Fact]
    public void C4PortableMaxClusterOfEightCompletes()
    {
        var count = 0;
        launch(8, 1, new dim3(8), () =>
        {
            atomicAdd(ref count, 1);
            while (volatileLoad(ref count) < 8)
            {
            }
        });

        Assert.Equal(8, count);
    }

    [Fact]
    public void NonPortableClusterAttributeAllowsUpToSixteenBlocks()
    {
        var count = 0;
        Action kernel = () =>
        {
            atomicAdd(ref count, 1);
            while (volatileLoad(ref count) < 16)
            {
            }
        };

        Assert.Throws<ArgumentOutOfRangeException>("cluster", () => launch(16, 1, new dim3(16), kernel));
        Assert.Equal(1, cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 2));
        Assert.Equal(1, cudaFuncSetAttribute(kernel, 999, 1));
        Assert.Equal(0, cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));

        launch(16, 1, new dim3(16), kernel);
        Assert.Equal(16, count);

        Assert.Throws<ArgumentOutOfRangeException>("cluster", () => launch(17, 1, new dim3(17), kernel));

        Assert.Equal(0, cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 0));
        Assert.Throws<ArgumentOutOfRangeException>("cluster", () => launch(18, 1, new dim3(9), kernel));
    }

    [Fact]
    public void C5WaitingBlockWhilePeerSleepsDoesNotDeadlock()
    {
        for (var iteration = 0; iteration < 200; iteration++)
        {
            var finished = 0;
            launch(2, 1, new dim3(2), () =>
            {
                if (blockIdx.x == 1)
                {
                    Thread.Sleep(200);
                }

                this_cluster().sync();
                Interlocked.Increment(ref finished);
            });

            Assert.Equal(2, finished);
        }
    }

    [Fact]
    public void C6DeadlockAcrossClusterBlocksThrowsNamingBothBlocksAndCalls()
    {
        var error = Assert.Throws<InvalidOperationException>(() => launch(2, 4, new dim3(2), () =>
        {
            if (blockIdx.x == 0)
            {
                this_cluster().sync();
            }
            else if (threadIdx.x < 2)
            {
                __syncthreads();
            }
            else
            {
                this_cluster().sync();
            }
        }));

        Assert.Contains("block (0, 0, 0)", error.Message, StringComparison.Ordinal);
        Assert.Contains("block (1, 0, 0)", error.Message, StringComparison.Ordinal);
        Assert.Contains("__syncthreads", error.Message, StringComparison.Ordinal);
        Assert.Contains("cluster_group.sync", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void C7ExceptionInOneBlockWakesPeerAndStopsFurtherClusters()
    {
        var expected = new InvalidDataException("cluster boom");
        var secondClusterRan = 0;

        var actual = Assert.Throws<InvalidDataException>(() => launch(4, 1, new dim3(2), () =>
        {
            if (blockIdx.x >= 2)
            {
                Interlocked.Increment(ref secondClusterRan);
            }
            else if (blockIdx.x == 1)
            {
                throw expected;
            }
            else
            {
                this_cluster().sync();
            }
        }));

        Assert.Same(expected, actual);
        Assert.Equal(0, secondClusterRan);
    }

    [Fact]
    public void C8FinishedBlockIsNotWaitedForAtClusterSync()
    {
        var finished = 0;
        launch(2, 1, new dim3(2), () =>
        {
            if (blockIdx.x == 1)
            {
                return;
            }

            this_cluster().sync();
            Interlocked.Increment(ref finished);
        });

        Assert.Equal(1, finished);
    }

    [Fact]
    public void C9ClusterDimsAttributeSuppliesClusterSizeToOldOverload()
    {
        var counts = new int[2];
        Action kernel = [ClusterDims(2)] () =>
        {
            var clusterIndex = (int)blockIdx.x / 2;
            atomicAdd(ref counts[clusterIndex], 1);
            while (volatileLoad(ref counts[clusterIndex]) < 2)
            {
            }
        };

        launch(4, 1, kernel);
        Assert.Equal([2, 2], counts);
    }

    [Fact]
    public void C10ClusterDimsAttributeMismatchThrowsArgumentException()
    {
        Action kernel = [ClusterDims(2)] () => { };
        Assert.Throws<ArgumentException>("cluster", () => launch(4, 1, new dim3(4), kernel));
    }

    [Fact]
    public void C11ParameterlessClusterDimsRequiresExplicitClusterSize()
    {
        Action kernel = [ClusterDims] () => { };
        Assert.Throws<ArgumentException>("cluster", () => launch(4, 1, kernel));

        var counts = new int[2];
        Action dynamicKernel = [ClusterDims] () =>
        {
            var clusterIndex = (int)blockIdx.x / 2;
            atomicAdd(ref counts[clusterIndex], 1);
            while (volatileLoad(ref counts[clusterIndex]) < 2)
            {
            }
        };

        launch(4, 1, new dim3(2), dynamicKernel);
        Assert.Equal([2, 2], counts);
    }
}
