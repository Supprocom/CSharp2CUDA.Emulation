using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class ClusterGroupTests
{
    [Fact]
    public void G1ClusterTwoReadsNeighbourSharedMemory()
    {
        var output = RunNeighbourKernel(clusterSize: 2, useDynamic: false);
        Assert.Equal([100, 101, 102, 103, 0, 1, 2, 3, 300, 301, 302, 303, 200, 201, 202, 203], output);
    }

    [Fact]
    public void G2ClusterFourReadsNeighbourSharedMemory()
    {
        var output = RunNeighbourKernel(clusterSize: 4, useDynamic: false);
        Assert.Equal([100, 101, 102, 103, 200, 201, 202, 203, 300, 301, 302, 303, 0, 1, 2, 3], output);
    }

    [Fact]
    public void G3ClusterOneReadsOwnSharedMemory()
    {
        var output = RunNeighbourKernel(clusterSize: 1, useDynamic: false);
        Assert.Equal([0, 1, 2, 3, 100, 101, 102, 103, 200, 201, 202, 203, 300, 301, 302, 303], output);
    }

    [Theory]
    [InlineData(1u, 0u, 0u, 1u, 0u, 0u, 0u, 0UL)]
    [InlineData(0u, 1u, 0u, 2u, 0u, 0u, 0u, 0UL)]
    [InlineData(3u, 1u, 1u, 3u, 1u, 0u, 1u, 3UL)]
    [InlineData(2u, 0u, 1u, 0u, 1u, 0u, 1u, 3UL)]
    public void I1ToI4ClusterAndGridRanksAndIndices(
        uint bx,
        uint by,
        uint bz,
        uint expectedBlockRank,
        uint cix,
        uint ciy,
        uint ciz,
        ulong expectedClusterRank)
    {
        uint observedBlockRank = 0;
        var observedClusterIndex = default(dim3);
        ulong observedClusterRank = 0;

        launchCluster(new dim3(4, 2, 2), 1, new dim3(2, 2, 1), () =>
        {
            if (blockIdx.x == bx && blockIdx.y == by && blockIdx.z == bz)
            {
                var c = this_cluster();
                var g = this_grid();
                observedBlockRank = c.block_rank();
                observedClusterIndex = g.cluster_index();
                observedClusterRank = g.cluster_rank();
            }
        });

        Assert.Equal(expectedBlockRank, observedBlockRank);
        Assert.Equal(new dim3(cix, ciy, ciz), observedClusterIndex);
        Assert.Equal(expectedClusterRank, observedClusterRank);
    }

    [Fact]
    public void I5AllClusterAndGridDimensionsAndThreadRank()
    {
        var blockIndex = default(dim3);
        uint blockRank = 0;
        uint threadRank = 0;
        var dimThreads = default(dim3);
        uint numThreads = 0;
        uint size = 0;
        var dimBlocks = default(dim3);
        uint numBlocks = 0;
        ulong numClusters = 0;
        var dimClusters = default(dim3);

        launchCluster(new dim3(4, 2, 2), new dim3(4, 2, 1), new dim3(2, 2, 1), () =>
        {
            if (blockIdx.x == 1 && blockIdx.y == 1 && blockIdx.z == 0
                && threadIdx.x == 3 && threadIdx.y == 1 && threadIdx.z == 0)
            {
                var c = this_cluster();
                var g = this_grid();
                blockIndex = c.block_index();
                blockRank = c.block_rank();
                threadRank = c.thread_rank();
                dimThreads = c.dim_threads();
                numThreads = c.num_threads();
                size = c.size();
                dimBlocks = c.dim_blocks();
                numBlocks = c.num_blocks();
                numClusters = g.num_clusters();
                dimClusters = g.dim_clusters();
            }
        });

        Assert.Equal(new dim3(1, 1, 0), blockIndex);
        Assert.Equal(3u, blockRank);
        Assert.Equal(31u, threadRank);
        Assert.Equal(new dim3(8, 4, 1), dimThreads);
        Assert.Equal(32u, numThreads);
        Assert.Equal(32u, size);
        Assert.Equal(new dim3(2, 2, 1), dimBlocks);
        Assert.Equal(4u, numBlocks);
        Assert.Equal(4UL, numClusters);
        Assert.Equal(new dim3(2, 1, 2), dimClusters);
    }

    [Fact]
    public void A1AtomicsAndAddressSpaceChecksWorkOnMappedSharedMemory()
    {
        var observedResult = 0;
        uint observedRank = 99;
        var isSharedFlags = new uint[8];
        var isGlobalFlags = new uint[8];

        launchCluster(2, 4, new dim3(2), () =>
        {
            var c = this_cluster();
            var d = sharedArray<int>("d", 1);
            if (threadIdx.x == 0)
            {
                d[0] = 0;
            }

            c.sync();
            var mapped = c.map_shared_rank(d, 0);
            atomicAdd(ref mapped[0], 1);
            var globalThread = (int)((blockIdx.x * 4) + threadIdx.x);
            isSharedFlags[globalThread] = __isShared(ref mapped[0]);
            isGlobalFlags[globalThread] = __isGlobal(ref mapped[0]);
            if (blockIdx.x == 1 && threadIdx.x == 0)
            {
                observedRank = c.query_shared_rank(in mapped[0]);
            }

            c.sync();
            if (blockIdx.x == 0 && threadIdx.x == 0)
            {
                observedResult = d[0];
            }
        });

        Assert.Equal(8, observedResult);
        Assert.Equal(0u, observedRank);
        Assert.All(isSharedFlags, flag => Assert.Equal(1u, flag));
        Assert.All(isGlobalFlags, flag => Assert.Equal(0u, flag));
    }

    [Fact]
    public void A2InvalidRankOrAddressThrows()
    {
        var managed = new int[4];
        Assert.Throws<ArgumentOutOfRangeException>("rank", () => launchCluster(2, 1, new dim3(2), () =>
        {
            var d = sharedArray<int>("d", 4);
            _ = this_cluster().map_shared_rank(d, 2);
        }));

        Assert.Throws<ArgumentOutOfRangeException>("rank", () => launchCluster(2, 1, new dim3(2), () =>
        {
            var d = sharedArray<int>("d", 4);
            _ = this_cluster().map_shared_rank(d, -1);
        }));

        Assert.Throws<ArgumentException>("addr", () => launchCluster(2, 1, new dim3(2), () =>
            _ = this_cluster().map_shared_rank(ref managed[0], 0)));

        Assert.Throws<ArgumentException>("addr", () => launchCluster(2, 1, new dim3(2), () =>
            _ = this_cluster().query_shared_rank(in managed[0])));
    }

    [Fact]
    public void A3BarrierArriveThenWaitMakesPriorWritesVisible()
    {
        var output = new int[2];
        launchCluster(2, 1, new dim3(2), () =>
        {
            var c = this_cluster();
            var d = sharedArray<int>("d", 1);
            d[0] = ((int)blockIdx.x + 1) * 10;
            var token = c.barrier_arrive();
            var extra = (int)blockIdx.x + 1;
            c.barrier_wait(token);
            var peer = c.map_shared_rank(d, (int)((c.block_rank() + 1) % c.num_blocks()));
            output[blockIdx.x] = peer[0] + extra;
            c.sync();
        });

        Assert.Equal([21, 12], output);
    }

    [Fact]
    public void A4DivergentClusterWaitAndSyncthreadsDeadlocks()
    {
        Assert.Throws<InvalidOperationException>(() => launchCluster(2, 2, new dim3(2), () =>
        {
            if (blockIdx.x == 0 && threadIdx.x == 0)
            {
                __syncthreads();
            }
            else
            {
                this_cluster().sync();
            }
        }));
    }

    [Fact]
    public void A5RefOverloadMapsExactElementOffset()
    {
        var readValue = 0;
        launchCluster(4, 4, new dim3(2), () =>
        {
            var d = sharedArray<int>("d", 4);
            d[(int)threadIdx.x] = (int)((100 * blockIdx.x) + threadIdx.x);
            var c = this_cluster();
            c.sync();
            if (blockIdx.x == 0 && threadIdx.x == 0)
            {
                ref var element = ref c.map_shared_rank(ref d[2], 1);
                readValue = element;
            }

            c.sync();
        });

        Assert.Equal(102, readValue);
    }

    [Fact]
    public void A6DynamicSharedMemoryMapsAcrossCluster()
    {
        var output = RunNeighbourKernel(clusterSize: 2, useDynamic: true);
        Assert.Equal([100, 101, 102, 103, 0, 1, 2, 3, 300, 301, 302, 303, 200, 201, 202, 203], output);
    }

    [Fact]
    public void DoubleArriveAndTokenReuseThrowInvalidOperationException()
    {
        Assert.Throws<InvalidOperationException>(() => launchCluster(1, 1, new dim3(1), () =>
        {
            var c = this_cluster();
            _ = c.barrier_arrive();
            _ = c.barrier_arrive();
        }));

        Assert.Throws<InvalidOperationException>(() => launchCluster(1, 1, new dim3(1), () =>
        {
            var c = this_cluster();
            var token = c.barrier_arrive();
            c.barrier_wait(token);
            c.barrier_wait(token);
        }));
    }

    [Fact]
    public void MapSharedRankCreatesVariableInPeerBeforePeerRequestsIt()
    {
        var observed = 0;
        launchCluster(2, 1, new dim3(2), () =>
        {
            var c = this_cluster();
            if (blockIdx.x == 0)
            {
                var local = sharedArray<int>("lazy", 2);
                var peer = c.map_shared_rank(local, 1);
                peer[1] = 77;
            }

            c.sync();
            if (blockIdx.x == 1)
            {
                observed = sharedArray<int>("lazy", 2)[1];
            }
        });

        Assert.Equal(77, observed);
    }

    [Fact]
    public unsafe void ASharedPointerOfTheNeighbouringBlockIsRejectedByMemcpyAsync()
    {
        var errors = new int[2];
        var dst = new byte[16];
        fixed (byte* pDst = dst)
        {
            var dest = pDst;
            launchCluster(2, 1, new dim3(2), () =>
            {
                var shared = sharedArray<byte>("s", 8);
                var c = this_cluster();
                c.sync();
                var peer = c.map_shared_rank(shared, (int)((c.block_rank() + 1) % c.num_blocks()));
                fixed (byte* pPeer = peer)
                {
                    errors[blockIdx.x] = cudaMemcpyAsync(
                        dest + (8 * blockIdx.x), pPeer, 8, cudaMemcpyKind.cudaMemcpyDeviceToDevice);
                }

                c.sync();
            });
        }

        Assert.Equal([1, 1], errors);
    }

    private static int[] RunNeighbourKernel(uint clusterSize, bool useDynamic)
    {
        var output = new int[16];
        launchCluster(4, 4, clusterSize, () =>
        {
            var d = useDynamic ? sharedDynamic<int>() : sharedArray<int>("d", 4);
            var t = (int)threadIdx.x;
            d[t] = (int)((100 * blockIdx.x) + (uint)t);
            var c = this_cluster();
            c.sync();
            var peer = c.map_shared_rank(d, (int)((c.block_rank() + 1) % c.num_blocks()));
            output[(blockIdx.x * 4) + threadIdx.x] = peer[t];
            c.sync();
        }, useDynamic ? 16 : 0);

        return output;
    }
}
