using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class GridGroupTests
{
    [Fact]
    public void C1CooperativeLaunchSynchronizesAllBlocks()
    {
        var values = new int[8];
        var output = new int[32];

        cudaLaunchCooperativeKernel(8, 4, 0, () =>
        {
            if (threadIdx.x == 0)
            {
                values[blockIdx.x] = (int)blockIdx.x + 1;
            }

            this_grid().sync();
            var sum = 0;
            for (var i = 0; i < 8; i++)
            {
                sum += values[i];
            }

            output[(blockIdx.x * 4) + threadIdx.x] = sum;
        });

        Assert.All(output, value => Assert.Equal(36, value));
    }

    [Fact]
    public void C2EachBlockHasItsOwnSharedMemoryAcrossGridSync()
    {
        var output = new int[4];
        cudaLaunchCooperativeKernel(4, 1, 0, () =>
        {
            ref var slot = ref shared<int>("s");
            slot = (int)blockIdx.x + 10;
            this_grid().sync();
            output[blockIdx.x] = slot;
        });

        Assert.Equal([10, 11, 12, 13], output);
    }

    [Fact]
    public void C3GridThreadRanksAndBlockCount()
    {
        var ranks = new ulong[12];
        ulong numBlocks = 0;
        ulong numThreads = 0;
        ulong size = 0;
        var dimBlocks = default(dim3);
        var groupDim = default(dim3);

        cudaLaunchCooperativeKernel(3, 4, 0, () =>
        {
            var grid = this_grid();
            ranks[(blockIdx.x * 4) + threadIdx.x] = grid.thread_rank();
            if (grid.thread_rank() == 0)
            {
                numBlocks = grid.num_blocks();
                numThreads = grid.num_threads();
                size = grid.size();
                dimBlocks = grid.dim_blocks();
                groupDim = grid.group_dim();
            }
        });

        Assert.Equal(Enumerable.Range(0, 12).Select(i => (ulong)i), ranks.Order());
        Assert.Equal(3UL, numBlocks);
        Assert.Equal(12UL, numThreads);
        Assert.Equal(12UL, size);
        Assert.Equal(new dim3(3, 1, 1), dimBlocks);
        Assert.Equal(new dim3(3, 1, 1), groupDim);
    }

    [Fact]
    public void C4GridIsValidIsFalseUnderPlainLaunchAndTrueUnderCooperativeLaunch()
    {
        var plainValid = true;
        var coopValid = false;

        launch(1, 1, () => plainValid = this_grid().is_valid());
        cudaLaunchCooperativeKernel(1, 1, 0, () => coopValid = this_grid().is_valid());

        Assert.False(plainValid);
        Assert.True(coopValid);
    }

    [Fact]
    public void C5GridSyncAndBarrierArriveThrowUnderPlainLaunch()
    {
        Assert.Throws<InvalidOperationException>(() => launch(1, 1, () => this_grid().sync()));
        Assert.Throws<InvalidOperationException>(() => launch(1, 1, () => _ = this_grid().barrier_arrive()));
    }

    [Fact]
    public void C6ExitedBlockIsNotWaitedForAtGridSync()
    {
        var finished = 0;
        cudaLaunchCooperativeKernel(2, 2, 0, () =>
        {
            if (blockIdx.x == 1)
            {
                return;
            }

            this_grid().sync();
            Interlocked.Increment(ref finished);
        });

        Assert.Equal(2, finished);
    }

    [Fact]
    public void GridBarrierArriveAndWaitAndDeadlockDetectionWork()
    {
        var data = new int[2];
        var observed = new int[2];

        cudaLaunchCooperativeKernel(2, 1, 0, () =>
        {
            var grid = this_grid();
            data[blockIdx.x] = ((int)blockIdx.x + 1) * 5;
            var token = grid.barrier_arrive();
            grid.barrier_wait(token);
            observed[blockIdx.x] = data[1 - (int)blockIdx.x];
        });

        Assert.Equal([10, 5], observed);

        var error = Assert.Throws<InvalidOperationException>(() => cudaLaunchCooperativeKernel(2, 2, 0, () =>
        {
            if (blockIdx.x == 0 && threadIdx.x == 0)
            {
                __syncthreads();
            }
            else
            {
                this_grid().sync();
            }
        }));

        Assert.Contains("cooperative grid", error.Message, StringComparison.Ordinal);
        Assert.Contains("block (0, 0, 0)", error.Message, StringComparison.Ordinal);
        Assert.Contains("block (1, 0, 0)", error.Message, StringComparison.Ordinal);
    }
}
