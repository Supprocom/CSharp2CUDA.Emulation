using System.Runtime.CompilerServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class CudaBarrierTests
{
    [Fact]
    public void SizeMaxAndNativeHandleMatchSpecification()
    {
        Assert.Equal(8, Unsafe.SizeOf<CudaBarrier>());
        Assert.Equal(8, Unsafe.SizeOf<CudaBarrier.arrival_token>());
        Assert.Equal(1048575L, CudaBarrier.max());

        var completed = false;
        CudaCalls.launch(1, 1, () =>
        {
            ref var bar = ref CudaCalls.shared<CudaBarrier>("bar");
            CudaCalls.init(ref bar, 1);
            ref var native = ref CudaCalls.barrier_native_handle(ref bar);
            var token = CudaCalls.__mbarrier_arrive(ref native);
            completed = CudaCalls.__mbarrier_test_wait(ref native, token);
        });

        Assert.True(completed);
    }

    [Fact]
    public void B1EightThreadsArriveAndWaitSeeFullSum()
    {
        var output = new int[8];

        CudaCalls.launch(1, 8, () =>
        {
            var rank = (int)CudaCalls.threadIdx.x;
            ref var bar = ref CudaCalls.shared<CudaBarrier>("bar");
            var smem = CudaCalls.sharedArray<int>("smem", 8);
            if (rank == 0)
            {
                CudaCalls.init(ref bar, 8);
            }

            CudaCalls.__syncthreads();
            smem[rank] = rank;
            bar.arrive_and_wait();
            var sum = 0;
            foreach (ref var item in smem)
            {
                sum += item;
            }

            output[rank] = sum;
        });

        Assert.All(output, value => Assert.Equal(28, value));
    }

    [Fact]
    public void B2CompletionRunsOncePerPhaseOnLastArrivingThread()
    {
        var accumulator = 0;

        CudaCalls.launch(1, 128, () =>
        {
            var rank = (int)CudaCalls.threadIdx.x;
            ref var bar = ref CudaCalls.shared<CudaBarrier>("bar");
            var smem = CudaCalls.sharedArray<int>("smem", 128);
            if (rank == 0)
            {
                CudaCalls.init(ref bar, 128, () =>
                {
                    var smemRead = CudaCalls.sharedArray<int>("smem", 128);
                    var sum = 0;
                    foreach (ref var item in smemRead)
                    {
                        sum += item;
                    }

                    accumulator += sum;
                });
            }

            CudaCalls.__syncthreads();
            for (var phase = 0; phase < 3; phase++)
            {
                smem[rank] = 1;
                bar.arrive_and_wait();
            }
        });

        Assert.Equal(384, accumulator);
    }

    [Fact]
    public void B3ArriveAndDropAllowsRemainingThreadsToCompletePhases()
    {
        var phasesCompleted = new int[8];

        CudaCalls.launch(1, 8, () =>
        {
            var rank = (int)CudaCalls.threadIdx.x;
            ref var bar = ref CudaCalls.shared<CudaBarrier>("bar");
            if (rank == 0)
            {
                CudaCalls.init(ref bar, 8);
            }

            CudaCalls.__syncthreads();
            if (rank == 0)
            {
                bar.arrive_and_drop();
                return;
            }

            for (var phase = 0; phase < 5; phase++)
            {
                bar.arrive_and_wait();
                phasesCompleted[rank]++;
            }
        });

        Assert.Equal(0, phasesCompleted[0]);
        foreach (ref var completed in phasesCompleted.AsSpan(1))
        {
            Assert.Equal(5, completed);
        }
    }

    [Fact]
    public void B4ArriveWithCountTwoCompletesSingleThreadPhase()
    {
        var finished = false;

        CudaCalls.launch(1, 1, () =>
        {
            ref var bar = ref CudaCalls.shared<CudaBarrier>("bar");
            CudaCalls.init(ref bar, 2);
            var token = bar.arrive(2);
            bar.wait(token);
            finished = true;
        });

        Assert.True(finished);
    }

    [Fact]
    public void B5InsufficientArrivalsDeadlockNamingBarrier()
    {
        var ex = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 8, () =>
            {
                ref var bar = ref CudaCalls.shared<CudaBarrier>("bar");
                if (CudaCalls.threadIdx.x == 0)
                {
                    CudaCalls.init(ref bar, 9);
                }

                CudaCalls.__syncthreads();
                bar.arrive_and_wait();
            }));

        Assert.Contains("Deadlock", ex.Message, StringComparison.Ordinal);
        Assert.Contains("cuda::barrier", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void InvalidArriveCountsThrowInvalidOperationException()
    {
        _ = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 1, () =>
            {
                ref var bar = ref CudaCalls.shared<CudaBarrier>("bar");
                CudaCalls.init(ref bar, 2);
                _ = bar.arrive(0);
            }));

        _ = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 1, () =>
            {
                ref var bar = ref CudaCalls.shared<CudaBarrier>("bar");
                CudaCalls.init(ref bar, 2);
                _ = bar.arrive(3);
            }));
    }
}
