using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class PipelineTests
{
    private static readonly byte[] SourceBytes =
    [
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
        0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10,
    ];

    [Theory]
    [InlineData(4u, 0u, new byte[] { 0x01, 0x02, 0x03, 0x04 })]
    [InlineData(8u, 3u, new byte[] { 0x01, 0x02, 0x03, 0x04, 0x05, 0x00, 0x00, 0x00 })]
    [InlineData(16u, 16u, new byte[] { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 })]
    public unsafe void L1ToL3PipelineMemcpyAsyncHandlesZfill(uint size, uint zfill, byte[] expected)
    {
        var global = (byte*)NativeMemory.AlignedAlloc(16, 16);
        try
        {
            SourceBytes.CopyTo(new Span<byte>(global, 16));
            var result = new byte[size];

            CudaCalls.launch(1, 1, () =>
            {
                var shared = MemoryMarshal.AsBytes(CudaCalls.sharedArray<UInt128>("dst", 1));
                shared.Fill(0xFF);
                fixed (byte* dst = shared)
                {
                    CudaCalls.__pipeline_memcpy_async(dst, global, size, zfill);
                    CudaCalls.__pipeline_commit();
                    CudaCalls.__pipeline_wait_prior(0);
                    shared[..(int)size].CopyTo(result);
                }
            });

            Assert.Equal(expected, result);
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void L4InvalidSizeTwelveThrowsArgumentException()
    {
        var global = (byte*)NativeMemory.AlignedAlloc(16, 16);
        try
        {
            _ = Assert.Throws<ArgumentException>(() =>
                CudaCalls.launch(1, 1, () =>
                {
                    var shared = MemoryMarshal.AsBytes(CudaCalls.sharedArray<UInt128>("dst", 1));
                    fixed (byte* dst = shared)
                    {
                        CudaCalls.__pipeline_memcpy_async(dst, global, 12);
                    }
                }));
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void L5ThreadScopePipelineCopiesAllThreeStages()
    {
        const int blocks = 4;
        const int threads = 128;
        var input = (float*)NativeMemory.AlignedAlloc(blocks * threads * sizeof(float), 16);
        var output = new float[blocks * threads];
        try
        {
            for (var i = 0; i < blocks * threads; i++)
            {
                input[i] = i;
            }

            CudaCalls.launch(1, threads, () =>
            {
                var pipe = CudaCalls.make_pipeline();
                var k = (int)CudaCalls.threadIdx.x;
                var shared = CudaCalls.sharedArray<float>("buf", blocks * threads);
                fixed (float* sharedPtr = shared)
                {
                    int[][] stages = [[0], [1, 2], [3]];
                    foreach (var stage in stages)
                    {
                        pipe.producer_acquire();
                        foreach (var q in stage)
                        {
                            CudaCalls.memcpy_async(sharedPtr + (q * threads) + k, input + (q * threads) + k, sizeof(float), ref pipe);
                        }

                        pipe.producer_commit();
                    }

                    for (var i = 0; i < 3; i++)
                    {
                        pipe.consumer_wait();
                        pipe.consumer_release();
                    }
                }

                CudaCalls.__syncthreads();
                for (var q = 0; q < blocks; q++)
                {
                    output[(q * threads) + k] = shared[(q * threads) + k];
                }

                Assert.True(pipe.quit());
            });

            for (var i = 0; i < blocks * threads; i++)
            {
                Assert.Equal((float)i, output[i]);
            }
        }
        finally
        {
            NativeMemory.AlignedFree(input);
        }
    }

    [Fact]
    public void L6PartitionedTwoStagePipelinePreservesAllTenBatchesHundredRuns()
    {
        const int producers = 16;
        const int consumers = 16;
        const int stages = 2;
        const int batches = 10;

        for (var run = 0; run < 100; run++)
        {
            var seen = new int[batches][];
            foreach (ref var row in seen.AsSpan())
            {
                row = new int[consumers];
            }

            CudaCalls.launch(1, producers + consumers, () =>
            {
                var rank = (int)CudaCalls.threadIdx.x;
                ref var state = ref CudaCalls.shared<CudaPipelineSharedState>("state");
                var ring = CudaCalls.sharedArray<int>("ring", stages * producers);
                if (rank == 0)
                {
                    state = new CudaPipelineSharedState(stages);
                }

                CudaCalls.__syncthreads();
                var role = rank < producers ? pipeline_role.producer : pipeline_role.consumer;
                var pipe = CudaCalls.make_pipeline(new BlockTestGroup(CudaCalls.blockDim.x), ref state, role);

                if (role == pipeline_role.producer)
                {
                    for (var b = 0; b < batches; b++)
                    {
                        pipe.producer_acquire();
                        ring[((b % stages) * producers) + rank] = (b * 1000) + rank;
                        pipe.producer_commit();
                    }
                }
                else
                {
                    var cid = rank - producers;
                    for (var b = 0; b < batches; b++)
                    {
                        pipe.consumer_wait();
                        seen[b][cid] = ring[((b % stages) * producers) + cid];
                        pipe.consumer_release();
                    }
                }

                _ = pipe.quit();
            });

            for (var b = 0; b < batches; b++)
            {
                for (var c = 0; c < consumers; c++)
                {
                    Assert.Equal((b * 1000) + c, seen[b][c]);
                }
            }
        }
    }

    [Fact]
    public void L7ProducerNeverCommitsConsumerWaitDeadlocks()
    {
        var ex = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 32, () =>
            {
                var rank = (int)CudaCalls.threadIdx.x;
                ref var state = ref CudaCalls.shared<CudaPipelineSharedState>("state");
                if (rank == 0)
                {
                    state = new CudaPipelineSharedState(2);
                }

                CudaCalls.__syncthreads();
                var role = rank < 16 ? pipeline_role.producer : pipeline_role.consumer;
                var pipe = CudaCalls.make_pipeline(new BlockTestGroup(CudaCalls.blockDim.x), ref state, role);
                if (role == pipeline_role.consumer)
                {
                    pipe.consumer_wait();
                }
            }));

        Assert.Contains("Deadlock", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void L8ThreeAcquiresWithTwoStagesAndNoConsumerDeadlocks()
    {
        var ex = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 16, () =>
            {
                ref var state = ref CudaCalls.shared<CudaPipelineSharedState>("state");
                if (CudaCalls.threadIdx.x == 0)
                {
                    state = new CudaPipelineSharedState(2);
                }

                CudaCalls.__syncthreads();
                var pipe = CudaCalls.make_pipeline(new BlockTestGroup(CudaCalls.blockDim.x), ref state, pipeline_role.producer);
                pipe.producer_acquire();
                pipe.producer_commit();
                pipe.producer_acquire();
                pipe.producer_commit();
                pipe.producer_acquire();
            }));

        Assert.Contains("Deadlock", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public unsafe void L9ToL11PipelineArriveOnHasZeroNetCountEffect()
    {
        var global = (byte*)NativeMemory.AlignedAlloc(16, 16);
        try
        {
            SourceBytes.CopyTo(new Span<byte>(global, 16));
            var copied = new byte[4];
            var firstWait = false;
            var secondWait = false;

            CudaCalls.launch(1, 1, () =>
            {
                ref var bar = ref CudaCalls.shared<__mbarrier_t>("bar");
                var shared = MemoryMarshal.AsBytes(CudaCalls.sharedArray<UInt128>("dst", 1));
                CudaCalls.__mbarrier_init(ref bar, 1);
                fixed (byte* dst = shared)
                {
                    CudaCalls.__pipeline_memcpy_async(dst, global, 4);
                    CudaCalls.__pipeline_arrive_on(ref bar);
                    var t1 = CudaCalls.__mbarrier_arrive(ref bar);
                    firstWait = CudaCalls.__mbarrier_test_wait(ref bar, t1);
                    shared[..4].CopyTo(copied);

                    var t2 = CudaCalls.__mbarrier_arrive(ref bar);
                    secondWait = CudaCalls.__mbarrier_test_wait(ref bar, t2);
                }
            });

            Assert.True(firstWait);
            Assert.True(secondWait);
            Assert.Equal(new byte[] { 0x01, 0x02, 0x03, 0x04 }, copied);
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void ThreadPipelineAlignedSizeWaitPriorQuitAndInvalidCalls()
    {
        var global = (byte*)NativeMemory.AlignedAlloc(16, 16);
        var copied = new byte[16];
        var quitReturnsTrue = false;
        var waitForReturnedTrue = false;
        var waitUntilReturnedTrue = false;
        try
        {
            SourceBytes.CopyTo(new Span<byte>(global, 16));
            CudaCalls.launch(1, 1, () =>
            {
                var pipe = CudaCalls.make_pipeline();
                var shared = MemoryMarshal.AsBytes(CudaCalls.sharedArray<UInt128>("dst", 1));
                fixed (byte* dst = shared)
                {
                    pipe.producer_acquire();
                    CudaCalls.memcpy_async(dst, global, new aligned_size_t(16, 16), ref pipe);
                    pipe.producer_commit();
                    CudaCalls.pipeline_consumer_wait_prior(ref pipe, 0);
                    shared.CopyTo(copied);
                    pipe.consumer_release();

                    pipe.producer_acquire();
                    pipe.producer_commit();
                    // thread_scope_thread timed waits ignore timeout and quit() returns true.
                    waitForReturnedTrue = pipe.consumer_wait_for(TimeSpan.Zero);
                    pipe.consumer_release();

                    pipe.producer_acquire();
                    pipe.producer_commit();
                    waitUntilReturnedTrue = pipe.consumer_wait_until(DateTimeOffset.UtcNow);
                    pipe.consumer_release();
                    quitReturnsTrue = pipe.quit();
                }
            });

            Assert.Equal(SourceBytes, copied);
            Assert.True(waitForReturnedTrue);
            Assert.True(waitUntilReturnedTrue);
            Assert.True(quitReturnsTrue);
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void WaitPriorReleasesTheStagesBeforeTheOneItWaitsFor(int stages)
    {
        var error = Assert.Throws<InvalidOperationException>(() => CudaCalls.launch(1, 1, () =>
        {
            var pipe = CudaCalls.make_pipeline();
            for (var stage = 0; stage < stages; stage++)
            {
                pipe.producer_acquire();
                pipe.producer_commit();
            }

            CudaCalls.pipeline_consumer_wait_prior(ref pipe, 1);
            pipe.consumer_release();
            CudaCalls.pipeline_consumer_wait_prior(ref pipe, 0);
            pipe.consumer_release();

            // Every stage is released now, so there is none to wait for.
            pipe.consumer_wait();
        }));

        Assert.Contains("consumer_wait called with no committed stage", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void GroupPipelineConsumerWaitForAndWaitUntilReflectCommitState()
    {
        var emptyWaitFor = true;
        var emptyWaitUntil = true;
        var readyWaitFor = false;
        var readyWaitUntil = false;

        CudaCalls.launch(1, 2, () =>
        {
            var isProducer = CudaCalls.threadIdx.x == 0;
            ref var state = ref CudaCalls.shared<CudaPipelineSharedState>("state");
            if (isProducer)
            {
                state = new CudaPipelineSharedState(2);
            }

            CudaCalls.__syncthreads();
            var role = isProducer ? pipeline_role.producer : pipeline_role.consumer;
            var pipe = CudaCalls.make_pipeline(new BlockTestGroup(CudaCalls.blockDim.x), ref state, role);

            if (!isProducer)
            {
                emptyWaitFor = pipe.consumer_wait_for(TimeSpan.Zero);
                emptyWaitUntil = pipe.consumer_wait_until(DateTimeOffset.UtcNow);
            }

            CudaCalls.__syncthreads();
            if (isProducer)
            {
                pipe.producer_acquire();
                pipe.producer_commit();
                pipe.producer_acquire();
                pipe.producer_commit();
            }

            CudaCalls.__syncthreads();
            if (!isProducer)
            {
                readyWaitFor = pipe.consumer_wait_for(TimeSpan.FromMilliseconds(50));
                pipe.consumer_release();
                readyWaitUntil = pipe.consumer_wait_until(DateTimeOffset.UtcNow.AddMilliseconds(50));
                pipe.consumer_release();
            }

            _ = pipe.quit();
        });

        Assert.False(emptyWaitFor);
        Assert.False(emptyWaitUntil);
        Assert.True(readyWaitFor);
        Assert.True(readyWaitUntil);
    }

    [Fact]
    public void CommitWithoutAcquireAndReleaseWithoutWaitThrow()
    {
        _ = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 1, () =>
            {
                var pipe = CudaCalls.make_pipeline();
                pipe.producer_commit();
            }));

        _ = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 1, () =>
            {
                var pipe = CudaCalls.make_pipeline();
                pipe.consumer_release();
            }));
    }

    [Fact]
    public void QuitDestroysSharedStateOnlyOnLastCaller()
    {
        var trueCount = 0;
        var falseCount = 0;

        CudaCalls.launch(1, 4, () =>
        {
            ref var state = ref CudaCalls.shared<CudaPipelineSharedState>("state");
            if (CudaCalls.threadIdx.x == 0)
            {
                state = new CudaPipelineSharedState(2);
            }

            CudaCalls.__syncthreads();
            var pipe = CudaCalls.make_pipeline(new BlockTestGroup(CudaCalls.blockDim.x), ref state);
            if (pipe.quit())
            {
                _ = Interlocked.Increment(ref trueCount);
            }
            else
            {
                _ = Interlocked.Increment(ref falseCount);
            }
        });

        Assert.Equal(1, trueCount);
        Assert.Equal(3, falseCount);
    }

    [Fact]
    public async Task AProducerGetsItsStageBackWhenTheOnlyConsumerQuits()
    {
        var launch = Task.Run(() => CudaCalls.launch(1, 2, () =>
        {
            var isProducer = CudaCalls.threadIdx.x == 0;
            ref var state = ref CudaCalls.shared<CudaPipelineSharedState>("state");
            if (isProducer)
            {
                state = new CudaPipelineSharedState(1);
            }

            CudaCalls.__syncthreads();
            var role = isProducer ? pipeline_role.producer : pipeline_role.consumer;
            var pipe = CudaCalls.make_pipeline(new BlockTestGroup(CudaCalls.blockDim.x), ref state, role);
            CudaCalls.__syncthreads();
            if (isProducer)
            {
                pipe.producer_acquire();
                pipe.producer_commit();
                pipe.producer_acquire();
                pipe.producer_commit();
            }

            _ = pipe.quit();
        }));
        await launch.WaitAsync(TimeSpan.FromSeconds(60));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task AConsumerSeesEveryStageAfterOneProducerQuits(bool quitterCommitsFirst)
    {
        const int stages = 2;
        const int batches = 3;
        var seen = new int[batches];
        var quitterSaw = 0;

        var launch = Task.Run(() => CudaCalls.launch(1, 3, () =>
        {
            var rank = (int)CudaCalls.threadIdx.x;
            ref var state = ref CudaCalls.shared<CudaPipelineSharedState>("state");
            var ring = CudaCalls.sharedArray<int>("ring", stages * 2);
            if (rank == 0)
            {
                state = new CudaPipelineSharedState(stages);
            }

            CudaCalls.__syncthreads();
            var role = rank < 2 ? pipeline_role.producer : pipeline_role.consumer;
            var pipe = CudaCalls.make_pipeline(new BlockTestGroup(CudaCalls.blockDim.x), ref state, role);

            // The quitter is rank 0. The other producer commits its first stages before or after that one leaves.
            if (rank == 1 && !quitterCommitsFirst)
            {
                Produce(ref pipe, ring, 0, stages);
            }

            CudaCalls.__syncthreads();
            if (rank == 0)
            {
                pipe.producer_acquire();
                ring[0] = 100;
                pipe.producer_commit();
                _ = pipe.quit();
            }

            CudaCalls.__syncthreads();
            if (rank == 1)
            {
                Produce(ref pipe, ring, quitterCommitsFirst ? 0 : stages, batches);
                _ = pipe.quit();
            }
            else if (rank == 2)
            {
                for (var b = 0; b < batches; b++)
                {
                    pipe.consumer_wait();
                    seen[b] = ring[((b % stages) * 2) + 1];
                    quitterSaw += b == 0 ? ring[0] : 0;
                    pipe.consumer_release();
                }

                _ = pipe.quit();
            }
        }));
        await launch.WaitAsync(TimeSpan.FromSeconds(60));

        Assert.Equal([1, 11, 21], seen);
        Assert.Equal(100, quitterSaw);

        static void Produce(ref CudaPipeline pipe, Span<int> ring, int from, int to)
        {
            for (var b = from; b < to; b++)
            {
                pipe.producer_acquire();
                ring[((b % stages) * 2) + 1] = (b * 10) + 1;
                pipe.producer_commit();
            }
        }
    }

    [Fact]
    public void PipelineSharedStateIsUnmanagedEightBytes() =>
        Assert.Equal(8, Unsafe.SizeOf<CudaPipelineSharedState>());

    private readonly struct BlockTestGroup(uint count) : ICooperativeGroup
    {
        private readonly uint _count = count;

        public uint size() => _count;

        public void sync()
        {
            _ = _count;
            CudaCalls.__syncthreads();
        }

        int ICooperativeGroup.GroupSize => checked((int)_count);

        void ICooperativeGroup.GroupSync() => sync();
    }
}
