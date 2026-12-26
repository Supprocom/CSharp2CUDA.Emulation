using System.Collections.Concurrent;
using System.Diagnostics;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class ThreadTests
{
    [Fact]
    public void EveryThreadOfEveryBlockRunsOnceWithItsIndexes()
    {
        var grid = new dim3(3, 2, 2);
        var block = new dim3(5, 4, 3);
        var seen = new ConcurrentBag<(uint, uint, uint, uint, uint, uint)>();

        launch(grid, block, () =>
        {
            Assert.Equal(grid, gridDim);
            Assert.Equal(block, blockDim);
            Assert.Equal(32, warpSize);
            seen.Add((blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z));
        });

        var expected =
            from i in Enumerable.Range(0, 3)
            from j in Enumerable.Range(0, 2)
            from k in Enumerable.Range(0, 2)
            from x in Enumerable.Range(0, 5)
            from y in Enumerable.Range(0, 4)
            from z in Enumerable.Range(0, 3)
            select ((uint)i, (uint)j, (uint)k, (uint)x, (uint)y, (uint)z);
        Assert.Equal(expected.Order(), seen.Order());
    }

    [Fact]
    public void BlocksRunOneAfterAnotherOnTheSameThreads()
    {
        var order = new ConcurrentQueue<uint>();
        var threads = new ConcurrentDictionary<int, bool>();

        launch(new dim3(4, 3), 7, () =>
        {
            threads[Environment.CurrentManagedThreadId] = true;
            order.Enqueue(blockIdx.x + (blockIdx.y * gridDim.x));
        });

        Assert.Equal(Enumerable.Range(0, 12).SelectMany(b => Enumerable.Repeat((uint)b, 7)), order);
        Assert.Equal(7, threads.Count);
    }

    [Theory]
    [InlineData(0u, 1u, 4u, 1u, "grid", "(0, 1, 1)")]
    [InlineData(1u, 0u, 4u, 1u, "grid", "(1, 1, 0)")]
    [InlineData(2u, 2u, 0u, 1u, "block", "(0, 1, 1)")]
    [InlineData(2u, 2u, 4u, 0u, "block", "(4, 0, 1)")]
    public void AGridOrBlockWithAComponentOfZeroThrows(uint gx, uint gz, uint bx, uint by, string name, string values)
    {
        var runs = 0;

        var error = Assert.Throws<ArgumentException>(
            () => launch(new dim3(gx, 1, gz), new dim3(bx, by), () => Interlocked.Increment(ref runs)));

        Assert.Equal(name, error.ParamName);
        Assert.Contains(values, error.Message, StringComparison.Ordinal);
        Assert.Equal(0, runs);
    }

    [Fact]
    public void ADim3ThatWasNeverSetIsRejected()
    {
        Assert.Equal("grid", Assert.Throws<ArgumentException>(() => launch(default, 1, () => { })).ParamName);
        Assert.Equal("block", Assert.Throws<ArgumentException>(() => launch(1, default, 8, () => { })).ParamName);
    }

    [Fact]
    public void ABlockWhoseThreadCountOverflowsThrowsOverflowException() =>
        Assert.Throws<OverflowException>(() => launch(new dim3(1), new dim3(65536, 65536, 1), () => { }));

    [Fact]
    public void WhatExistsOnlyInALaunchThrowsOutsideIt()
    {
        Action[] calls =
        [
            () => _ = threadIdx, () => _ = blockIdx, () => _ = blockDim, () => _ = gridDim, () => _ = warpSize,
            __syncthreads, () => __syncthreads_count(1), () => __syncwarp(), () => __activemask(),
            () => __any_sync(1, 1), () => __shfl_sync(1, 1, 0), () => shared<int>("n"),
            () => sharedArray<int>("a", 4), () => sharedDynamic<int>(),
        ];

        Assert.All(calls, call => Assert.Contains("CudaCalls.launch", Assert.Throws<InvalidOperationException>(call).Message, StringComparison.Ordinal));
    }

    /// <summary>The guide's example_syncthreads.</summary>
    [Fact]
    public void SyncthreadsOrdersTheWritesBeforeTheReads()
    {
        var input = Enumerable.Range(0, 1024).Select(i => i % 11).ToArray();
        var output = new int[8];

        launch(8, 128, () =>
        {
            var data = sharedArray<int>("shared_data", 128);
            data[(int)threadIdx.x] = input[(blockDim.x * blockIdx.x) + threadIdx.x];
            __syncthreads();
            if (threadIdx.x == 0)
            {
                var sum = 0;
                foreach (ref var value in data)
                {
                    sum += value;
                }

                output[blockIdx.x] = sum;
            }
        });

        Assert.Equal(input.Chunk(128).Select(chunk => chunk.Sum()), output);
    }

    /// <summary>
    /// The guide's syncthreads_valid_behavior, a condition that is the same for the whole block. The guide reads
    /// shared_data[128 - threadIdx.x], one past the end for thread 0; here it is 127 - threadIdx.x.
    /// </summary>
    [Fact]
    public void SyncthreadsUnderAConditionThatTheWholeBlockShares()
    {
        var input = Enumerable.Range(100, 128).ToArray();
        var output = new int[128];

        launch(2, 128, () =>
        {
            var data = sharedArray<int>("shared_data", 128);
            data[(int)threadIdx.x] = input[threadIdx.x];
            if (blockIdx.x > 0)
            {
                __syncthreads();
                output[threadIdx.x] = data[127 - (int)threadIdx.x];
            }
        });

        Assert.Equal(input.Reverse(), output);
    }

    [Fact]
    public void EveryRoundOfBarriersSeesTheWholeRoundBefore()
    {
        var wrong = 0;

        launch(5, 70, () =>
        {
            var written = sharedArray<int>("written", 70);
            for (var round = 1; round <= 20; round++)
            {
                written[(int)threadIdx.x] = round;
                __syncthreads();
                if (written.ContainsAnyExcept(round))
                {
                    Interlocked.Increment(ref wrong);
                }

                __syncthreads();
            }
        });

        Assert.Equal(0, wrong);
    }

    [Fact]
    public void PredicateBarriersCountAllThreadsThatHaveNotExited()
    {
        var results = new ConcurrentBag<(int Count, int And, int AndAll, int Or, int OrNone)>();

        launch(2, 100, () =>
        {
            var x = (int)threadIdx.x;
            if (x >= 90)
            {
                return;
            }

            var count = __syncthreads_count(x % 3 == 0 ? 7 : 0);
            var and = __syncthreads_and(x < 89 ? 1 : 0);
            var andAll = __syncthreads_and(x < 90 ? -5 : 0);
            var or = __syncthreads_or(x == 89 ? 2 : 0);
            var orNone = __syncthreads_or(x >= 90 ? 1 : 0);
            results.Add((count, and, andAll, or, orNone));
        });

        Assert.Equal(180, results.Count);
        Assert.All(results, result => Assert.Equal((30, 0, 1, 1, 0), result));
    }

    [Fact]
    public void ThreadsThatExitDoNotCountForABarrier()
    {
        var passed = 0;

        launch(3, 96, () =>
        {
            for (var round = 0; round < 8; round++)
            {
                if (threadIdx.x % 8 == round)
                {
                    return;
                }

                __syncthreads();
            }

            Interlocked.Increment(ref passed);
        });

        Assert.Equal(0, passed);
    }

    /// <summary>
    /// The guide's two invalid examples have undefined behaviour in CUDA. A barrier here is complete when every
    /// thread that hasn't exited is in one, so both run to the end: they can't be told from valid kernels.
    /// </summary>
    [Fact]
    public void TheGuidesNonUniformBarriersRunToTheEnd()
    {
        var finished = 0;

        launch(1, 128, () =>
        {
            if (threadIdx.x > 0)
            {
                __syncthreads();
            }

            Interlocked.Increment(ref finished);
        });
        launch(1, 128, () =>
        {
            for (var i = 0; i < blockDim.x; ++i)
            {
                if (i == threadIdx.x)
                {
                    __syncthreads();
                }
            }

            Interlocked.Increment(ref finished);
        });

        Assert.Equal(256, finished);
    }

    [Fact]
    public void DifferentBarrierCallsThatMeetThrow()
    {
        var error = Assert.Throws<InvalidOperationException>(() => launch(1, 2, () =>
        {
            if (threadIdx.x == 0)
            {
                __syncthreads();
            }
            else
            {
                __syncthreads_or(1);
            }
        }));

        Assert.Contains("__syncthreads_or", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ADeadlockThrowsAndNamesTheWaitingCalls()
    {
        var error = Assert.Throws<InvalidOperationException>(() => launch(1, 40, () =>
        {
            if (threadIdx.x == 0)
            {
                __syncwarp(0b11);
            }
            else
            {
                __syncthreads();
            }
        }));

        Assert.Contains("Deadlock in block (0, 0, 0)", error.Message, StringComparison.Ordinal);
        Assert.Contains("39 thread(s) in __syncthreads", error.Message, StringComparison.Ordinal);
        Assert.Contains("lanes 0x00000001 of warp 0 in __syncwarp with mask 0x00000003", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ADeadlockIsSeenWhenTheLastRunningThreadExits()
    {
        var error = Assert.Throws<InvalidOperationException>(() => launch(2, 3, () =>
        {
            if (blockIdx.x == 1 && threadIdx.x == 0)
            {
                __syncwarp(0b11);
            }
            else if (blockIdx.x == 1 && threadIdx.x == 1)
            {
                __syncthreads();
            }
        }));

        Assert.Contains("Deadlock in block (1, 0, 0)", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AnExceptionStopsTheWaitingThreadsAndComesOutOfLaunch()
    {
        var thrown = new ArithmeticException("from thread 5");
        var blocks = 0;

        var caught = Assert.Throws<ArithmeticException>(() => launch(4, 64, () =>
        {
            if (threadIdx.x == 0)
            {
                Interlocked.Increment(ref blocks);
            }

            if (threadIdx.x == 5)
            {
                throw thrown;
            }

            if (threadIdx.x < 32)
            {
                __syncwarp();
            }

            __syncthreads();
        }));

        Assert.Same(thrown, caught);
        Assert.Equal(1, blocks);
    }

    [Fact]
    public void AnExceptionStopsAThreadThatSpins()
    {
        var flag = 0;

        Assert.Throws<ArithmeticException>(() => launch(1, 3, () =>
        {
            if (threadIdx.x == 0)
            {
                while (volatileLoad(ref flag) == 0)
                {
                }
            }
            else if (threadIdx.x == 1)
            {
                while (true)
                {
                    __nanosleep(100);
                }
            }
            else
            {
                throw new ArithmeticException();
            }
        }));
    }

    [Fact]
    public void TrapStopsWaitingAndSpinningThreadsAndPreventsFurtherBlocks()
    {
        var flag = 0;
        var blockZeroRan = 0;
        var blockTwoRan = 0;
        var continued = 0;

        var error = Assert.Throws<InvalidOperationException>(() => launch(3, 4, () =>
        {
            if (blockIdx.x == 0 && threadIdx.x == 0)
            {
                Interlocked.Increment(ref blockZeroRan);
            }
            else if (blockIdx.x == 2)
            {
                Interlocked.Increment(ref blockTwoRan);
            }
            else if (blockIdx.x == 1)
            {
                if (threadIdx.x == 1)
                {
                    while (volatileLoad(ref flag) == 0)
                    {
                    }

                    Interlocked.Increment(ref continued);
                }
                else if (threadIdx.x == 2)
                {
                    __trap();
                }
                else
                {
                    __syncthreads();
                    Interlocked.Increment(ref continued);
                }
            }
        }));

        Assert.Contains("__trap()", error.Message, StringComparison.Ordinal);
        Assert.Contains("block (1, 0, 0)", error.Message, StringComparison.Ordinal);
        Assert.Contains("thread (2, 0, 0)", error.Message, StringComparison.Ordinal);
        Assert.Equal(1, blockZeroRan);
        Assert.Equal(0, blockTwoRan);
        Assert.Equal(0, continued);
    }

    [Fact]
    public void ALaunchAfterATrapStillRuns()
    {
        Assert.Throws<InvalidOperationException>(() => launch(1, 2, () =>
        {
            if (threadIdx.x == 0)
            {
                __trap();
            }

            __syncthreads();
        }));

        var ran = 0;
        launch(2, 4, () => Interlocked.Increment(ref ran));

        Assert.Equal(8, ran);
    }

    [Fact]
    public void TrapOutsideALaunchThrows()
    {
        var error = Assert.Throws<InvalidOperationException>(__trap);

        Assert.Contains("__trap()", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AThreadSeesTheVolatileFlagThatAnotherSets()
    {
        var total = 0;

        launch(4, 64, () =>
        {
            ref var flag = ref shared<int>("flag");
            ref var data = ref shared<int>("data");
            if (threadIdx.x == 63)
            {
                data = 42;
                __threadfence_block();
                volatileStore(ref flag, 1);
            }
            else
            {
                while (volatileLoad(ref flag) == 0)
                {
                    __nanosleep(1000);
                }

                __threadfence();
                __threadfence_system();
                Interlocked.Add(ref total, data);
            }
        });

        Assert.Equal(4 * 63 * 42, total);
    }

    [Fact]
    public void VolatileAccessReadsAndWritesEveryPrimitiveType()
    {
        RoundTrip(true, volatileStore, volatileLoad);
        RoundTrip((sbyte)-2, volatileStore, volatileLoad);
        RoundTrip((byte)200, volatileStore, volatileLoad);
        RoundTrip((short)-3, volatileStore, volatileLoad);
        RoundTrip((ushort)40000, volatileStore, volatileLoad);
        RoundTrip(-4, volatileStore, volatileLoad);
        RoundTrip(3000000000u, volatileStore, volatileLoad);
        RoundTrip(-5L, volatileStore, volatileLoad);
        RoundTrip(ulong.MaxValue, volatileStore, volatileLoad);
        RoundTrip(1.5f, volatileStore, volatileLoad);
        RoundTrip(-2.5, volatileStore, volatileLoad);
    }

    [Fact]
    public void ClocksCountUp()
    {
        var first = clock64();
        var low = clock();
        __nanosleep(20_000_000);
        var later = clock64();

        Assert.True(later - first >= Stopwatch.Frequency / 100);
        Assert.InRange(unchecked(low - (int)first), 0, unchecked((int)(later - first)));
    }

    [Fact]
    public void AThreadHasRoomForHalfAMebibyteOnItsStack()
    {
        const int Bytes = 512 * 1024;
        var sums = new long[4];

        launch(1, 4, () =>
        {
            Span<byte> data = stackalloc byte[Bytes];
            for (var i = 0; i < data.Length; i++)
            {
                data[i] = (byte)(i + (int)threadIdx.x);
            }

            __syncthreads();

            var sum = 0L;
            foreach (ref readonly var value in data)
            {
                sum += value;
            }

            sums[threadIdx.x] = sum;
        });

        // Every 256 bytes in a row hold each byte value once, whatever the first of them is.
        Assert.All(sums, sum => Assert.Equal(Bytes / 256 * (255 * 256 / 2), sum));
    }

    private delegate void Store<T>(ref T location, T value);

    private delegate T Load<T>(ref T location);

    private static void RoundTrip<T>(T value, Store<T> store, Load<T> load)
        where T : struct
    {
        var location = default(T);

        store(ref location, value);

        Assert.Equal(value, location);
        Assert.Equal(value, load(ref location));
    }
}
