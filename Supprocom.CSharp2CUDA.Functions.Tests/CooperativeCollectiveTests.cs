using System.Runtime.InteropServices;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class CooperativeCollectiveTests
{
    [Fact]
    public void ALargerValueThanTheGuideAllowsThrows()
    {
        Assert.Equal(32, Marshal.SizeOf<double4>());
        Assert.Equal(16, Marshal.SizeOf<float4>());
        foreach (var size in (int[])[32, 64])
        {
            Exception? Call<T>(Func<thread_block_tile, T, T> call)
                where T : unmanaged =>
                Record.Exception(() => launch(1, (uint)size, () => call(tiled_partition(this_thread_block(), size), default)));

            Exception?[] small =
            [
                Call<double>((tile, value) => tile.shfl(value, 0)),
                Call<double>((tile, value) => reduce(tile, value, (a, _) => a)),
                Call<double>((tile, value) => inclusive_scan(tile, value, (a, _) => a)),
                Call<double>((tile, value) => exclusive_scan(tile, value, (a, _) => a)),
                Call<double>((tile, value) => invoke_one_broadcast(tile, () => value)),
            ];
            Exception?[] large =
            [
                Call<float4>((tile, value) => tile.shfl(value, 0)),
                Call<float4>((tile, value) => reduce(tile, value, (a, _) => a)),
                Call<double4>((tile, value) => inclusive_scan(tile, value, (a, _) => a)),
                Call<double4>((tile, value) => exclusive_scan(tile, value, (a, _) => a)),
                Call<double4>((tile, value) => invoke_one_broadcast(tile, () => value)),
            ];
            Exception?[] tooLarge =
            [
                Call<Bytes33>((tile, value) => tile.shfl(value, 0)),
                Call<Bytes33>((tile, value) => reduce(tile, value, (a, _) => a)),
                Call<Bytes33>((tile, value) => inclusive_scan(tile, value, (a, _) => a)),
                Call<Bytes33>((tile, value) => exclusive_scan(tile, value, (a, _) => a)),
                Call<Bytes33>((tile, value) => invoke_one_broadcast(tile, () => value)),
            ];

            Assert.All(small, Assert.Null);
            Assert.All(large, error => Assert.Equal(size == 64, error is NotSupportedException));
            Assert.All(tooLarge, error => Assert.IsType<NotSupportedException>(error));
        }
    }

    [Fact]
    public void ReduceScanAndBroadcastRefuseAWholeCluster()
    {
        _ = Assert.Throws<NotSupportedException>(() => launch(1, 2, () => _ = reduce(this_cluster(), 1, new plus<int>())));
        _ = Assert.Throws<NotSupportedException>(() => launch(1, 2, () => _ = inclusive_scan(this_cluster(), 1)));
        _ = Assert.Throws<NotSupportedException>(() => launch(1, 2, () => _ = invoke_one_broadcast(this_cluster(), () => 1)));

        var calls = 0;
        launch(1, 2, () => invoke_one(this_cluster(), () => Interlocked.Increment(ref calls)));
        Assert.Equal(1, calls);
    }

    [StructLayout(LayoutKind.Sequential, Size = 33)]
    private readonly record struct Bytes33(byte First);

    [Fact]
    public void R1ReducePlusOverTilesOfThirtyTwo()
    {
        var output = new int[64];
        launch(1, 64, () =>
        {
            var tile = tiled_partition(this_thread_block(), 32);
            output[threadIdx.x] = reduce(tile, (int)threadIdx.x, new plus<int>());
        });

        var expected = Enumerable.Repeat(496, 32).Concat(Enumerable.Repeat(1520, 32));
        Assert.Equal(expected, output);
    }

    [Fact]
    public void R2InclusiveAndExclusivePlusScan()
    {
        var inclusive = new int[8];
        var exclusive = new int[8];
        launch(1, 8, () =>
        {
            var block = this_thread_block();
            var value = (int)threadIdx.x + 1;
            inclusive[threadIdx.x] = inclusive_scan(block, value);
            exclusive[threadIdx.x] = exclusive_scan(block, value);
        });

        Assert.Equal([1, 3, 6, 10, 15, 21, 28, 36], inclusive);
        Assert.Equal([0, 1, 3, 6, 10, 15, 21, 28], exclusive);
    }

    [Fact]
    public void R3InclusiveAndExclusiveMaxScan()
    {
        int[] input = [3, 1, 4, 1, 5, 9, 2, 6];
        var inclusive = new int[8];
        var exclusive = new int[8];
        launch(1, 8, () =>
        {
            var block = this_thread_block();
            var value = input[threadIdx.x];
            inclusive[threadIdx.x] = inclusive_scan(block, value, new greater<int>());
            exclusive[threadIdx.x] = exclusive_scan(block, value, new greater<int>());
        });

        Assert.Equal([3, 3, 4, 4, 5, 9, 9, 9], inclusive);
        Assert.Equal([int.MinValue, 3, 3, 4, 4, 5, 9, 9], exclusive);
    }

    [Fact]
    public void R4BitAndReduceAndExclusiveIdentity()
    {
        int[] input = [0xF0F, 0x0FF, 0xFFF];
        var reduced = new int[3];
        var exclusive = new int[3];
        launch(1, 3, () =>
        {
            var block = this_thread_block();
            reduced[threadIdx.x] = reduce(block, input[threadIdx.x], new bit_and<int>());
            exclusive[threadIdx.x] = exclusive_scan(block, input[threadIdx.x], new bit_and<int>());
        });

        Assert.All(reduced, value => Assert.Equal(15, value));
        Assert.Equal(-1, exclusive[0]);
    }

    [Fact]
    public void R5BitXorReduce()
    {
        int[] input = [5, 3, 6, 1];
        var output = new int[4];
        launch(1, 4, () => output[threadIdx.x] = reduce(this_thread_block(), input[threadIdx.x], new bit_xor<int>()));
        Assert.All(output, value => Assert.Equal(1, value));
    }

    [Fact]
    public void R6FloatReduceCombinesLeftToRightInRankOrder()
    {
        float[] input = [1e8f, 1.0f, -1e8f, 1.0f];
        var resultBits = 0u;
        launch(1, 4, () =>
        {
            var sum = reduce(this_thread_block(), input[threadIdx.x], new plus<float>());
            if (threadIdx.x == 0)
            {
                resultBits = BitConverter.SingleToUInt32Bits(sum);
            }
        });

        Assert.Equal(0x3F800000u, resultBits);
    }

    [Fact]
    public void R7ExclusiveScanUpdateUpdatesAtomicOncePerGroup()
    {
        var sharedState = new int[1];
        sharedState[0] = 100;
        var results = new int[8];

        launch(1, 8, () =>
        {
            var tile = tiled_partition(this_thread_block(), 4);
            var atomic = new CudaAtomicRef<int>(ref sharedState[0]);
            if (tile.meta_group_rank() == 0)
            {
                results[threadIdx.x] = exclusive_scan_update(tile, atomic, 1);
            }

            this_thread_block().sync();
            if (tile.meta_group_rank() == 1)
            {
                results[threadIdx.x] = exclusive_scan_update(tile, atomic, 1);
            }
        });

        Assert.Equal([100, 101, 102, 103, 104, 105, 106, 107], results);
        Assert.Equal(108, sharedState[0]);
    }

    [Fact]
    public void R8ReduceUpdateAsyncUpdatesAtomicOncePerGroup()
    {
        var target = 10;
        launch(1, 4, () =>
        {
            var block = this_thread_block();
            var atomic = new CudaAtomicRef<int>(ref target);
            reduce_update_async(block, atomic, (int)threadIdx.x + 1, new plus<int>());
            block.sync();
        });

        Assert.Equal(20, target);
    }

    [Fact]
    public void R9InvokeOneBroadcastRunsOnceAndBroadcastsResult()
    {
        var counter = 0;
        var observed = new int[32];
        launch(1, 32, () =>
        {
            var block = this_thread_block();
            observed[threadIdx.x] = invoke_one_broadcast(block, () => Interlocked.Increment(ref counter));
        });

        Assert.Equal(1, counter);
        Assert.All(observed, value => Assert.Equal(1, value));
    }

    [Fact]
    public void R10MemcpyAsyncByteFormCopiesExactBytes()
    {
        int[] src = [1, 2, 3, 4];
        var dst = new int[4];
        var observed = new int[4];

        launch(1, 4, () =>
        {
            var block = this_thread_block();
            memcpy_async(block, dst.AsSpan(), src.AsSpan(), 16);
            wait(block);
            observed[threadIdx.x] = dst[threadIdx.x];
        });

        Assert.Equal([1, 2, 3, 4], observed);
    }

    [Fact]
    public void R11MemcpyAsyncElementFormUsesMinimumCount()
    {
        int[] src = [10, 20, 30];
        int[] dst = [1, 2, 3, 4, 5, 6, 7, 8];

        launch(1, 4, () =>
        {
            var block = this_thread_block();
            memcpy_async(block, dst.AsSpan(), 8, src.AsSpan(), 3);
            wait(block);
        });

        Assert.Equal([10, 20, 30, 4, 5, 6, 7, 8], dst);
    }

    [Fact]
    public void R12MemcpyAsyncWithDistinctPerThreadPointersCopiesEverySlice()
    {
        var input = Enumerable.Range(100, 64).ToArray();
        var output = new int[64];

        launch(1, 64, () =>
        {
            var block = this_thread_block();
            var scratch = sharedArray<int>("scratch", 64);
            var rank = (int)block.thread_rank();
            memcpy_async(block, scratch.Slice(rank, 1), input.AsSpan(rank, 1), 4);
            wait(block);
            output[rank] = scratch[rank];
        });

        Assert.Equal(input, output);
    }

    [Fact]
    public void R13ReduceLessAndGreater()
    {
        int[] input = [3, 1, 4];
        var minOut = new int[3];
        var maxOut = new int[3];
        launch(1, 3, () =>
        {
            var block = this_thread_block();
            minOut[threadIdx.x] = reduce(block, input[threadIdx.x], new less<int>());
            maxOut[threadIdx.x] = reduce(block, input[threadIdx.x], new greater<int>());
        });

        Assert.All(minOut, value => Assert.Equal(1, value));
        Assert.All(maxOut, value => Assert.Equal(4, value));
    }

    [Fact]
    public void R14ReduceStoreAsyncWritesPointerAndAtomicTargets()
    {
        var ptrTarget = 0;
        var atomicTarget = 0;
        launch(1, 4, () =>
        {
            var block = this_thread_block();
            var atomic = new CudaAtomicRef<int>(ref atomicTarget);
            reduce_store_async(block, ref ptrTarget, (int)threadIdx.x + 1, new plus<int>());
            reduce_store_async(block, atomic, (int)threadIdx.x + 1, new plus<int>());
            block.sync();
        });

        Assert.Equal(10, ptrTarget);
        Assert.Equal(10, atomicTarget);
    }

    [Fact]
    public void R15InvokeOneRunsOnce()
    {
        var counter = 0;
        launch(1, 32, () =>
        {
            var block = this_thread_block();
            invoke_one(block, () => Interlocked.Increment(ref counter));
            block.sync();
        });

        Assert.Equal(1, counter);
    }

    [Fact]
    public void R16AlignedSizeTRejectsUnalignedSize()
    {
        var src = new byte[40];
        var dst = new byte[40];
        Assert.Throws<ArgumentException>(() => launch(1, 1, () =>
        {
            var block = this_thread_block();
            memcpy_async(block, dst.AsSpan(), src.AsSpan(), new aligned_size_t(16, 40));
        }));
    }

    [Fact]
    public void InclusiveScanUpdateAndLambdaExclusiveScanWork()
    {
        var output = new int[4];
        var exclusiveLambda = new int[4];
        var target = 10;

        launch(1, 4, () =>
        {
            var block = this_thread_block();
            var val = (int)threadIdx.x + 1;
            output[threadIdx.x] = inclusive_scan_update(block, new CudaAtomicRef<int>(ref target), val);
            exclusiveLambda[threadIdx.x] = exclusive_scan(block, val, (a, b) => a + b);
        });

        Assert.Equal([11, 13, 16, 20], output);
        Assert.Equal(20, target);
        Assert.Equal([0, 1, 3, 6], exclusiveLambda);
    }

    [Fact]
    public void MemcpyAsyncRejectsOverlapAndMisalignmentAndSupportsAlignedLayouts()
    {
        var buffer = new int[8];
        Assert.Throws<ArgumentException>(() => launch(1, 1, () =>
        {
            var block = this_thread_block();
            memcpy_async(block, buffer.AsSpan(0, 4), buffer.AsSpan(2, 4), 16);
        }));

        unsafe
        {
            var srcAddr = (nint)NativeMemory.AlignedAlloc(32, 16);
            var dstAddr = (nint)NativeMemory.AlignedAlloc(32, 16);
            try
            {
                var srcInit = new Span<byte>((void*)srcAddr, 32);
                for (var i = 0; i < 32; i++)
                {
                    srcInit[i] = (byte)(i + 1);
                }

                Assert.Throws<ArgumentException>(() => launch(1, 1, () =>
                {
                    var block = this_thread_block();
                    memcpy_async(
                        block,
                        new Span<byte>((void*)(dstAddr + 4), 16),
                        new ReadOnlySpan<byte>((void*)srcAddr, 16),
                        new aligned_size_t(16, 16));
                }));

                launch(1, 4, () =>
                {
                    var block = this_thread_block();
                    var layout = new aligned_size_t(16, 32);
                    memcpy_async(
                        block,
                        new Span<byte>((void*)dstAddr, 32),
                        layout,
                        new ReadOnlySpan<byte>((void*)srcAddr, 32),
                        layout);
                    wait_prior(block, 0);
                });

                Assert.Equal(
                    new ReadOnlySpan<byte>((void*)srcAddr, 32).ToArray(),
                    new ReadOnlySpan<byte>((void*)dstAddr, 32).ToArray());
            }
            finally
            {
                NativeMemory.AlignedFree((void*)srcAddr);
                NativeMemory.AlignedFree((void*)dstAddr);
            }
        }
    }
}
