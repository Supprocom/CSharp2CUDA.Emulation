using System.Runtime.InteropServices;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

[CollectionDefinition("DeviceHeap", DisableParallelization = true)]
[Collection("DeviceHeap")]
public sealed class DeviceHeapTests
{
    // A heap of the test's own size. Its block stays reserved until the process ends.
    private static DeviceHeap NewHeap(long limit)
    {
        var heap = new DeviceHeap();
        Assert.True(heap.TrySetLimit(limit));
        return heap;
    }

    [Fact]
    public void DefaultLimitIsEightMiB()
    {
        Assert.Equal(0, cudaDeviceGetLimit(out var limit, cudaLimit.cudaLimitMallocHeapSize));
        Assert.Equal((nuint)8388608, limit);
    }

    [Fact]
    public unsafe void CudaMallocIsNotBoundByTheDeviceHeap()
    {
        Assert.Equal(0, cudaMalloc(out var p, 16777216));
        Assert.True(p is not null);
        Assert.Equal((nuint)0, (nuint)p % 256);
        Assert.Equal(0, cudaFree(p));
        Assert.Equal(1, cudaFree(p));
        Assert.Equal(2, cudaMalloc(out var tooLarge, nuint.MaxValue));
        Assert.True(tooLarge is null);
        _ = cudaGetLastError();
    }

    [Fact]
    public unsafe void CudaFreeRefusesADeviceMallocPointer()
    {
        var p = malloc(16);
        Assert.Equal(1, cudaFree(p));
        free(p);
    }

    [Fact]
    public unsafe void H1MallocReturnsSixteenByteAlignedPointers()
    {
        var p1 = malloc(1);
        var p2 = malloc(17);
        try
        {
            Assert.True(p1 is not null);
            Assert.True(p2 is not null);
            Assert.NotEqual((nuint)p1, (nuint)p2);
            Assert.Equal((nuint)0, (nuint)p1 % 16);
            Assert.Equal((nuint)0, (nuint)p2 % 16);
        }
        finally
        {
            free(p1);
            free(p2);
        }
    }

    [Fact]
    public void H2RoundedUpSizesExhaustSixtyFourByteHeap()
    {
        var heap = NewHeap(64);
        var p1 = heap.Allocate(17, 16);
        var p2 = heap.Allocate(32, 16);
        var p3 = heap.Allocate(1, 16);
        try
        {
            Assert.NotEqual((nuint)0, p1);
            Assert.NotEqual((nuint)0, p2);
            Assert.Equal((nuint)0, p3);
        }
        finally
        {
            heap.Free(p1);
            heap.Free(p2);
        }
    }

    [Fact]
    public void H3AllocationLargerThanHeapReturnsNull() =>
        Assert.Equal((nuint)0, NewHeap(64).Allocate(65, 16));

    [Fact]
    public void H4FreeReclaimsEntireHeapForReuse()
    {
        var heap = NewHeap(64);
        var p1 = heap.Allocate(64, 16);
        Assert.NotEqual((nuint)0, p1);
        heap.Free(p1);
        var p2 = heap.Allocate(64, 16);
        try
        {
            Assert.NotEqual((nuint)0, p2);
        }
        finally
        {
            heap.Free(p2);
        }
    }

    [Fact]
    public unsafe void H5AllocationPersistsAcrossLaunches()
    {
        nint saved = 0;
        var readBack = 0;

        launch(1, 1, () =>
        {
            var p = (int*)malloc(sizeof(int));
            *p = 42;
            saved = (nint)p;
        });

        try
        {
            launch(1, 1, () => readBack = *(int*)saved);
            Assert.Equal(42, readBack);
        }
        finally
        {
            free((void*)saved);
        }
    }

    [Fact]
    public unsafe void H6AllBlocksShareOneHeapAndPointersPersist()
    {
        var pointers = new nint[3];
        var values = new int[3];

        launch(3, 1, () =>
        {
            var b = (int)blockIdx.x;
            var p = (int*)malloc(16);
            *p = 100 + b;
            pointers[b] = (nint)p;
        });

        try
        {
            Assert.Equal(3, pointers.Distinct().Count());
            Assert.All(pointers, ptr => Assert.NotEqual(0, ptr));

            launch(1, 1, () =>
            {
                for (var i = 0; i < 3; i++)
                {
                    values[i] = *(int*)pointers[i];
                }
            });

            Assert.Equal([100, 101, 102], values);
        }
        finally
        {
            foreach (var ptr in pointers)
            {
                free((void*)ptr);
            }
        }
    }

    [Fact]
    public unsafe void H7OneThreadAllocatesAndAnotherThreadFreesAfterSync()
    {
        nint sharedPointer = 0;
        var allocated = false;

        launch(1, 2, () =>
        {
            if (threadIdx.x == 0)
            {
                sharedPointer = (nint)malloc(32);
                Volatile.Write(ref allocated, sharedPointer != 0);
            }

            __syncthreads();

            if (threadIdx.x == 1)
            {
                free((void*)sharedPointer);
            }
        });

        Assert.True(allocated);
    }

    [Fact]
    public unsafe void H8FreeNullHasNoEffect()
    {
        free(null);
        cuda_std_free(null);
    }

    [Fact]
    public unsafe void H9AlignedDeviceMallocHonorsLargeAlignment()
    {
        var prefix = malloc(1);
        var aligned = __nv_aligned_device_malloc(10, 256);
        try
        {
            Assert.True(prefix is not null);
            Assert.True(aligned is not null);
            Assert.Equal((nuint)0, (nuint)aligned % 256);
            Assert.NotEqual((nuint)prefix, (nuint)aligned);
        }
        finally
        {
            free(aligned);
            free(prefix);
        }
    }

    [Fact]
    public unsafe void H10AlignedMallocRejectsZeroAndNonPowerOfTwo()
    {
        Assert.True(__nv_aligned_device_malloc(10, 3) is null);
        Assert.True(__nv_aligned_device_malloc(10, 0) is null);
        Assert.True(cuda_std_aligned_alloc(3, 10) is null);
        Assert.True(cuda_std_aligned_alloc(0, 10) is null);
    }

    [Fact]
    public unsafe void H11ConcurrentMallocProducesDisjointRanges()
    {
        const int threadCount = 64;
        var pointers = new nint[threadCount];
        var intact = new bool[threadCount];

        launch(1, threadCount, () =>
        {
            var rank = (int)threadIdx.x;
            var block = (byte*)malloc(64);
            pointers[rank] = (nint)block;
            for (var i = 0; i < 64; i++)
            {
                block[i] = (byte)rank;
            }

            __syncthreads();

            var ok = true;
            for (var i = 0; i < 64; i++)
            {
                ok &= block[i] == (byte)rank;
            }

            intact[rank] = ok;
        });

        try
        {
            Assert.All(pointers, ptr => Assert.NotEqual(0, ptr));
            Assert.All(intact, Assert.True);

            var sorted = pointers.Select(p => (nuint)p).Order().ToArray();
            for (var i = 1; i < sorted.Length; i++)
            {
                Assert.True(sorted[i] >= sorted[i - 1] + 64);
            }
        }
        finally
        {
            foreach (var ptr in pointers)
            {
                free((void*)ptr);
            }
        }
    }

    [Fact]
    public unsafe void H12CallocOverflowReturnsNull()
    {
        var result = cuda_std_calloc(nuint.MaxValue / 2, 4);
        Assert.True(result is null);
    }

    [Fact]
    public unsafe void H13MemsetTruncatesValueToByteAndReturnsPointer()
    {
        var buffer = (byte*)malloc(8);
        try
        {
            for (var i = 0; i < 8; i++)
            {
                buffer[i] = 0x11;
            }

            var returned = memset(buffer, 0x1FF, 4);
            Assert.Equal((nuint)buffer, (nuint)returned);
            Assert.Equal(new byte[] { 0xFF, 0xFF, 0xFF, 0xFF, 0x11, 0x11, 0x11, 0x11 }, new ReadOnlySpan<byte>(buffer, 8).ToArray());
        }
        finally
        {
            free(buffer);
        }
    }

    [Fact]
    public unsafe void H14AllocaReturnsDistinctSixteenAlignedBlocksOutsideHeapLimit()
    {
        Assert.Equal(0, cudaDeviceGetLimit(out var limit, cudaLimit.cudaLimitMallocHeapSize));
        Assert.True(malloc(limit + 16) is null);
        nuint first = 0;
        nuint second = 0;
        nuint overLimit = 0;

        launch(1, 1, () =>
        {
            var p1 = alloca(3);
            var p2 = alloca(3);
            first = (nuint)p1;
            second = (nuint)p2;
            overLimit = (nuint)alloca(limit + 16);
        });

        Assert.NotEqual((nuint)0, first);
        Assert.NotEqual((nuint)0, second);
        Assert.NotEqual((nuint)0, overLimit);
        Assert.NotEqual(first, second);
        Assert.Equal((nuint)0, first % 16);
        Assert.Equal((nuint)0, second % 16);
        Assert.Equal(0L, ThreadAlloca.LiveAllocaBytes);
    }

    [Fact]
    public unsafe void H15AllocaIsFreedAfterEachOfTenThousandLaunches()
    {
        long observedInside = 0;
        for (var i = 0; i < 10_000; i++)
        {
            launch(1, 1, () =>
            {
                var p = (byte*)alloca(1024);
                p[0] = 0x5A;
                if (i == 0)
                {
                    observedInside = ThreadAlloca.LiveAllocaBytes;
                }
            });

            Assert.Equal(0L, ThreadAlloca.LiveAllocaBytes);
        }

        Assert.Equal(1024L, observedInside);
    }

    [Fact]
    public unsafe void AllocaIsFreedWhenKernelThrows()
    {
        Assert.Throws<InvalidOperationException>(() =>
            launch(1, 1, () =>
            {
                _ = alloca(512);
                throw new InvalidOperationException("boom");
            }));

        Assert.Equal(0L, ThreadAlloca.LiveAllocaBytes);
    }

    [Fact]
    public unsafe void MallocZeroReturnsUniqueFreeablePointerAndDoubleFreeOrForeignThrows()
    {
        var p1 = malloc(0);
        var p2 = malloc(0);
        Assert.True(p1 is not null);
        Assert.True(p2 is not null);
        Assert.NotEqual((nuint)p1, (nuint)p2);
        free(p1);
        free(p2);

        Assert.Throws<InvalidOperationException>(() => free(p1));

        var local = 42;
        var localAddress = (nint)(&local);
        Assert.Throws<InvalidOperationException>(() => free((void*)localAddress));

        Assert.Throws<InvalidOperationException>(() =>
            launch(1, 1, () =>
            {
                var stackBlock = alloca(16);
                free(stackBlock);
            }));
    }

    [Fact]
    public unsafe void SetLimitMallocHeapSizeIsRefusedAfterMallocAndValidatesArguments()
    {
        var p = (int*)malloc(sizeof(int));
        Assert.True(p is not null);
        *p = 42;
        Assert.Equal((int)cudaError_t.cudaErrorInvalidValue, cudaDeviceSetLimit(cudaLimit.cudaLimitMallocHeapSize, 128));
        Assert.Equal(0, cudaDeviceGetLimit(out var keptLimit, cudaLimit.cudaLimitMallocHeapSize));
        Assert.Equal((nuint)8388608, keptLimit);
        Assert.Equal(42, *p);
        free(p);
        Assert.Equal((int)cudaError_t.cudaErrorInvalidValue, cudaDeviceSetLimit(cudaLimit.cudaLimitMallocHeapSize, unchecked((nuint)long.MaxValue) + 1));
        Assert.Equal((int)cudaError_t.cudaErrorUnsupportedLimit, cudaDeviceSetLimit(cudaLimit.cudaLimitPrintfFifoSize, 1024));
        Assert.Equal((int)cudaError_t.cudaErrorUnsupportedLimit, cudaDeviceSetLimit(cudaLimit.cudaLimitDevRuntimePendingLaunchCount, 1024));
        Assert.Equal((int)cudaError_t.cudaErrorUnsupportedLimit, cudaDeviceSetLimit((cudaLimit)0, 1024));
        _ = cudaGetLastError();
    }

    [Fact]
    public unsafe void CudaStdFunctionsAndMemcpyWorkAndMallocDoesNotZero()
    {
        var p = (byte*)cuda_std_malloc(32);
        Assert.True(p is not null);
        _ = memset(p, 0xA5, 32);
        cuda_std_free(p);

        var reused = (byte*)malloc(32);
        Assert.Equal((nuint)p, (nuint)reused);
        Assert.Equal((byte)0xA5, reused[0]);
        cuda_std_free(reused);

        var zeroed = (byte*)cuda_std_calloc(4, 8);
        Assert.True(zeroed is not null);
        Assert.All(new ReadOnlySpan<byte>(zeroed, 32).ToArray(), b => Assert.Equal(0, b));

        var src = (byte*)cuda_std_aligned_alloc(64, 16);
        Assert.True(src is not null);
        Assert.Equal((nuint)0, (nuint)src % 64);
        for (var i = 0; i < 16; i++)
        {
            src[i] = (byte)(i + 1);
        }

        var ret = memcpy(zeroed, src, 16);
        Assert.Equal((nuint)zeroed, (nuint)ret);
        Assert.Equal(Enumerable.Range(1, 16).Select(i => (byte)i).ToArray(), new ReadOnlySpan<byte>(zeroed, 16).ToArray());

        Assert.Equal((nuint)zeroed, (nuint)memcpy(zeroed, src, 0));
        cuda_std_free(src);
        cuda_std_free(zeroed);
    }

    [Fact]
    public unsafe void NewArrayAndDeleteArrayAllocateReadWriteAndReclaim()
    {
        Assert.Equal(0, cudaDeviceGetLimit(out var limit, cudaLimit.cudaLimitMallocHeapSize));
        var wholeHeap = (int)(limit / sizeof(int));
        var first = new_array<int>(16);
        for (var i = 0; i < first.Length; i++)
        {
            first[i] = i * 3;
        }

        Assert.Throws<InvalidOperationException>(() => new_array<int>(wholeHeap));
        Assert.Throws<ArgumentOutOfRangeException>(() => new_array<int>(-1));

        for (var i = 0; i < first.Length; i++)
        {
            Assert.Equal(i * 3, first[i]);
        }

        nuint firstAddress;
        fixed (int* address = first)
        {
            firstAddress = (nuint)address;
        }

        delete_array(first);

        // The heap gives out the first free range that fits, so freed space is handed out again.
        var second = new_array<int>(16);
        fixed (int* address = second)
        {
            Assert.Equal(firstAddress, (nuint)address);
        }

        delete_array(second);

        var empty = new_array<int>(0);
        Assert.True(empty.IsEmpty);
        delete_array(empty);
        delete_array(Span<int>.Empty);
    }

    [Fact]
    public unsafe void HeapPointerReportsGlobalAndNotShared()
    {
        uint isGlobalPtr = 0;
        uint isGlobalRef = 0;
        uint isSharedPtr = 1;
        uint isSharedRef = 1;

        var p = (int*)malloc(sizeof(int));
        try
        {
            launch(1, 1, () =>
            {
                isGlobalPtr = __isGlobal(p);
                isGlobalRef = __isGlobal(ref *p);
                isSharedPtr = __isShared(p);
                isSharedRef = __isShared(ref *p);
            });

            Assert.Equal(1U, isGlobalPtr);
            Assert.Equal(1U, isGlobalRef);
            Assert.Equal(0U, isSharedPtr);
            Assert.Equal(0U, isSharedRef);
        }
        finally
        {
            free(p);
        }
    }
}
