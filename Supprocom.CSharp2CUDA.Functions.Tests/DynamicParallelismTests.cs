using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

[Collection("DeviceHeap")]
public sealed class DynamicParallelismTests
{
    [Fact]
    public void D1ParentWritesAreVisibleToChildKernel()
    {
        var values = new int[4];
        launch(1, 4, () =>
        {
            values[threadIdx.x] = (int)threadIdx.x;
            __syncthreads();
            if (threadIdx.x == 0)
            {
                launch(1, 4, () => values[threadIdx.x] += 1);
            }
        });

        Assert.Equal([1, 2, 3, 4], values);
    }

    [Fact]
    public void D2TailStreamLaunchesRunAfterParentInOrder()
    {
        var x = 0;
        var y = 0;
        launch(1, 1, () =>
        {
            launch(1, 1, 0, cudaStreamTailLaunch, () => x = 1);
            launch(1, 1, 0, cudaStreamTailLaunch, () => y = x * 10);
            x = 5;
        });

        Assert.Equal(1, x);
        Assert.Equal(10, y);
    }

    [Fact]
    public void D3RecursiveKernelCountsAllLevels()
    {
        var count = 0;
        void Recurse(int n)
        {
            Interlocked.Increment(ref count);
            if (n > 0)
            {
                launch(1, 1, () => Recurse(n - 1));
            }
        }

        launch(1, 1, () => Recurse(5));
        Assert.Equal(6, count);
    }

    [Fact]
    public void D4ParentBlockIdxAndGridDimAreUnchangedAfterChild()
    {
        uint3 beforeBlock = default;
        uint3 afterBlock = default;
        dim3 beforeGrid = default;
        dim3 afterGrid = default;

        launch(new dim3(2, 1, 1), 1, () =>
        {
            if (blockIdx.x == 1)
            {
                beforeBlock = blockIdx;
                beforeGrid = gridDim;
                launch(new dim3(3, 2, 1), 4, () => _ = threadIdx);
                afterBlock = blockIdx;
                afterGrid = gridDim;
            }
        });

        Assert.Equal((beforeBlock.x, beforeBlock.y, beforeBlock.z), (afterBlock.x, afterBlock.y, afterBlock.z));
        Assert.Equal((beforeGrid.x, beforeGrid.y, beforeGrid.z), (afterGrid.x, afterGrid.y, afterGrid.z));
    }

    [Fact]
    public void D5ChildTrapStopsParentAndThrowsFromOuterLaunch() =>
        Assert.Throws<InvalidOperationException>(() =>
            launch(1, 2, () =>
            {
                if (threadIdx.x == 0)
                {
                    launch(1, 1, __trap);
                }

                __syncthreads();
            }));

    [Fact]
    public void D6ZeroGridDimensionSetsLastErrorWithoutThrowing()
    {
        var first = -1;
        var second = -1;
        launch(1, 1, () =>
        {
            launch(new dim3(0, 1, 1), 1, () => { });
            first = cudaGetLastError();
            second = cudaGetLastError();
        });

        Assert.Equal((int)cudaError_t.cudaErrorInvalidValue, first);
        Assert.Equal((int)cudaError_t.cudaSuccess, second);
    }

    [Fact]
    public void D7ChildLaunchWhilePeersWaitAtSyncthreadsEnds()
    {
        var childRan = 0;
        launch(1, 4, () =>
        {
            if (threadIdx.x == 0)
            {
                launch(1, 2, () => Interlocked.Increment(ref childRan));
            }

            __syncthreads();
        });

        Assert.Equal(2, childRan);
    }

    [Fact]
    public unsafe void D8MemsetAsyncAndMemcpyAsyncCopyBytes()
    {
        var first = new byte[4];
        var second = new byte[4];
        var memsetErr = -1;
        var memcpyErr = -1;
        fixed (byte* pFirst = first)
        fixed (byte* pSecond = second)
        {
            var dst1 = pFirst;
            var dst2 = pSecond;
            launch(1, 1, () =>
            {
                memsetErr = cudaMemsetAsync(dst1, 0xAB, 4);
                memcpyErr = cudaMemcpyAsync(dst2, dst1, 4, cudaMemcpyKind.cudaMemcpyDeviceToDevice);
            });
        }

        Assert.Equal(0, memsetErr);
        Assert.Equal(0, memcpyErr);
        Assert.Equal([0xAB, 0xAB, 0xAB, 0xAB], first);
        Assert.Equal([0xAB, 0xAB, 0xAB, 0xAB], second);
    }

    [Fact]
    public unsafe void D9CudaMallocAndFreeInsideAKernel()
    {
        var err1 = -1;
        var freeErr = -1;
        var err2 = -1;
        nint addr1 = 0;
        nint addr2 = 0;

        launch(1, 1, () =>
        {
            err1 = cudaMalloc(out var p1, 64);
            addr1 = (nint)p1;
            freeErr = cudaFree(p1);
            err2 = cudaMalloc(out var p2, 64);
            addr2 = (nint)p2;
            _ = cudaFree(p2);
        });

        Assert.Equal(0, err1);
        Assert.Equal(0, freeErr);
        Assert.Equal(0, err2);
        Assert.NotEqual(0, addr1);
        Assert.NotEqual(0, addr2);
    }

    [Fact]
    public void D10StreamAndEventFlagValidation()
    {
        var streamErr = -1;
        var eventErr = -1;
        var eventTimingErr = -1;
        var eventBothErr = -1;
        launch(1, 1, () =>
        {
            streamErr = cudaStreamCreateWithFlags(out _, 0);
            eventErr = cudaEventCreateWithFlags(out _, 0);
            eventTimingErr = cudaEventCreateWithFlags(out var evt1, cudaEventDisableTiming);
            eventBothErr = cudaEventCreateWithFlags(out var evt2, cudaEventDisableTiming | cudaEventBlockingSync);
            _ = cudaEventDestroy(evt1);
            _ = cudaEventDestroy(evt2);
        });

        Assert.Equal((int)cudaError_t.cudaErrorInvalidValue, streamErr);
        Assert.Equal((int)cudaError_t.cudaErrorInvalidValue, eventErr);
        Assert.Equal(0, eventTimingErr);
        Assert.Equal(0, eventBothErr);
    }

    [Fact]
    public void D11PeekDoesNotClearLastError()
    {
        var returned = -1;
        var peeked = -1;
        var cleared = -1;
        var after = -1;
        launch(1, 1, () =>
        {
            returned = cudaDeviceGetAttribute(out _, (cudaDeviceAttr)999, 0);
            peeked = cudaPeekAtLastError();
            cleared = cudaGetLastError();
            after = cudaGetLastError();
        });

        Assert.Equal(1, returned);
        Assert.Equal(1, peeked);
        Assert.Equal(1, cleared);
        Assert.Equal(0, after);
    }

    [Fact]
    public unsafe void D12ParameterBufferPassesDataToCudaLaunchDevice()
    {
        var stored = 0;
        var launchErr = -1;
        var aligned = false;

        launch(1, 1, () =>
        {
            var buffer = cudaGetParameterBuffer(1, sizeof(int));
            aligned = (nuint)buffer % 64 == 0;
            *(int*)buffer = 7;
            launchErr = cudaLaunchDevice(
                param => stored = *(int*)param,
                buffer,
                new dim3(1),
                new dim3(1),
                0,
                default);
        });

        Assert.True(aligned);
        Assert.Equal(0, launchErr);
        Assert.Equal(7, stored);
    }

    [Fact]
    public unsafe void ParameterBufferOfADroppedTailLaunchIsFreed()
    {
        nint saved = 0;
        var launchErr = -1;
        var ran = 0;

        Assert.Throws<InvalidOperationException>(() =>
            launch(1, 1, () =>
            {
                var buffer = cudaGetParameterBuffer(1, sizeof(int));
                saved = (nint)buffer;
                launchErr = cudaLaunchDevice(
                    _ => ran++,
                    buffer,
                    new dim3(1),
                    new dim3(1),
                    0,
                    cudaStreamTailLaunch);
                throw new InvalidOperationException("boom");
            }));

        Assert.Equal(0, launchErr);
        Assert.Equal(0, ran);
        Assert.NotEqual(0, saved);

        // The heap refuses to free what is no longer allocated.
        Assert.Throws<InvalidOperationException>(() => free((void*)saved));
    }

    [Fact]
    public void D13OccupancyMaxPotentialBlockSizeOrder()
    {
        var err = -1;
        var minGridSize = 0;
        var blockSize = 0;
        launch(1, 1, () =>
            err = cudaOccupancyMaxPotentialBlockSize(out minGridSize, out blockSize, () => { }));

        Assert.Equal(0, err);
        Assert.Equal(2, minGridSize);
        Assert.Equal(1024, blockSize);
    }

    [Fact]
    public void D14DeviceAttributesAndLimits()
    {
        var attrOkErr = -1;
        var attrOkVal = 0;
        var attrBadErr = -1;
        var limitOkErr = -1;
        nuint limitOkVal = 0;
        var limitBadErr = -1;
        var setLimitBadErr = -1;
        var version = 0;

        launch(1, 1, () =>
        {
            attrOkErr = cudaDeviceGetAttribute(out attrOkVal, cudaDeviceAttr.cudaDevAttrWarpSize, 0);
            attrBadErr = cudaDeviceGetAttribute(out _, (cudaDeviceAttr)999, 0);
            limitOkErr = cudaDeviceGetLimit(out limitOkVal, cudaLimit.cudaLimitDevRuntimePendingLaunchCount);
            limitBadErr = cudaDeviceGetLimit(out _, (cudaLimit)0);
            setLimitBadErr = cudaDeviceSetLimit(cudaLimit.cudaLimitDevRuntimePendingLaunchCount, 1024);
            _ = cudaRuntimeGetVersion(out version);
        });

        Assert.Equal(0, attrOkErr);
        Assert.Equal(32, attrOkVal);
        Assert.Equal(1, attrBadErr);
        Assert.Equal(0, limitOkErr);
        Assert.Equal((nuint)2048, limitOkVal);
        Assert.Equal(215, limitBadErr);
        Assert.Equal(215, setLimitBadErr);
        Assert.Equal(13050, version);
    }

    [Fact]
    public void D15StreamCreateAndDoubleDestroy()
    {
        var createErr = -1;
        var destroy1 = -1;
        var destroy2 = -1;
        launch(1, 1, () =>
        {
            createErr = cudaStreamCreateWithFlags(out var stream, cudaStreamNonBlocking);
            destroy1 = cudaStreamDestroy(stream);
            destroy2 = cudaStreamDestroy(stream);
        });

        Assert.Equal(0, createErr);
        Assert.Equal(0, destroy1);
        Assert.Equal(400, destroy2);
    }

    [Fact]
    public unsafe void SharedMemoryPointerRejectedByRuntimeMemoryCalls()
    {
        var memcpyErr = 0;
        var memsetErr = 0;
        var dst = new byte[8];
        fixed (byte* pDst = dst)
        {
            var dest = pDst;
            launch(1, 1, () =>
            {
                var shared = sharedArray<byte>("s", 8);
                fixed (byte* pShared = shared)
                {
                    memcpyErr = cudaMemcpyAsync(dest, pShared, 8, cudaMemcpyKind.cudaMemcpyDeviceToDevice);
                    memsetErr = cudaMemsetAsync(pShared, 1, 8);
                }
            });
        }

        Assert.Equal(1, memcpyErr);
        Assert.Equal(1, memsetErr);
    }

    [Fact]
    public void TailLaunchQueueEnforcesPendingLimitOf2048()
    {
        var overflowErr = 0;
        var ran = 0;
        launch(1, 1, () =>
        {
            for (var i = 0; i < 2048; i++)
            {
                launch(1, 1, 0, cudaStreamTailLaunch, () => Interlocked.Increment(ref ran));
            }

            _ = cudaGetLastError();
            launch(1, 1, 0, cudaStreamTailLaunch, () => Interlocked.Increment(ref ran));
            overflowErr = cudaGetLastError();
        });

        Assert.Equal(701, overflowErr);
        Assert.Equal(2048, ran);
    }

    [Fact]
    public unsafe void QueriesHelpersAndTwoDThreeDMemOpsWork()
    {
        Assert.Equal("no error", cudaGetErrorString(0));
        Assert.Equal("cudaErrorInvalidValue", cudaGetErrorString(1));
        Assert.Equal("unrecognized error code", cudaGetErrorString(12345));
        Assert.Equal(0, cudaGetDeviceCount(out var count));
        Assert.Equal(1, count);
        Assert.Equal(0, cudaGetDevice(out var dev));
        Assert.Equal(0, dev);
        Assert.Equal(0, cudaDeviceGetCacheConfig(out var cache));
        Assert.Equal(cudaFuncCache.cudaFuncCachePreferNone, cache);
        Assert.Equal(0, cudaFuncGetAttributes(out var attrs, () => { }));
        Assert.Equal(1024, attrs.maxThreadsPerBlock);
        Assert.Equal(0, cudaOccupancyMaxPotentialBlockSizeVariableSMem(out var minGrid, out var blockSize, () => { }, _ => 0));
        Assert.Equal(2, minGrid);
        Assert.Equal(1024, blockSize);

        var src = new byte[12];
        var dst = new byte[12];
        fixed (byte* pSrc = src)
        fixed (byte* pDst = dst)
        {
            Assert.Equal(0, cudaMemset2DAsync(pSrc, 6, 0x33, 4, 2));
            Assert.Equal(0, cudaMemcpy2DAsync(pDst, 6, pSrc, 6, 4, 2, cudaMemcpyKind.cudaMemcpyDeviceToDevice));
            Assert.Equal((byte)0x33, dst[0]);
            Assert.Equal((byte)0x33, dst[9]);
            Assert.Equal((byte)0, dst[4]);

            var pitched = new cudaPitchedPtr { ptr = pDst, pitch = 6, xsize = 4, ysize = 2 };
            Assert.Equal(0, cudaMemset3DAsync(pitched, 0x55, new cudaExtent { width = 3, height = 2, depth = 1 }));
            Assert.Equal((byte)0x55, dst[0]);
            Assert.Equal((byte)0x55, dst[8]);
        }
    }
}
