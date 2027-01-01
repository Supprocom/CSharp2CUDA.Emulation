using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class BulkCopyTests
{
    [Fact]
    public void TensorMapSizeIs128Bytes() =>
        Assert.Equal(128, Unsafe.SizeOf<CUtensorMap>());

    [Theory]
    [InlineData(0, 0, new[] { 0, 1, 2, 3, 100, 101, 102, 103 })]
    [InlineData(6, 3, new[] { 306, 307, 0, 0, 0, 0, 0, 0 })]
    [InlineData(-2, 0, new[] { 0, 0, 0, 1, 0, 0, 100, 101 })]
    public unsafe void T1ToT3TwoDimensionalLoadMatchesExpected(int c0, int c1, int[] expected)
    {
        var global = AllocateGrid(out var map, CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE);
        var actual = new int[8];
        try
        {
            var mapPtr = &map;
            {
                var mapAddr = (nint)mapPtr;
                CudaCalls.launch(1, 1, () =>
                {
                    var shared = AlignShared128(CudaCalls.sharedArray<byte>("smem", 256));
                    ref var bar = ref CudaCalls.shared<CudaBarrier>("bar");
                    CudaCalls.init(ref bar, 1);
                    CudaCalls.cp_async_bulk_tensor_2d_global_to_shared(shared, (CUtensorMap*)mapAddr, c0, c1, ref bar);
                    var token = CudaCalls.barrier_arrive_tx(ref bar, 1, 32);
                    bar.wait(token);
                    new ReadOnlySpan<int>(shared, 8).CopyTo(actual);
                });
            }

            Assert.Equal(expected, actual);
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void T4BothIssueOrdersCompleteAndT5UnderfillTimesOut()
    {
        var global = AllocateGrid(out var map, CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE);
        var copyFirstDone = false;
        var arriveFirstDone = false;
        var underfillTimedOut = false;
        try
        {
            var mapPtr = &map;
            {
                var mapAddr = (nint)mapPtr;
                CudaCalls.launch(1, 1, () =>
                {
                    var shared = AlignShared128(CudaCalls.sharedArray<byte>("smem", 256));
                    ref var bar = ref CudaCalls.shared<CudaBarrier>("bar");
                    CudaCalls.init(ref bar, 1);
                    CudaCalls.cp_async_bulk_tensor_2d_global_to_shared(shared, (CUtensorMap*)mapAddr, 0, 0, ref bar);
                    var t1 = CudaCalls.barrier_arrive_tx(ref bar, 1, 32);
                    bar.wait(t1);
                    copyFirstDone = true;

                    CudaCalls.barrier_expect_tx(ref bar, 32);
                    var t2 = bar.arrive(1);
                    CudaCalls.cp_async_bulk_tensor_2d_global_to_shared(shared, (CUtensorMap*)mapAddr, 0, 0, ref bar);
                    bar.wait(t2);
                    arriveFirstDone = true;

                    CudaCalls.init(ref bar, 1);
                    CudaCalls.cp_async_bulk_tensor_2d_global_to_shared(shared, (CUtensorMap*)mapAddr, 0, 0, ref bar);
                    var t3 = CudaCalls.barrier_arrive_tx(ref bar, 1, 64);
                    ref var native = ref CudaCalls.barrier_native_handle(ref bar);
                    underfillTimedOut = !CudaCalls.__mbarrier_try_wait(ref native, t3._token, 1000);
                });
            }

            Assert.True(copyFirstDone);
            Assert.True(arriveFirstDone);
            Assert.True(underfillTimedOut);
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void T6WriteBackAtSixThreeModifiesOnlyInBoundsElements()
    {
        var global = AllocateGrid(out var map, CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE);
        try
        {
            var mapPtr = &map;
            {
                var mapAddr = (nint)mapPtr;
                CudaCalls.launch(1, 1, () =>
                {
                    var shared = AlignShared128(CudaCalls.sharedArray<byte>("smem", 256));
                    var box = new Span<int>(shared, 8);
                    for (var i = 0; i < 8; i++)
                    {
                        box[i] = 900 + i;
                    }

                    CudaCalls.fence_proxy_async_shared_cta();
                    CudaCalls.cp_async_bulk_tensor_2d_shared_to_global((CUtensorMap*)mapAddr, 6, 3, shared);
                    CudaCalls.cp_async_bulk_commit_group();
                    CudaCalls.cp_async_bulk_wait_group_read(0);
                });
            }

            int[] expected = [.. Enumerable.Range(0, GridInts).Select(GridValue)];
            expected[(3 * 8) + 6] = 900;
            expected[(3 * 8) + 7] = 901;
            Assert.Equal(expected, new ReadOnlySpan<int>(global, GridInts).ToArray());
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void T7UnalignedGlobalStrideAndNegativeWriteThrowArgumentException()
    {
        var global = (int*)NativeMemory.AlignedAlloc(32 * sizeof(int), 32);
        var validGrid = AllocateGrid(out var validMap, CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE);
        try
        {
            ulong[] dims = [8, 4];
            uint[] box = [4, 2];
            uint[] elemStrides = [1, 1];
            ulong[] stride4 = [4];
            ulong[] stride20 = [20];
            fixed (ulong* gd = dims, gs4 = stride4, gs20 = stride20)
            fixed (uint* bd = box, es = elemStrides)
            {
                AssertEncodeThrows(global, gd, gs4, bd, es);
                AssertEncodeThrows(global, gd, gs20, bd, es);
            }

            var mapPtr = &validMap;
            {
                var mapAddr = (nint)mapPtr;
                _ = Assert.Throws<ArgumentException>(() =>
                    CudaCalls.launch(1, 1, () =>
                    {
                        var shared = AlignShared128(CudaCalls.sharedArray<byte>("smem", 256));
                        CudaCalls.cp_async_bulk_tensor_2d_shared_to_global((CUtensorMap*)mapAddr, -1, 0, shared);
                    }));
            }
        }
        finally
        {
            NativeMemory.AlignedFree(validGrid);
            NativeMemory.AlignedFree(global);
        }
    }

    [Theory]
    [InlineData(0, 0, 1, 32, 32)]
    [InlineData(1, 0, 1, 16, 0)]
    [InlineData(2, 0, 3, 16, 32)]
    [InlineData(4, 0, 1, 32, 48)]
    [InlineData(3, 0, 5, 16, 64)]
    [InlineData(3, 1, 3, 0, 96)]
    [InlineData(3, 2, 1, 0, 40)]
    [InlineData(3, 3, 1, 0, 64)]
    public void AllPtxSwizzleModesAndAtomicityMatchSpecification(
        byte mode,
        byte atomicity,
        int row,
        int colByte,
        int expected)
    {
        var mapped = TensorMapOps.SwizzleByteOffset(row, colByte, mode, atomicity);
        var inverse = TensorMapOps.SwizzleByteOffset(row, mapped, mode, atomicity);

        Assert.Equal(expected, mapped);
        Assert.Equal(colByte, inverse);
    }

    [Fact]
    public unsafe void Interleave16BLayoutMatchesNc8Dhwc8()
    {
        const int c = 16;
        const int w = 2;
        const int h = 2;
        var global = (ushort*)NativeMemory.AlignedAlloc(c * w * h * sizeof(ushort), 32);
        var roundTrip = new ushort[c * w * h];
        try
        {
            for (var i = 0; i < c * w * h; i++)
            {
                global[i] = (ushort)i;
            }

            var map = EncodeInterleaved3D(global, c, w, h, CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_16B);
            var mapPtr = &map;
            {
                var mapAddr = (nint)mapPtr;
                CudaCalls.launch(1, 1, () =>
                {
                    var shared = AlignShared128(CudaCalls.sharedArray<byte>("smem", 512));
                    ref var bar = ref CudaCalls.shared<ulong>("ptxbar");
                    CudaCalls.mbarrier_init(ref bar, 1);
                    CudaCalls.fence_mbarrier_init(CudaCalls.scope_cta);
                    var token = CudaCalls.mbarrier_arrive_expect_tx(CudaCalls.sem_release, CudaCalls.scope_cta, CudaCalls.space_shared, ref bar, 128);
                    CudaCalls.cp_async_bulk_tensor(CudaCalls.space_shared, CudaCalls.space_global, shared, (CUtensorMap*)mapAddr, [0, 0, 0], ref bar);
                    Assert.True(CudaCalls.mbarrier_try_wait(ref bar, token));
                    Assert.True(CudaCalls.mbarrier_try_wait_parity(CudaCalls.sem_acquire, CudaCalls.scope_cta, ref bar, false));
                    new ReadOnlySpan<ushort>(shared, c * w * h).CopyTo(roundTrip);
                });
            }

            // NC/8DHWC8 places slice 0 (channels 0..7) for all (w,h) before slice 1 (channels 8..15).
            Assert.Equal((ushort)0, roundTrip[0]);
            Assert.Equal((ushort)16, roundTrip[8]);
            Assert.Equal((ushort)8, roundTrip[32]);
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void TensormapReplaceAllFieldsAndFencesWork()
    {
        var global = (ushort*)NativeMemory.AlignedAlloc(16 * 2 * 2 * sizeof(ushort), 32);
        var globalCopy = (CUtensorMap*)NativeMemory.AlignedAlloc(2 * 128, 64);
        try
        {
            var map = EncodeInterleaved3D(global, 16, 2, 2, CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_16B);
            var mapPtr = &map;
            {
                var mapAddr = (nint)mapPtr;
                CudaCalls.launch(1, 1, () =>
                {
                    CudaCalls.tensormap_replace_global_address(CudaCalls.space_global, (CUtensorMap*)mapAddr, global);
                    CudaCalls.tensormap_replace_rank(CudaCalls.space_global, (CUtensorMap*)mapAddr, 2);
                    CudaCalls.tensormap_replace_box_dim(CudaCalls.space_global, (CUtensorMap*)mapAddr, 0, 16);
                    CudaCalls.tensormap_replace_global_dim(CudaCalls.space_global, (CUtensorMap*)mapAddr, 0, 16);
                    CudaCalls.tensormap_replace_global_stride(CudaCalls.space_global, (CUtensorMap*)mapAddr, 0, 32);
                    CudaCalls.tensormap_replace_element_stride(CudaCalls.space_global, (CUtensorMap*)mapAddr, 0, 1);
                    CudaCalls.tensormap_replace_element_size(CudaCalls.space_global, (CUtensorMap*)mapAddr, 1, 2);
                    CudaCalls.tensormap_replace_elemtype(CudaCalls.space_global, (CUtensorMap*)mapAddr, (uint)CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT16);
                    CudaCalls.tensormap_replace_fill_mode(CudaCalls.space_global, (CUtensorMap*)mapAddr, (uint)CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
                    CudaCalls.tensormap_replace_interleave_layout(CudaCalls.space_global, (CUtensorMap*)mapAddr, (uint)CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_32B);
                    CudaCalls.tensormap_replace_swizzle_mode(CudaCalls.space_global, (CUtensorMap*)mapAddr, (uint)CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B);
                    CudaCalls.tensormap_replace_swizzle_atomicity(CudaCalls.space_global, (CUtensorMap*)mapAddr, 2);

                    CudaCalls.tensormap_cp_fenceproxy(CudaCalls.sem_release, CudaCalls.scope_sys, globalCopy, (CUtensorMap*)mapAddr, 128);
                    CudaCalls.tensormap_copy_fenceproxy(CudaCalls.sem_release, CudaCalls.scope_sys, globalCopy + 1, (CUtensorMap*)mapAddr, 128);
                    CudaCalls.fence_proxy_tensormap_generic(CudaCalls.sem_acquire, CudaCalls.scope_sys);
                    CudaCalls.fence_proxy_async(CudaCalls.sem_acq_rel, CudaCalls.scope_cta, CudaCalls.space_shared);
                    CudaCalls.fence_proxy_async_generic_sync_restrict(CudaCalls.sem_release, CudaCalls.space_shared, CudaCalls.scope_cluster);
                });
            }

            Assert.True(new ReadOnlySpan<byte>(globalCopy, 128).SequenceEqual(new ReadOnlySpan<byte>(globalCopy + 1, 128)));
            Assert.Equal((byte)3, globalCopy->Rank);
            Assert.Equal(2u, globalCopy->GetElementStride(1));
            Assert.Equal((byte)2, globalCopy->SwizzleAtomicity);
            Assert.Equal((byte)CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_32B, globalCopy->Interleave);
        }
        finally
        {
            NativeMemory.AlignedFree(globalCopy);
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void FloatOobFillWritesQuietNaNAndLinearBulkWorks()
    {
        var global = (float*)NativeMemory.AlignedAlloc(4 * sizeof(float), 32);
        var actual = new float[4];
        try
        {
            for (var i = 0; i < 4; i++)
            {
                global[i] = i + 1;
            }

            ulong[] dims = [4];
            uint[] box = [4];
            uint[] elemStrides = [1];
            CUtensorMap map;
            fixed (ulong* gd = dims)
            fixed (uint* bd = box, es = elemStrides)
            {
                Assert.Equal(0, CudaCalls.cuTensorMapEncodeTiled(
                    out map,
                    CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
                    1,
                    global,
                    gd,
                    null,
                    bd,
                    es,
                    CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
                    CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
                    CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
                    CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA));
            }

            var mapPtr = &map;
            {
                var mapAddr = (nint)mapPtr;
                CudaCalls.launch(1, 1, () =>
                {
                    var shared = AlignShared128(CudaCalls.sharedArray<byte>("smem", 256));
                    ref var bar = ref CudaCalls.shared<CudaBarrier>("bar");
                    CudaCalls.init(ref bar, 1);
                    CudaCalls.cp_async_bulk_tensor_1d_global_to_shared(shared, (CUtensorMap*)mapAddr, 2, ref bar);
                    var token = CudaCalls.barrier_arrive_tx(ref bar, 1, 16);
                    bar.wait(token);
                    new ReadOnlySpan<float>(shared, 4).CopyTo(actual);

                    CudaCalls.memcpy_async(shared, global, new aligned_size_t(16, 16), ref bar);
                    CudaCalls.cp_async_bulk(CudaCalls.space_shared, CudaCalls.space_global, shared, global, 16);
                });
            }

            Assert.Equal(3f, actual[0]);
            Assert.Equal(4f, actual[1]);
            Assert.True(float.IsNaN(actual[2]));
            Assert.True(float.IsNaN(actual[3]));
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    private static unsafe void AssertEncodeThrows(int* global, ulong* gd, ulong* gs, uint* bd, uint* es) =>
        _ = Assert.Throws<ArgumentException>(() =>
            CudaCalls.cuTensorMapEncodeTiled(
                out _,
                CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32,
                2,
                global,
                gd,
                gs,
                bd,
                es,
                CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
                CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
                CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));

    private static unsafe CUtensorMap EncodeInterleaved3D(ushort* global, int c, int w, int h, CUtensorMapInterleave interleave)
    {
        ulong[] dims = [(ulong)c, (ulong)w, (ulong)h];
        ulong[] strides = [(ulong)(c * sizeof(ushort)), (ulong)(c * w * sizeof(ushort))];
        uint[] box = [(uint)c, (uint)w, (uint)h];
        uint[] elemStrides = [1, 1, 1];
        fixed (ulong* gd = dims, gs = strides)
        fixed (uint* bd = box, es = elemStrides)
        {
            Assert.Equal(0, CudaCalls.cuTensorMapEncodeTiled(
                out var map,
                CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT16,
                3,
                global,
                gd,
                gs,
                bd,
                es,
                interleave,
                CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
                CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
            return map;
        }
    }

    // Four rows of eight belong to the grid; the four behind them show a store that isn't clipped.
    private const int GridInts = 64;

    private static int GridValue(int index) => index < 32 ? (100 * (index / 8)) + (index % 8) : -1;

    private static unsafe int* AllocateGrid(out CUtensorMap map, CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle)
    {
        var global = (int*)NativeMemory.AlignedAlloc(GridInts * sizeof(int), 32);
        for (var i = 0; i < GridInts; i++)
        {
            global[i] = GridValue(i);
        }

        ulong[] dims = [8, 4];
        ulong[] strides = [8 * sizeof(int)];
        uint[] box = [4, 2];
        uint[] elemStrides = [1, 1];
        fixed (ulong* gd = dims, gs = strides)
        fixed (uint* bd = box, es = elemStrides)
        {
            Assert.Equal(0, CudaCalls.cuTensorMapEncodeTiled(
                out map,
                CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32,
                2,
                global,
                gd,
                gs,
                bd,
                es,
                interleave,
                swizzle,
                CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        }

        return global;
    }

    private static unsafe byte* AlignShared128(Span<byte> shared)
    {
        fixed (byte* raw = shared)
        {
            var address = (nuint)raw;
            var aligned = (address + 127) & ~(nuint)127;
            return (byte*)aligned;
        }
    }
}
