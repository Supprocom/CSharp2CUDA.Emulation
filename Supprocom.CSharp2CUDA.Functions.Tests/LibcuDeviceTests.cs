using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class LibcuDeviceTests
{
    private const uint AllLanes = 0xFFFFFFFFu;

    [Fact]
    public void LanemaskLtMatchesRowsForEveryLane()
    {
        var masks = new uint[32];

        launch(1, 32, () =>
        {
            masks[threadIdx.x] = __lanemask_lt();
        });

        Assert.Equal(0u, masks[0]);
        Assert.Equal(1u, masks[1]);
        Assert.Equal(0x7FFFFFFFu, masks[31]);
        for (var lane = 0; lane < 32; lane++)
        {
            var expected = (1u << lane) - 1u;
            Assert.Equal(expected, masks[lane]);
        }
    }

    [Fact]
    public void AddressSpaceEnumValuesMatchSpecAndExcludeGeneric()
    {
        Assert.Equal(0, (int)cuda_device_address_space.global);
        Assert.Equal(1, (int)cuda_device_address_space.shared);
        Assert.Equal(2, (int)cuda_device_address_space.constant);
        Assert.Equal(3, (int)cuda_device_address_space.local);
        Assert.Equal(4, (int)cuda_device_address_space.grid_constant);
        Assert.Equal(5, (int)cuda_device_address_space.cluster_shared);
        Assert.Equal(6, Enum.GetValues<cuda_device_address_space>().Length);
        Assert.DoesNotContain("generic", Enum.GetNames<cuda_device_address_space>(), StringComparer.OrdinalIgnoreCase);
    }

    [Fact]
    public unsafe void IsAddressFromAndIsObjectFromAgreeWithIntrinsics()
    {
        var globalValue = 7;
        var results = new bool[12];

        launch(1, 1, () =>
        {
            var sharedData = sharedArray<int>("shared_addr", 4);
            sharedData[0] = 3;
            fixed (int* sharedPtr = &sharedData[0])
            {
                var globalPtr = (int*)Unsafe.AsPointer(ref globalValue);
                results[0] = is_address_from(sharedPtr, cuda_device_address_space.shared);
                results[1] = is_address_from(sharedPtr, cuda_device_address_space.global);
                results[2] = is_address_from(sharedPtr, cuda_device_address_space.cluster_shared);
                results[3] = is_address_from(sharedPtr, cuda_device_address_space.constant);
                results[4] = is_address_from(sharedPtr, cuda_device_address_space.local);
                results[5] = is_address_from(sharedPtr, cuda_device_address_space.grid_constant);
                results[6] = is_address_from(globalPtr, cuda_device_address_space.global);
                results[7] = is_address_from(globalPtr, cuda_device_address_space.shared);
            }

            results[8] = is_object_from(ref sharedData[0], cuda_device_address_space.shared);
            results[9] = is_object_from(ref sharedData[0], cuda_device_address_space.global);
            results[10] = is_object_from(ref globalValue, cuda_device_address_space.global);
            results[11] = is_object_from(ref globalValue, cuda_device_address_space.cluster_shared);
        });

        Assert.True(results[0]);
        Assert.False(results[1]);
        Assert.True(results[2]);
        Assert.False(results[3]);
        Assert.False(results[4]);
        Assert.False(results[5]);
        Assert.True(results[6]);
        Assert.False(results[7]);
        Assert.True(results[8]);
        Assert.False(results[9]);
        Assert.True(results[10]);
        Assert.False(results[11]);
    }

    [Fact]
    public unsafe void IsAddressFromRejectsUnknownSpace()
    {
        var value = 1;
        Assert.Throws<ArgumentOutOfRangeException>(() =>
        {
            var address = (int*)Unsafe.AsPointer(ref value);
            _ = is_address_from(address, (cuda_device_address_space)99);
        });
    }

    [Fact]
    public void WarpShuffleIdxHandlesDoubleWithoutTruncation()
    {
        var output = new double[32];
        var preds = new bool[32];
        var implicitOutput = new double[32];

        launch(1, 32, () =>
        {
            var value = threadIdx.x * 1.5;
            var res = warp_shuffle_idx(value, 4);
            output[threadIdx.x] = res.data;
            preds[threadIdx.x] = res.pred;
            implicitOutput[threadIdx.x] = res;
        });

        for (var lane = 0; lane < 32; lane++)
        {
            Assert.Equal(6.0, output[lane]);
            Assert.Equal(6.0, implicitOutput[lane]);
            Assert.True(preds[lane]);
        }
    }

    [Fact]
    public void WarpShuffleUpReturnsOwnValueAndFalsePredicateAtWindowStart()
    {
        var data = new int[32];
        var preds = new bool[32];
        var zeroPreds = new bool[32];

        launch(1, 32, () =>
        {
            var mine = (int)threadIdx.x + 100;
            var res = warp_shuffle_up(mine, 1);
            data[threadIdx.x] = res.data;
            preds[threadIdx.x] = res.pred;
            zeroPreds[threadIdx.x] = warp_shuffle_up(mine, 0).pred;
        });

        Assert.Equal(100, data[0]);
        Assert.False(preds[0]);
        Assert.Equal(100, data[1]);
        Assert.True(preds[1]);
        Assert.Equal(130, data[31]);
        Assert.True(preds[31]);
        Assert.All(zeroPreds, item => Assert.True(item));
    }

    [Fact]
    public void WarpShuffleDownAndXorRespectWindowAndPredicates()
    {
        var downData = new int[32];
        var downPred = new bool[32];
        var xorData = new int[32];
        var xorPred = new bool[32];

        launch(1, 32, () =>
        {
            var mine = (int)threadIdx.x;
            var down = warp_shuffle_down(mine, 2, AllLanes, 8);
            downData[threadIdx.x] = down.data;
            downPred[threadIdx.x] = down.pred;

            var xor = warp_shuffle_xor(mine, 3, AllLanes, 8);
            xorData[threadIdx.x] = xor.data;
            xorPred[threadIdx.x] = xor.pred;
        });

        Assert.Equal(2, downData[0]);
        Assert.True(downPred[0]);
        Assert.Equal(6, downData[6]);
        Assert.False(downPred[6]);
        Assert.Equal(7, downData[7]);
        Assert.False(downPred[7]);
        Assert.Equal(10, downData[8]);
        Assert.True(downPred[8]);

        Assert.Equal(3, xorData[0]);
        Assert.True(xorPred[0]);
        Assert.Equal(11, xorData[8]);
        Assert.True(xorPred[8]);
    }

    [Fact]
    public void WarpShuffleXorAllowsZeroMaskOnlyForWidthOne()
    {
        var data = new int[32];
        var preds = new bool[32];

        launch(1, 32, () =>
        {
            var mine = (int)threadIdx.x + 5;
            var res = warp_shuffle_xor(mine, 0, AllLanes, 1);
            data[threadIdx.x] = res.data;
            preds[threadIdx.x] = res.pred;
        });

        Assert.Equal(5, data[0]);
        Assert.True(preds[0]);
        Assert.Equal(36, data[31]);
        Assert.True(preds[31]);

        Assert.Throws<ArgumentOutOfRangeException>(() => launch(1, 32, () => _ = warp_shuffle_xor((int)threadIdx.x, 0)));
        Assert.Throws<ArgumentOutOfRangeException>(() => launch(1, 32, () => _ = warp_shuffle_xor((int)threadIdx.x, 1, AllLanes, 1)));
    }

    [Fact]
    public void WarpShuffleValidatesWidthDeltaAndLaneMask()
    {
        Assert.Throws<InvalidOperationException>(() => launch(1, 32, () => _ = warp_shuffle_idx((int)threadIdx.x, 0, AllLanes, 3)));
        Assert.Throws<InvalidOperationException>(() => launch(1, 32, () => _ = warp_shuffle_idx((int)threadIdx.x, 0, 0u)));
        Assert.Throws<InvalidOperationException>(() => launch(1, 32, () => _ = warp_shuffle_idx((int)threadIdx.x, 1, 1u)));
        Assert.Throws<ArgumentOutOfRangeException>(() => launch(1, 32, () => _ = warp_shuffle_up((int)threadIdx.x, 8, AllLanes, 8)));
        Assert.Throws<ArgumentOutOfRangeException>(() => launch(1, 32, () => _ = warp_shuffle_down((int)threadIdx.x, -1)));
    }

    [Fact]
    public void WarpMatchAllComparesAllSixteenBytes()
    {
        var equalResult = new bool[32];
        var diffLastByteResult = new bool[32];

        launch(1, 32, () =>
        {
            var same = new SixteenByteValue { Low = 0x0102030405060708UL, High = 0x1112131415161718UL };
            equalResult[threadIdx.x] = warp_match_all(in same);

            var changed = same;
            if (threadIdx.x == 31)
            {
                changed.High ^= 0xFF00000000000000UL;
            }

            diffLastByteResult[threadIdx.x] = warp_match_all(in changed, lane_mask.all());
        });

        Assert.All(equalResult, item => Assert.True(item));
        Assert.All(diffLastByteResult, item => Assert.False(item));
    }

    [Fact]
    public void WarpMatchAllHandlesBoolOddSizesAndSubmasks()
    {
        var boolAllTrue = new bool[16];
        var boolMixed = new bool[16];
        var submaskMatch = new bool[32];
        var threeByteEqual = new bool[32];
        var threeByteDiff = new bool[32];

        launch(1, 16, () =>
        {
            var flag = true;
            boolAllTrue[threadIdx.x] = warp_match_all(in flag);
            var mixed = threadIdx.x != 5;
            boolMixed[threadIdx.x] = warp_match_all(in mixed);
        });

        launch(1, 32, () =>
        {
            var value = threadIdx.x < 16 ? (byte)0x42 : (byte)0x99;
            var mask = threadIdx.x < 16 ? 0x0000FFFFu : 0xFFFF0000u;
            submaskMatch[threadIdx.x] = warp_match_all(in value, mask);

            var triple = new ThreeByteValue { First = 1, Second = 2, Third = 3 };
            threeByteEqual[threadIdx.x] = warp_match_all(in triple);
            if (threadIdx.x == 17)
            {
                triple.Third = 4;
            }

            threeByteDiff[threadIdx.x] = warp_match_all(in triple);
        });

        Assert.All(boolAllTrue, item => Assert.True(item));
        Assert.All(boolMixed, item => Assert.False(item));
        Assert.All(submaskMatch, item => Assert.True(item));
        Assert.All(threeByteEqual, item => Assert.True(item));
        Assert.All(threeByteDiff, item => Assert.False(item));
        Assert.Equal(AllLanes, (uint)default(lane_mask));
        Assert.Equal(AllLanes, (uint)new lane_mask());
        Assert.Equal(AllLanes, (uint)lane_mask.all());
        Assert.Equal(0x0000FFFFu, (uint)new lane_mask(0x0000FFFFu));
        Assert.Throws<InvalidOperationException>(() => launch(1, 32, () =>
        {
            var value = (int)threadIdx.x;
            _ = warp_match_all(in value, 0u);
        }));
    }

    [Fact]
    public void AtomicThreadFenceAcceptsEveryOrderAndScope()
    {
        foreach (var order in Enum.GetValues<cuda_memory_order>())
        {
            atomic_thread_fence(order);
            foreach (var scope in Enum.GetValues<cuda_thread_scope>())
            {
                atomic_thread_fence(order, scope);
            }
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => atomic_thread_fence((cuda_memory_order)99));
        Assert.Throws<ArgumentOutOfRangeException>(() => atomic_thread_fence(cuda_memory_order.memory_order_seq_cst, (cuda_thread_scope)99));
    }

    [Fact]
    public unsafe void AssumeAlignedBitCastAndTerminateMatchSpec()
    {
        var value = 123;
        var address = (int*)Unsafe.AsPointer(ref value);
        Assert.True(assume_aligned(16u, address) == address);

        ref var alias = ref assume_aligned(16u, ref value);
        alias = 456;
        Assert.Equal(456, value);

        Assert.Equal(0x80000000u, bit_cast<uint, float>(-0.0f));
        Assert.Equal(0x7FC01234u, bit_cast<uint, float>(BitConverter.UInt32BitsToSingle(0x7FC01234u)));
        Assert.Throws<NotSupportedException>(() => _ = bit_cast<ulong, uint>(1u));
        Assert.Throws<InvalidOperationException>(() => launch(1, 1, terminate));
    }

    [Fact]
    public void ArchTraitsReportsAllNineteenSm90Fields()
    {
        var traits = current_arch_traits();

        Assert.Equal(new arch_traits(), traits);
        Assert.Equal(1024, traits.max_threads_per_block);
        Assert.Equal(2048, traits.max_threads_per_multiprocessor);
        Assert.Equal(64, traits.max_warps_per_multiprocessor);
        Assert.Equal(32, traits.max_blocks_per_multiprocessor);
        Assert.Equal(65536, traits.max_registers_per_block);
        Assert.Equal(65536, traits.max_registers_per_multiprocessor);
        Assert.Equal(255, traits.max_registers_per_thread);
        Assert.Equal(49152, traits.max_shared_memory_per_block);
        Assert.Equal(232448, traits.max_shared_memory_per_block_optin);
        Assert.Equal(233472, traits.max_shared_memory_per_multiprocessor);
        Assert.Equal(1024, traits.reserved_shared_memory_per_block);
        Assert.Equal(65536, traits.total_constant_memory);
        Assert.Equal(32, traits.warp_size);
        Assert.Equal(9, traits.compute_capability_major);
        Assert.Equal(0, traits.compute_capability_minor);
        Assert.True(traits.cluster_supported);
        Assert.True(traits.redux_intrinsic);
        Assert.True(traits.cp_async_supported);
        Assert.True(traits.tma_supported);

        var reduxField = typeof(arch_traits).GetField(nameof(arch_traits.redux_intrinsic));
        Assert.NotNull(reduxField);
        Assert.Equal("redux_intrinisic", reduxField.GetCustomAttribute<CudaNameAttribute>(inherit: false)?.Name);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct SixteenByteValue
    {
        public ulong Low;
        public ulong High;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ThreeByteValue
    {
        public byte First;
        public byte Second;
        public byte Third;
    }
}
