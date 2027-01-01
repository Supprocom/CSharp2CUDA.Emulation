using System.Reflection;
using System.Runtime.InteropServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class TileViewTests
{
    [Fact]
    public void RowsV1ToV5PartitionViewLoadsAndStores()
    {
        int[] arr = [10, 11, 12, 13, 14, 15];
        var view = new partition_view<int, shape<_4>>(new tensor_span<int>(arr, new extents(6)));

        Assert.Equal([10, 11, 12, 13], ToArray(view.load(0)));
        Assert.Equal([14, 15, 0, 0], ToArray(view.load_masked(1)));
        Assert.Throws<ArgumentOutOfRangeException>(() => view.load(1));
        Assert.Throws<ArgumentOutOfRangeException>(() => view.load_masked(2));

        int[] guarded = [10, 11, 12, 13, 14, 15, 999];
        var guardView = new partition_view<int, shape<_4>>(new tensor_span<int>(guarded, new extents(6)));
        guardView.store_masked(ct.full<int, shape<_4>>(7), 1);
        Assert.Equal([10, 11, 12, 13, 7, 7, 999], guarded);
    }

    [Fact]
    public void RowV6ThreeBlocksAtomicAddHistogram()
    {
        var outArr = new int[4];
        var basePtr = ct.make_ptr<int>(outArr);
        ct.launchTile(new dim3(3), () =>
        {
            var v = ct.iota<int, shape<_16>>();
            var buckets = ct.remainder(v, ct.full<int, shape<_16>>(4));
            var ptrs = ct.add(basePtr, buckets);
            _ = ct.atomic_add(ptrs, v, memory_order.relaxed);
        });
        Assert.Equal([72, 84, 96, 108], outArr);
    }

    [Fact]
    public void RowsV7ToV14FreeAtomics()
    {
        int[] w = [5];
        var p = ct.make_ptr<int>(w);
        Assert.Equal(5, ct.atomic_add(p, 3, memory_order.relaxed));
        Assert.Equal(8, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_sub(p, 10, memory_order.relaxed));
        Assert.Equal(2, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_and(p, 10, memory_order.relaxed));
        Assert.Equal(8, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_or(p, 10, memory_order.relaxed));
        Assert.Equal(14, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_xor(p, 10, memory_order.relaxed));
        Assert.Equal(6, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_max(p, 20, memory_order.relaxed));
        Assert.Equal(20, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_min(p, 10, memory_order.relaxed));
        Assert.Equal(10, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_xchg(p, 10, memory_order.relaxed));
        Assert.Equal(10, w[0]);
    }

    [Fact]
    public void RowsV15ToV16AndTileCompareExchange()
    {
        int[] w = [12];
        var p = ct.make_ptr<int>(w);
        Assert.Equal(12, ct.atomic_compare_exchange(p, 12, 7, memory_order.relaxed));
        Assert.Equal(7, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_compare_exchange(p, 5, 7, memory_order.relaxed));
        Assert.Equal(12, w[0]);

        int[] words = [10, 11, 12, 13];
        var ptrs = ct.add(ct.make_ptr<int>(words), ct.iota<int, shape<_4>>());
        var oldTile = ct.atomic_add(ptrs, ct.ones<int, shape<_4>>(), memory_order.relaxed);
        Assert.Equal([10, 11, 12, 13], ToArray(oldTile));
        Assert.Equal([11, 12, 13, 14], words);

        var cmpTile = new tile<int, shape<_4>>([11, 99, 13, 14]);
        var prevTile = ct.atomic_compare_exchange(ptrs, cmpTile, ct.full<int, shape<_4>>(50), memory_order.relaxed);
        Assert.Equal([11, 12, 13, 14], ToArray(prevTile));
        Assert.Equal([50, 12, 50, 50], words);
    }

    [Fact]
    public void FreeAtomicsPerElementFamily()
    {
        uint[] u = [12];
        var pu = ct.make_ptr<uint>(u);
        Assert.Equal(12u, ct.atomic_add(pu, uint.MaxValue, memory_order.acq_rel));
        Assert.Equal(11u, u[0]);
        Assert.Equal(11u, ct.atomic_sub(pu, 12u, memory_order.acquire));
        Assert.Equal(uint.MaxValue, u[0]);
        Assert.Equal(uint.MaxValue, ct.atomic_min(pu, 5u, memory_order.release));
        Assert.Equal(5u, u[0]);
        Assert.Equal(5u, ct.atomic_max(pu, 0x80000000u, memory_order.relaxed));
        Assert.Equal(0x80000000u, u[0]);

        long[] l = [-1L];
        var pl = ct.make_ptr<long>(l);
        Assert.Equal(-1L, ct.atomic_add(pl, -2L, memory_order.relaxed));
        Assert.Equal(-3L, l[0]);
        Assert.Equal(-3L, ct.atomic_sub(pl, -10L, memory_order.relaxed));
        Assert.Equal(7L, l[0]);
        Assert.Equal(7L, ct.atomic_and(pl, 5L, memory_order.relaxed));
        Assert.Equal(5L, l[0]);
        Assert.Equal(5L, ct.atomic_or(pl, 10L, memory_order.relaxed));
        Assert.Equal(15L, l[0]);
        Assert.Equal(15L, ct.atomic_xor(pl, 6L, memory_order.relaxed));
        Assert.Equal(9L, l[0]);
        Assert.Equal(9L, ct.atomic_min(pl, -4L, memory_order.relaxed));
        Assert.Equal(-4L, l[0]);
        Assert.Equal(-4L, ct.atomic_max(pl, 2L, memory_order.relaxed));
        Assert.Equal(2L, l[0]);
        Assert.Equal(2L, ct.atomic_xchg(pl, long.MinValue, memory_order.relaxed));
        Assert.Equal(long.MinValue, l[0]);

        ulong[] ul = [1UL];
        Assert.Equal(1UL, ct.atomic_sub(ct.make_ptr<ulong>(ul), 2UL, memory_order.relaxed));
        Assert.Equal(ulong.MaxValue, ul[0]);

        float[] f = [1.5f];
        var pf = ct.make_ptr<float>(f);
        Assert.Equal(1.5f, ct.atomic_add(pf, 2.0f, memory_order.relaxed));
        Assert.Equal(3.5f, f[0]);
        Assert.Equal(3.5f, ct.atomic_sub(pf, 0.5f, memory_order.relaxed));
        Assert.Equal(3.0f, f[0]);
        Assert.Equal(3.0f, ct.atomic_xchg(pf, -8.0f, memory_order.relaxed));
        Assert.Equal(-8.0f, f[0]);

        double[] d = [1.5];
        var pd = ct.make_ptr<double>(d);
        Assert.Equal(1.5, ct.atomic_add(pd, 2.0, memory_order.relaxed));
        Assert.Equal(3.5, ct.atomic_sub(pd, 0.5, memory_order.relaxed));
        Assert.Equal(3.0, ct.atomic_xchg(pd, -8.0, memory_order.relaxed));
        Assert.Equal(-8.0, d[0]);

        Half[] h = [(Half)1.5f];
        var ph = ct.make_ptr<Half>(h);
        Assert.Equal((Half)1.5f, ct.atomic_add(ph, (Half)2.0f, memory_order.relaxed));
        Assert.Equal((Half)3.5f, ct.atomic_sub(ph, (Half)0.5f, memory_order.relaxed));
        Assert.Equal((Half)3.0f, h[0]);

        BFloat16[] bf = [(BFloat16)1.5f];
        var pbf = ct.make_ptr<BFloat16>(bf);
        Assert.Equal(1.5f, (float)ct.atomic_add(pbf, (BFloat16)2.0f, memory_order.relaxed));
        Assert.Equal(3.5f, (float)ct.atomic_sub(pbf, (BFloat16)0.5f, memory_order.relaxed));
        Assert.Equal(3.0f, (float)bf[0]);
    }

    [Fact]
    public void CompareExchangeHitAndMissFor64BitAndFloatingTypes()
    {
        long[] l = [5L];
        var pl = ct.make_ptr<long>(l);
        Assert.Equal(5L, ct.atomic_compare_exchange(pl, 4L, 9L, memory_order.relaxed));
        Assert.Equal(5L, l[0]);
        Assert.Equal(5L, ct.atomic_compare_exchange(pl, 5L, 9L, memory_order.relaxed));
        Assert.Equal(9L, l[0]);

        float[] f = [0.0f];
        var pf = ct.make_ptr<float>(f);
        Assert.Equal(0.0f, ct.atomic_compare_exchange(pf, -0.0f, 1.0f, memory_order.relaxed));
        Assert.Equal(0.0f, f[0]);
        _ = ct.atomic_compare_exchange(pf, 0.0f, 1.0f, memory_order.relaxed);
        Assert.Equal(1.0f, f[0]);

        double[] d = [double.NaN];
        _ = ct.atomic_compare_exchange(ct.make_ptr<double>(d), double.NaN, 2.0, memory_order.relaxed);
        Assert.Equal(2.0, d[0]);
    }

    [Fact]
    public void TileAtomicsRepeatAnAddressAndSkipMaskedLanes()
    {
        int[] w = [10, 20];
        var ptrs = ct.add(ct.make_ptr<int>(w), new tile<int, shape<_4>>([0, 0, 1, 1]));
        var one = ct.ones<int, shape<_4>>();
        Assert.Equal([10, 11, 20, 21], ToArray(ct.atomic_add(ptrs, one, memory_order.relaxed)));
        Assert.Equal([12, 22], w);

        var mask = new tile<bool, shape<_4>>([true, false, false, true]);
        Assert.Equal([12, 0, 0, 22], ToArray(ct.atomic_add_masked(ptrs, one, mask, memory_order.relaxed)));
        Assert.Equal([13, 23], w);

        var compare = ct.full<int, shape<_4>>(13);
        var desired = ct.full<int, shape<_4>>(50);
        Assert.Equal([13, 13, 13, 23], ToArray(ct.atomic_compare_exchange_masked(ptrs, compare, desired, mask, memory_order.relaxed)));
        Assert.Equal([50, 23], w);
    }

    [Fact]
    public void AtomicsRefuseUndocumentedTypesAndDefaultToSystemScope()
    {
        float[] f = [1.0f];
        ushort[] s = [1];
        Assert.Throws<NotSupportedException>(() => ct.atomic_and(ct.make_ptr<float>(f), 1.0f, memory_order.relaxed));
        Assert.Throws<NotSupportedException>(() => ct.atomic_add(ct.make_ptr<ushort>(s), (ushort)1, memory_order.relaxed));
        Assert.Throws<NotSupportedException>(() => ct.atomic_compare_exchange(ct.make_ptr<ushort>(s), (ushort)1, (ushort)2, memory_order.relaxed));
        Assert.Equal(1.0f, f[0]);
        Assert.Equal((ushort)1, s[0]);

        var scopes = typeof(ct)
            .GetMethods()
            .Where(static m => m.Name.StartsWith("atomic_", StringComparison.Ordinal) && !m.Name.StartsWith("atomic_load", StringComparison.Ordinal) && !m.Name.StartsWith("atomic_store", StringComparison.Ordinal))
            .Select(static m => m.GetParameters()[^1].DefaultValue)
            .ToArray();
        Assert.Equal(27, scopes.Length);
        Assert.All(scopes, static value => Assert.Equal(thread_scope.system, value));
    }

    [Fact]
    public void PointerAtomicLoadsAndStoresKeepTheBitsAtEveryWidth()
    {
        AssertAtomicRoundTrip<byte>([1, 2, 3, 255]);
        AssertAtomicRoundTrip<Half>([(Half)1.5f, Half.NegativeZero, Half.NaN, Half.MaxValue]);
        AssertAtomicRoundTrip<BFloat16>([(BFloat16)1.5f, (BFloat16)(-2.0f), new BFloat16(0x7FC1), new BFloat16(0x8000)]);
        AssertAtomicRoundTrip<long>([long.MinValue, -1L, 1L, long.MaxValue]);
        AssertAtomicRoundTrip<double>([1.5, -0.0, double.NaN, double.MaxValue]);
        AssertAtomicRoundTrip<Int128>([Int128.MinValue, -1, 1, Int128.MaxValue]);
    }

    private static void AssertAtomicRoundTrip<T>(T[] expected)
        where T : unmanaged
    {
        var memory = new T[expected.Length];
        var pointers = ct.add(ct.make_ptr<T>(memory), ct.iota<int, shape<_4>>());
        ct.atomic_store(pointers, new tile<T, shape<_4>>(expected), memory_order.release);
        Assert.Equal(Bytes(expected), Bytes(memory));
        Assert.Equal(Bytes(expected), Bytes(ToArray(ct.atomic_load(pointers, memory_order.acquire))));
    }

    private static byte[] Bytes<T>(T[] values)
        where T : unmanaged => MemoryMarshal.AsBytes<T>(values).ToArray();

    [Fact]
    public void PartitionViewAtomicLoadAndStore()
    {
        int[] data = [1, 2, 3, 4, 5, 6];
        var view = new partition_view<int, shape<_4>>(new tensor_span<int>(data, new extents(6)));
        Assert.Equal([1, 2, 3, 4], ToArray(view.atomic_load(memory_order.acquire, 0u)));
        Assert.Equal([5, 6, 0, 0], ToArray(view.atomic_load_masked(memory_order.relaxed, thread_scope.block, 1u)));
        view.atomic_store(ct.full<int, shape<_4>>(8), memory_order.release, 0u);
        view.atomic_store_masked(ct.full<int, shape<_4>>(9), memory_order.relaxed, thread_scope.device, 1u);
        Assert.Equal([8, 8, 8, 8, 9, 9], data);
        Assert.Throws<ArgumentException>(() => view.atomic_load(memory_order.release, 0u));
    }

    [Fact]
    public void PointerLoadsStoresIrangeAssumeAlignedAndDefaultPadding()
    {
        int[] data = [1, 2, 3, 4];
        var p = ct.assume_aligned(ct.make_ptr<int>(data), 16);
        var ptrs = ct.add(p, ct.iota<int, shape<_4>>());
        var mask = new tile<bool, shape<_4>>([true, false, true, false]);
        Assert.Equal([1, 0, 3, 0], ToArray(ct.load_masked(ptrs, mask)));
        Assert.Equal([1, -1, 3, -1], ToArray(ct.load_masked(ptrs, mask, -1)));
        ct.store_masked(ptrs, ct.full<int, shape<_4>>(9), mask);
        Assert.Equal([9, 2, 9, 4], data);

        var badPtrs = ct.add(p, new tile<int, shape<_4>>([0, 1, 2, 10]));
        Assert.Throws<ArgumentOutOfRangeException>(() => ct.load(badPtrs));

        Assert.Equal([0, 2, 4], ct.irange(0, 6, 2).ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => ct.irange(0, 4, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => ct.irange(0, 4, -2));

        var e8m0 = new Fp8E8M0[4];
        var e8View = new partition_view<Fp8E8M0, shape<_4>>(new tensor_span<Fp8E8M0>(e8m0, new extents(2)));
        Assert.Throws<InvalidOperationException>(() => e8View.load_masked(0));
        var padded = new partition_view<Fp8E8M0, shape<_4>>(new tensor_span<Fp8E8M0>(e8m0, new extents(2)), new Fp8E8M0(1.0f));
        Assert.Equal(new Fp8E8M0(1.0f)._bits, padded.load_masked(0)[3]._bits);
    }

    [Fact]
    public void StridedViewLoadsStoresAndAtomicsEnforceBoundsAndModes()
    {
        int[] data = [0, 1, 2, 3, 4, 5, 6, 7];
        var view = new strided_view<int, shape<_4>>(new tensor_span<int>(data, new extents(8)), new strides(3));
        Assert.Equal([0, 1, 2, 3], ToArray(view.load(0)));
        Assert.Equal([3, 4, 5, 6], ToArray(view.load(1)));
        Assert.Equal([6, 7, 0, 0], ToArray(view.load_masked(2)));
        Assert.Throws<ArgumentOutOfRangeException>(() => view.load(2));
        Assert.Throws<ArgumentOutOfRangeException>(() => view.load_masked(3));

        view.store_masked(ct.full<int, shape<_4>>(10), 2);
        Assert.Equal([0, 1, 2, 3, 4, 5, 10, 10], data);

        Assert.Equal([0, 1, 2, 3], ToArray(view.atomic_load(memory_order.acquire, thread_scope.device, 0)));
        view.atomic_store(ct.full<int, shape<_4>>(1), memory_order.release, thread_scope.block, 0);
        Assert.Equal([1, 1, 1, 1, 4, 5, 10, 10], data);

        view.atomic_add(ct.full<int, shape<_4>>(2), memory_order.relaxed, thread_scope.device, 0);
        Assert.Equal([3, 3, 3, 3, 4, 5, 10, 10], data);
        view.atomic_sub_masked(ct.full<int, shape<_4>>(1), memory_order.relaxed, thread_scope.block, 2);
        Assert.Equal([3, 3, 3, 3, 4, 5, 9, 9], data);
        view.atomic_and(ct.full<int, shape<_4>>(2), memory_order.relaxed, thread_scope.device, 0);
        view.atomic_or(ct.full<int, shape<_4>>(4), memory_order.relaxed, thread_scope.device, 0);
        view.atomic_xor(ct.full<int, shape<_4>>(6), memory_order.relaxed, thread_scope.device, 0);
        view.atomic_min(ct.full<int, shape<_4>>(1), memory_order.relaxed, thread_scope.device, 0);
        view.atomic_max(ct.full<int, shape<_4>>(5), memory_order.relaxed, thread_scope.device, 0);
        Assert.Equal([5, 5, 5, 5, 4, 5, 9, 9], data);

        Assert.Throws<ArgumentException>(() => view.atomic_add(ct.ones<int, shape<_4>>(), memory_order.release, thread_scope.device, 0));
        Assert.Throws<ArgumentException>(() => view.atomic_add(ct.ones<int, shape<_4>>(), memory_order.relaxed, thread_scope.system, 0));
    }

    [Fact]
    public void GatherScatterViewAllowsUpperOobInMaskedAndExposesNoReductionAtomics()
    {
        int[] matrix = [10, 11, 12, 13, 20, 21, 22, 23];
        var span = new tensor_span<int>(matrix, new extents(2, 4));
        var view = new gather_scatter_view<int, shape<_1, _4>>(span, dim: 1, padding: -1);

        var indices = new tile<int, shape<_4>>([3, 1, 9, 1]);
        Assert.Equal([23, 21, -1, 21], ToArray(view.load_masked(indices, 1)));
        Assert.Throws<ArgumentOutOfRangeException>(() => view.load(indices, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => view.load_masked(new tile<int, shape<_4>>([0, -1, 0, 0]), 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => view.load_masked(new tile<int, shape<_4>>([0, 1, 2, 3]), 2));

        view.store_masked(new tile<int, shape<_1, _4>>([77, 88, 99, 88]), new tile<int, shape<_4>>([0, 2, 10, 2]), 0);
        Assert.Equal([77, 11, 88, 13, 20, 21, 22, 23], matrix);

        var methodNames = typeof(gather_scatter_view<int, shape<_1, _4>>)
            .GetMethods(BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly)
            .Select(static m => m.Name)
            .ToHashSet(StringComparer.Ordinal);
        Assert.DoesNotContain("atomic_add", methodNames);
        Assert.DoesNotContain("atomic_sub", methodNames);
        Assert.DoesNotContain("atomic_and", methodNames);
        Assert.DoesNotContain("atomic_or", methodNames);
        Assert.DoesNotContain("atomic_xor", methodNames);
        Assert.DoesNotContain("atomic_min", methodNames);
        Assert.DoesNotContain("atomic_max", methodNames);
    }

    [Fact]
    public void PartitionAndStridedViewsStoreUnmaskedAndLeaveTheNeighbours()
    {
        var tileValue = new tile<int, shape<_2, _2>>([-1, -2, -3, -4]);

        // Tile (1, 0) of a 4x4 span: rows 2..3, columns 0..1.
        var partitioned = new int[16];
        new partition_view<int, shape<_2, _2>>(new tensor_span<int>(partitioned, new extents(4, 4))).store(tileValue, 1, 0);
        Assert.Equal([0, 0, 0, 0, 0, 0, 0, 0, -1, -2, 0, 0, -3, -4, 0, 0], partitioned);

        // Strides (2, 1), chunk (1, 1): rows 2..3, columns 1..2.
        var strided = new int[16];
        new strided_view<int, shape<_2, _2>>(new tensor_span<int>(strided, new extents(4, 4)), new strides(2, 1)).store(tileValue, 1, 1);
        Assert.Equal([0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -2, 0, 0, -3, -4, 0], strided);
    }

    [Fact]
    public void GatherScatterViewLoadsAndStoresAlongAxisOne()
    {
        int[] matrix = [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23];
        var view = new gather_scatter_view<int, shape<_2, _2>>(new tensor_span<int>(matrix, new extents(3, 4)), dim: 1, padding: -1);
        var columns = new tile<int, shape<_2>>([3, 0]);
        var outside = new tile<int, shape<_2>>([4, 1]);

        Assert.Equal([13, 10, 23, 20], ToArray(view.load(columns, 1)));
        Assert.Equal([-1, 11, -1, 21], ToArray(view.load_masked(outside, 1)));
        Assert.Equal([13, 10, 23, 20], ToArray(view.atomic_load(columns, memory_order.acquire, thread_scope.device, 1)));
        Assert.Equal([-1, 11, -1, 21], ToArray(view.atomic_load_masked(outside, memory_order.relaxed, thread_scope.block, 1)));

        view.store(new tile<int, shape<_2, _2>>([100, 101, 102, 103]), new tile<int, shape<_2>>([2, 0]), 0);
        Assert.Equal([101, 1, 100, 3, 103, 11, 102, 13, 20, 21, 22, 23], matrix);

        view.store_masked(new tile<int, shape<_2, _2>>([200, 201, 202, 203]), new tile<int, shape<_2>>([9, 3]), 1);
        Assert.Equal([101, 1, 100, 3, 103, 11, 102, 201, 20, 21, 22, 203], matrix);

        view.atomic_store(new tile<int, shape<_2, _2>>([300, 301, 302, 303]), columns, memory_order.release, thread_scope.system, 1);
        Assert.Equal([101, 1, 100, 3, 301, 11, 102, 300, 303, 21, 22, 302], matrix);

        view.atomic_store_masked(new tile<int, shape<_2, _2>>([400, 401, 402, 403]), outside, memory_order.relaxed, thread_scope.device, 0);
        Assert.Equal([101, 401, 100, 3, 301, 403, 102, 300, 303, 21, 22, 302], matrix);
    }

    [Fact]
    public void GatherScatterViewRefusesBadIndexTilesBeforeWriting()
    {
        var data = new int[4];
        var view = new gather_scatter_view<int, shape<_4>>(new tensor_span<int>(data, new extents(4)), dim: 0);
        var value = ct.full<int, shape<_4>>(7);
        var negativeLast = new tile<int, shape<_4>>([0, 1, 2, -1]);

        Assert.Throws<ArgumentException>(() => view.load(new tile<int, shape<_2>>([0, 1])));
        Assert.Throws<ArgumentException>(() => view.store(value, new tile<int, shape<_2, _2>>([0, 1, 2, 3])));
        Assert.Throws<ArgumentOutOfRangeException>(() => view.store(value, negativeLast));
        Assert.Throws<ArgumentOutOfRangeException>(() => view.store_masked(value, negativeLast));
        Assert.Equal([0, 0, 0, 0], data);
    }

    [Fact]
    public void OffsetsOutsideTheBackingMemoryThrowBeforeWriting()
    {
        // Eight elements by the extents, six of them backed: tile 1 has two elements inside the memory and two outside.
        var data = new int[8];
        var span = new tensor_span<int>(data.AsMemory(0, 6), new extents(8));
        var view = new partition_view<int, shape<_4>>(span);
        var gather = new gather_scatter_view<int, shape<_4>>(span, dim: 0);
        var value = ct.full<int, shape<_4>>(7);

        Assert.Throws<ArgumentOutOfRangeException>(() => view.load(1));
        Assert.Throws<ArgumentOutOfRangeException>(() => view.store(value, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => view.atomic_store(value, memory_order.relaxed, 1u));
        Assert.Throws<ArgumentOutOfRangeException>(() => view.atomic_add(value, memory_order.relaxed, thread_scope.device, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => gather.store(value, new tile<int, shape<_4>>([0, 1, 6, 2])));
        Assert.Equal([0, 0, 0, 0, 0, 0, 0, 0], data);
    }

    private static T[] ToArray<T, S>(tile<T, S> t)
        where T : struct
        where S : struct, IShape
    {
        var arr = new T[t.Length];
        for (var i = 0; i < arr.Length; i++)
        {
            arr[i] = t[i];
        }

        return arr;
    }
}
