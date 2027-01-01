using System.Reflection;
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
            _ = ct.atomic_add(ptrs, v);
        });
        Assert.Equal([72, 84, 96, 108], outArr);
    }

    [Fact]
    public void RowsV7ToV14FreeAtomics()
    {
        int[] w = [5];
        var p = ct.make_ptr<int>(w);
        Assert.Equal(5, ct.atomic_add(p, 3));
        Assert.Equal(8, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_sub(p, 10));
        Assert.Equal(2, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_and(p, 10));
        Assert.Equal(8, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_or(p, 10));
        Assert.Equal(14, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_xor(p, 10));
        Assert.Equal(6, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_max(p, 20));
        Assert.Equal(20, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_min(p, 10));
        Assert.Equal(10, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_xchg(p, 10));
        Assert.Equal(10, w[0]);
    }

    [Fact]
    public void RowsV15ToV16AndRefCompareExchange()
    {
        int[] w = [12];
        var p = ct.make_ptr<int>(w);
        Assert.Equal(12, ct.atomic_compare_exchange(p, 12, 7));
        Assert.Equal(7, w[0]);

        w[0] = 12;
        Assert.Equal(12, ct.atomic_compare_exchange(p, 5, 7));
        Assert.Equal(12, w[0]);

        // R2 #51: ref expected writes back read value on failure too.
        var cmp = 5;
        Assert.Equal(12, ct.atomic_compare_exchange(p, ref cmp, 7));
        Assert.Equal(12, cmp);
        Assert.Equal(12, w[0]);

        int[] words = [10, 11, 12, 13];
        var ptrs = ct.add(ct.make_ptr<int>(words), ct.iota<int, shape<_4>>());
        var oldTile = ct.atomic_add(ptrs, ct.ones<int, shape<_4>>());
        Assert.Equal([10, 11, 12, 13], ToArray(oldTile));
        Assert.Equal([11, 12, 13, 14], words);

        var cmpTile = new tile<int, shape<_4>>([11, 99, 13, 14]);
        var prevTile = ct.atomic_compare_exchange(ptrs, ref cmpTile, ct.full<int, shape<_4>>(50));
        Assert.Equal([11, 12, 13, 14], ToArray(prevTile));
        Assert.Equal([11, 12, 13, 14], ToArray(cmpTile));
        Assert.Equal([50, 12, 50, 50], words);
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
        view.atomic_and(ct.full<int, shape<_4>>(2), 0);
        view.atomic_or(ct.full<int, shape<_4>>(4), 0);
        view.atomic_xor(ct.full<int, shape<_4>>(6), 0);
        view.atomic_min(ct.full<int, shape<_4>>(1), 0);
        view.atomic_max(ct.full<int, shape<_4>>(5), 0);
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

    private static T[] ToArray<T, S>(tile<T, S> t)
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
