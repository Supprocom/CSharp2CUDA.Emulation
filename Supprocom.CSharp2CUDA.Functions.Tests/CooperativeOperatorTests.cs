using System.Reflection;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class CooperativeOperatorTests
{
    private const int Lanes = 4;
    private const int Prior = 9;

    [Fact]
    public void PlusThroughEveryForm() => Check(new plus<int>(), new Expected(
        26, [6, 9, 14, 26], [0, 6, 9, 14], 35, [15, 18, 23, 35], [9, 15, 18, 23]));

    [Fact]
    public void LessThroughEveryForm() => Check(new less<int>(), new Expected(
        3, [6, 3, 3, 3], [int.MaxValue, 6, 3, 3], 3, [6, 3, 3, 3], [9, 6, 3, 3]));

    [Fact]
    public void GreaterThroughEveryForm() => Check(new greater<int>(), new Expected(
        12, [6, 6, 6, 12], [int.MinValue, 6, 6, 6], 12, [9, 9, 9, 12], [9, 9, 9, 9]));

    [Fact]
    public void BitAndThroughEveryForm() => Check(new bit_and<int>(), new Expected(
        0, [6, 2, 0, 0], [-1, 6, 2, 0], 0, [0, 0, 0, 0], [9, 0, 0, 0]));

    [Fact]
    public void BitOrThroughEveryForm() => Check(new bit_or<int>(), new Expected(
        15, [6, 7, 7, 15], [0, 6, 7, 7], 15, [15, 15, 15, 15], [9, 15, 15, 15]));

    [Fact]
    public void BitXorThroughEveryForm() => Check(new bit_xor<int>(), new Expected(
        12, [6, 5, 0, 12], [0, 6, 5, 0], 5, [15, 12, 9, 5], [9, 15, 12, 9]));

    [Fact]
    public void LambdaResolvesInEveryForm()
    {
        int[] input = [6, 3, 5, 12];
        var reduced = 0;
        var stored = 0;
        var storedAtomic = 0;
        var updated = Prior;
        var inclusiveUpdated = Prior;
        var exclusiveUpdated = Prior;
        var scanned = new int[Lanes];
        launch(1, Lanes, () =>
        {
            var block = this_thread_block();
            var value = input[threadIdx.x];
            var total = reduce(block, value, (a, b) => a + b);
            reduce_store_async(block, ref stored, value, (a, b) => a + b);
            reduce_store_async(block, new CudaAtomicRef<int>(ref storedAtomic), value, (a, b) => a + b);
            reduce_update_async(block, new CudaAtomicRef<int>(ref updated), value, (a, b) => a + b);
            _ = inclusive_scan(block, value, (a, b) => a + b);
            scanned[threadIdx.x] = exclusive_scan(block, value, (a, b) => a + b);
            _ = inclusive_scan_update(block, new CudaAtomicRef<int>(ref inclusiveUpdated), value, (a, b) => a + b);
            _ = exclusive_scan_update(block, new CudaAtomicRef<int>(ref exclusiveUpdated), value, (a, b) => a + b);
            if (threadIdx.x == 0)
            {
                reduced = total;
            }

            block.sync();
        });

        Assert.Equal(26, reduced);
        Assert.Equal(26, stored);
        Assert.Equal(26, storedAtomic);
        Assert.Equal(35, updated);
        Assert.Equal(35, inclusiveUpdated);
        Assert.Equal(35, exclusiveUpdated);
        Assert.Equal([0, 6, 9, 14], scanned);
    }

    // CUDA C++ Programming Guide, inclusive_scan_update: the result is op(inclusive_scan(group, val, op), old).
    [Fact]
    public void ScanUpdateGivesTheScanFirstAndTheOldValueSecond()
    {
        var inclusiveTarget = 7;
        var exclusiveTarget = 7;
        var inclusive = 0;
        var exclusive = 0;
        launch(1, 1, () =>
        {
            var block = this_thread_block();
            inclusive = inclusive_scan_update(block, new CudaAtomicRef<int>(ref inclusiveTarget), 3, (a, b) => (a * 10) + b);
            exclusive = exclusive_scan_update(block, new CudaAtomicRef<int>(ref exclusiveTarget), 3, (a, b) => (a * 10) + b);
        });

        Assert.Equal((37, 7), (inclusive, exclusive));
        Assert.Equal((73, 73), (inclusiveTarget, exclusiveTarget));
    }

    [Fact]
    public void OperatorInterfaceAndStructsShowNoMembers()
    {
        const BindingFlags declared =
            BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;
        Assert.Empty(typeof(ICudaGroupOperator<>).GetMembers(declared));
        Type[] operators = [typeof(plus<>), typeof(less<>), typeof(greater<>), typeof(bit_and<>), typeof(bit_or<>), typeof(bit_xor<>)];
        Assert.All(operators, type => Assert.Empty(type.GetMembers(declared)));
    }

    // Four lanes hold 6, 3, 5 and 12; every atomic target of an update starts at Prior.
    private static void Check<TOp>(TOp op, Expected expected)
        where TOp : struct, ICudaGroupOperator<int>
    {
        int[] input = [6, 3, 5, 12];
        var totals = new int[2];
        var targets = new[] { Prior, Prior, Prior };
        var scans = new[] { new int[Lanes], new int[Lanes], new int[Lanes], new int[Lanes] };
        var reduced = new int[Lanes];
        launch(1, Lanes, () =>
        {
            var block = this_thread_block();
            var lane = (int)threadIdx.x;
            var value = input[lane];
            reduced[lane] = reduce(block, value, op);
            reduce_store_async(block, ref totals[0], value, op);
            reduce_store_async(block, new CudaAtomicRef<int>(ref totals[1]), value, op);
            reduce_update_async(block, new CudaAtomicRef<int>(ref targets[0]), value, op);
            scans[0][lane] = inclusive_scan(block, value, op);
            scans[1][lane] = exclusive_scan(block, value, op);
            scans[2][lane] = inclusive_scan_update(block, new CudaAtomicRef<int>(ref targets[1]), value, op);
            scans[3][lane] = exclusive_scan_update(block, new CudaAtomicRef<int>(ref targets[2]), value, op);
            block.sync();
        });

        Assert.All(reduced, value => Assert.Equal(expected.Total, value));
        Assert.Equal([expected.Total, expected.Total], totals);
        Assert.Equal([expected.Updated, expected.Updated, expected.Updated], targets);
        Assert.Equal(expected.Inclusive, scans[0]);
        Assert.Equal(expected.Exclusive, scans[1]);
        Assert.Equal(expected.InclusiveUpdate, scans[2]);
        Assert.Equal(expected.ExclusiveUpdate, scans[3]);
    }

    private sealed record Expected(
        int Total,
        int[] Inclusive,
        int[] Exclusive,
        int Updated,
        int[] InclusiveUpdate,
        int[] ExclusiveUpdate);
}
