using System.Collections.Concurrent;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class WarpTests
{
    private const uint All = 0xFFFFFFFF;

    /// <summary>The guide's example_syncwarp.</summary>
    [Fact]
    public void SyncwarpOrdersTheWritesBeforeTheReads()
    {
        var input = Enumerable.Range(7, 32).ToArray();
        var output = new int[1];

        launch(1, 64, () =>
        {
            if (threadIdx.x < warpSize)
            {
                var data = sharedArray<int>("shared_data", warpSize);
                data[(int)threadIdx.x] = input[threadIdx.x];
                __syncwarp();
                if (threadIdx.x == 0)
                {
                    output[0] = data[1];
                }
            }
        });

        Assert.Equal(8, output[0]);
    }

    /// <summary>The guide's example_syncwarp_with_mask.</summary>
    [Fact]
    public void TwoHalvesOfAWarpSynchronizeWithTheirOwnMasks()
    {
        var input = Enumerable.Range(7, 32).ToArray();
        var output = new int[32];

        launch(1, 32, () =>
        {
            var data = sharedArray<int>("shared_data", warpSize);
            data[(int)threadIdx.x] = input[threadIdx.x];
            var mask = threadIdx.x < 16 ? 0xFFFFu : 0xFFFF0000u;
            __syncwarp(mask);
            if (threadIdx.x == 0 || threadIdx.x == 16)
            {
                output[threadIdx.x] = data[(int)threadIdx.x + 1];
            }
        });

        Assert.Equal((8, 24), (output[0], output[16]));
    }

    /// <summary>The guide's example_syncwarp_with_mask_branches.</summary>
    [Fact]
    public void TwoBranchesOfAWarpSynchronizeWithTheirOwnMasks()
    {
        var input = Enumerable.Range(7, 32).ToArray();
        var output = new int[32];

        launch(1, 32, () =>
        {
            var data = sharedArray<int>("shared_data", warpSize);
            data[(int)threadIdx.x] = input[threadIdx.x];
            if (threadIdx.x < 16)
            {
                __syncwarp(0xFFFF);
                output[threadIdx.x] = data[15 - (int)threadIdx.x];
            }
            else
            {
                __syncwarp(0xFFFF0000);
                output[threadIdx.x] = data[47 - (int)threadIdx.x];
            }
        });

        Assert.Equal(Enumerable.Range(0, 32).Select(i => input[i < 16 ? 15 - i : 47 - i]), output);
    }

    [Fact]
    public void DisjointGroupsMakeDifferentCallsAtTheSameTime()
    {
        var results = new int[96];

        launch(1, 96, () =>
        {
            var lane = (int)threadIdx.x % 32;
            for (var round = 0; round < 50; round++)
            {
                results[threadIdx.x] = lane < 16
                    ? __reduce_add_sync(0xFFFF, lane)
                    : __any_sync(0xFFFF0000, lane == 31 ? 1 : 0);
            }
        });

        Assert.Equal(Enumerable.Range(0, 96).Select(i => i % 32 < 16 ? 120 : 1), results);
    }

    /// <summary>The guide's valid_examples of the __sync constraints.</summary>
    [Fact]
    public void TheGuidesValidCallsReturn()
    {
        var results = new ConcurrentBag<(int First, int Second)>();

        launch(1, 32, () =>
        {
            var first = -1;
            if (threadIdx.x < 4)
            {
                first = __all_sync(0b1111, 1);
            }

            if (threadIdx.x == 0)
            {
                return;
            }

            results.Add((first, __all_sync(All, 1)));
        });

        Assert.Equal(31, results.Count);
        Assert.Equal(3, results.Count(r => r == (1, 1)));
        Assert.Equal(28, results.Count(r => r == (-1, 1)));
    }

    /// <summary>The guide's "threads 2, 3 are active but not set in mask".</summary>
    [Fact]
    public void ACallerOutsideItsOwnMaskThrows()
    {
        var error = Assert.Throws<InvalidOperationException>(
            () => launch(1, 4, () => __all_sync(0b0000011, 1)));

        Assert.Contains("doesn't name it", error.Message, StringComparison.Ordinal);
    }

    /// <summary>The guide's "threads 4, 5, 6 are not active but set in mask", while they wait elsewhere.</summary>
    [Fact]
    public void AMaskThatNamesAThreadThatNeverArrivesThrows()
    {
        var error = Assert.Throws<InvalidOperationException>(() => launch(1, 8, () =>
        {
            if (threadIdx.x < 4)
            {
                __all_sync(0b1111111, 1);
            }

            __syncthreads();
        }));

        Assert.Contains("Deadlock", error.Message, StringComparison.Ordinal);
    }

    // The guide's "different and overlapping mask" example gives lane 0 the mask 1, which is complete by itself
    // and whose lane exits afterwards: the others then don't wait for it, and nothing tells it from a valid
    // kernel. With the mask 0b11 for lane 0, neither call can complete.
    [Fact]
    public void OverlappingDifferentMasksThatWaitForEachOtherThrow()
    {
        var error = Assert.Throws<InvalidOperationException>(
            () => launch(1, 32, () => __all_sync(threadIdx.x == 0 ? 0b11u : All, 1)));

        Assert.Contains("lanes 0x00000001 of warp 0 in __all_sync", error.Message, StringComparison.Ordinal);
        Assert.Contains("lanes 0xFFFFFFFE of warp 0 in __all_sync", error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(0, "__shfl_up_sync(Int32)")]
    [InlineData(1, "__shfl_sync(Single)")]
    [InlineData(2, "__match_any_sync(UInt32)")]
    public void DifferentCallsOrTypesThatShareAMaskThrow(int which, string other)
    {
        var error = Assert.Throws<InvalidOperationException>(() => launch(1, 2, () =>
        {
            if (threadIdx.x == 0)
            {
                _ = which == 2 ? (int)__match_any_sync(0b11, 1) : __shfl_sync(0b11, 1, 0);
            }
            else if (which == 0)
            {
                __shfl_up_sync(0b11, 1, 0);
            }
            else if (which == 1)
            {
                __shfl_sync(0b11, 1.0f, 0);
            }
            else
            {
                __match_any_sync(0b11, 1u);
            }
        }));

        Assert.Contains("Deadlock", error.Message, StringComparison.Ordinal);
        Assert.Contains(other, error.Message, StringComparison.Ordinal);
    }

    /// <summary>The guide's valid shuffles. Its 0xb1111 is read as the binary 1111 that the comment describes.</summary>
    [Fact]
    public void TheGuidesValidShuffles()
    {
        var results = new (int One, int Two, int Three, int Halves, int Four)[32];

        launch(1, 32, () =>
        {
            var lane = (int)threadIdx.x % warpSize;
            var data = 100 + lane;
            var one = __shfl_sync(All, data, 0);
            var two = lane < 4 ? __shfl_sync(0b1111, data, 1) : -1;
            var three = __shfl_sync(All, data, warpSize / 2);
            var halves = __shfl_sync(All, data, 0, warpSize / 2);
            var four = __shfl_down_sync(All, data, 2);
            results[lane] = (one, two, three, halves, four);
        });

        // The guide says of its third call "lanes 0-15 get lane 0, lanes 16-31 get lane 16". That is what the
        // width 16 gives; as written, warpSize / 2 is the source lane.
        Assert.Equal(
            Enumerable.Range(0, 32).Select(lane =>
                (100, lane < 4 ? 101 : -1, 116, lane < 16 ? 100 : 116, lane < 30 ? 102 + lane : 100 + lane)),
            results);
    }

    /// <summary>The guide's "lane 0 does not participate": the value it reads is undefined.</summary>
    [Fact]
    public void AValueFromALaneThatDoesNotTakePartHasAllBitsSet()
    {
        var results = new (int, uint, long, ulong, int, long)[32];

        launch(1, 32, () =>
        {
            var lane = (int)threadIdx.x;
            if (lane > 0)
            {
                results[lane] = (
                    __shfl_sync(All, 1, 0),
                    __shfl_sync(All, 1u, 0),
                    __shfl_sync(All, 1L, 0),
                    __shfl_sync(All, 1UL, 0),
                    BitConverter.SingleToInt32Bits(__shfl_sync(All, 1f, 0)),
                    BitConverter.DoubleToInt64Bits(__shfl_sync(All, 1.0, 0)));
            }
        });

        Assert.All(results.Skip(1), result => Assert.Equal((-1, uint.MaxValue, -1L, ulong.MaxValue, -1, -1L), result));
    }

    /// <summary>The guide's "destination lanes 5, 6 are not active for lanes 3, 4".</summary>
    [Fact]
    public void LanesBeyondTheMaskGiveAllBitsSet()
    {
        var results = new int[5];

        launch(1, 32, () =>
        {
            var lane = (int)threadIdx.x;
            if (lane <= 4)
            {
                results[lane] = __shfl_down_sync(0b11111, lane, 2);
            }
        });

        Assert.Equal([2, 3, 4, -1, -1], results);
    }

    // The last warp of 40 threads has 8 lanes. A shuffle with the full mask reads lanes that aren't there, and the
    // kernel discards what it reads from them.
    [Fact]
    public void AReductionInAWarpThatIsNotFullRuns()
    {
        var sums = new int[40];

        launch(1, 40, () =>
        {
            var lane = (int)threadIdx.x % 32;
            var lanes = threadIdx.x < 32 ? 32 : 8;
            var sum = lane + 1;
            for (var offset = 16; offset > 0; offset /= 2)
            {
                var other = __shfl_down_sync(All, sum, (uint)offset);
                if (lane + offset < lanes)
                {
                    sum += other;
                }
            }

            sums[threadIdx.x] = sum;
        });

        Assert.Equal((528, 36), (sums[0], sums[32]));
    }

    /// <summary>The guide's "width is not a power of 2", and the other widths it rules out.</summary>
    [Theory]
    [InlineData(31)]
    [InlineData(0)]
    [InlineData(64)]
    [InlineData(-4)]
    public void AShuffleWidthThatIsNoPowerOfTwoUpTo32Throws(int width)
    {
        var error = Assert.Throws<InvalidOperationException>(
            () => launch(1, 32, () => __shfl_sync(All, 1, 0, width)));

        Assert.Contains($"width {width}", error.Message, StringComparison.Ordinal);
    }

    // The source lanes as the PTX ISA, shfl.sync, gives them, for every width and operands beyond the warp.
    [Fact]
    public void EveryShuffleModeTakesItsSourceLaneForEveryWidth()
    {
        int[] operands = [-33, -1, 0, 1, 2, 3, 5, 7, 8, 15, 16, 17, 31, 32, 33, 40];
        int[] widths = [1, 2, 4, 8, 16, 32];
        var wrong = new ConcurrentBag<string>();

        launch(1, 32, () =>
        {
            var lane = (int)threadIdx.x;
            foreach (var width in widths)
            {
                foreach (var operand in operands)
                {
                    var bits = operand & 31;
                    var group = lane / width;
                    var up = (lane - bits) >= group * width ? lane - bits : lane;
                    var down = (lane + bits) < (group + 1) * width ? lane + bits : lane;
                    var xor = (lane ^ bits) / width <= group ? lane ^ bits : lane;
                    var actual = (
                        __shfl_sync(All, lane, operand, width),
                        __shfl_up_sync(All, lane, unchecked((uint)operand), width),
                        __shfl_down_sync(All, lane, unchecked((uint)operand), width),
                        __shfl_xor_sync(All, lane, operand, width));
                    var expected = ((group * width) + (bits % width), up, down, xor);
                    if (actual != expected)
                    {
                        wrong.Add($"lane {lane} width {width} operand {operand}: {actual}, not {expected}");
                    }
                }
            }
        });

        Assert.Empty(wrong);
    }

    [Fact]
    public void ShufflesCarryEveryTypeBitForBit()
    {
        var wrong = 0;

        launch(1, 32, () =>
        {
            var lane = (int)threadIdx.x;
            var next = (lane + 1) % 32;
            var down = lane < 31 ? lane + 1 : lane;
            var up = lane > 0 ? lane - 1 : lane;
            var ok = __shfl_sync(All, -lane, next) == -next
                && __shfl_up_sync(All, -lane, 1) == -up
                && __shfl_down_sync(All, -lane, 1) == -down
                && __shfl_xor_sync(All, -lane, 1) == -(lane ^ 1)
                && __shfl_sync(All, 3000000000u + (uint)lane, next) == 3000000000u + (uint)next
                && __shfl_up_sync(All, (uint)lane, 1) == (uint)up
                && __shfl_down_sync(All, (uint)lane, 1) == (uint)down
                && __shfl_xor_sync(All, (uint)lane, 1) == (uint)(lane ^ 1)
                && __shfl_sync(All, long.MinValue + lane, next) == long.MinValue + next
                && __shfl_up_sync(All, long.MinValue + lane, 1) == long.MinValue + up
                && __shfl_down_sync(All, long.MinValue + lane, 1) == long.MinValue + down
                && __shfl_xor_sync(All, long.MinValue + lane, 1) == long.MinValue + (lane ^ 1)
                && __shfl_sync(All, ulong.MaxValue - (ulong)lane, next) == ulong.MaxValue - (ulong)next
                && __shfl_up_sync(All, ulong.MaxValue - (ulong)lane, 1) == ulong.MaxValue - (ulong)up
                && __shfl_down_sync(All, ulong.MaxValue - (ulong)lane, 1) == ulong.MaxValue - (ulong)down
                && __shfl_xor_sync(All, ulong.MaxValue - (ulong)lane, 1) == ulong.MaxValue - (ulong)(lane ^ 1)
                && Same(__shfl_sync(All, Single(lane), next), Single(next))
                && Same(__shfl_up_sync(All, Single(lane), 1), Single(up))
                && Same(__shfl_down_sync(All, Single(lane), 1), Single(down))
                && Same(__shfl_xor_sync(All, Single(lane), 1), Single(lane ^ 1))
                && Same(__shfl_sync(All, Double(lane), next), Double(next))
                && Same(__shfl_up_sync(All, Double(lane), 1), Double(up))
                && Same(__shfl_down_sync(All, Double(lane), 1), Double(down))
                && Same(__shfl_xor_sync(All, Double(lane), 1), Double(lane ^ 1));
            if (!ok)
            {
                Interlocked.Increment(ref wrong);
            }
        });

        Assert.Equal(0, wrong);

        // NaNs with a payload, so that a changed bit shows.
        static float Single(int lane) => BitConverter.Int32BitsToSingle(0x7FC00001 + lane);
        static double Double(int lane) => BitConverter.Int64BitsToDouble(0x7FF8000000000001 + lane);
        static bool Same(double a, double b) => BitConverter.DoubleToInt64Bits(a) == BitConverter.DoubleToInt64Bits(b);
    }

    /// <summary>The guide's warp_broadcast_kernel.</summary>
    [Fact]
    public void Broadcast()
    {
        var values = new int[32];

        launch(1, 32, () =>
        {
            var value = threadIdx.x % 32 == 0 ? 1234 : 0;
            values[threadIdx.x] = __shfl_sync(All, value, 0);
        });

        Assert.All(values, value => Assert.Equal(1234, value));
    }

    /// <summary>The guide's inclusive plus-scan in groups of 8.</summary>
    [Fact]
    public void ScanInGroupsOfEight()
    {
        var values = new int[32];

        launch(1, 32, () =>
        {
            var lane = (int)threadIdx.x % 32;
            var value = 31 - lane;
            for (var delta = 1; delta <= 4; delta *= 2)
            {
                var tmp = __shfl_up_sync(All, value, (uint)delta, width: 8);
                if ((lane % 8) - delta >= 0)
                {
                    value += tmp;
                }
            }

            values[lane] = value;
        });

        Assert.Equal(
            Enumerable.Range(0, 32).Select(lane => Enumerable.Range(lane / 8 * 8, (lane % 8) + 1).Sum(i => 31 - i)),
            values);
    }

    /// <summary>The guide's butterfly reduction of a warp.</summary>
    [Fact]
    public void ReductionOfAWarpByXorShuffles()
    {
        var values = new int[32];

        launch(1, 32, () =>
        {
            var value = 31 - ((int)threadIdx.x % 32);
            for (var i = 1; i <= 16; i *= 2)
            {
                value += __shfl_xor_sync(All, value, i);
            }

            values[threadIdx.x] = value;
        });

        Assert.All(values, value => Assert.Equal(496, value));
    }

    [Fact]
    public void VotesAreOfTheLanesThatTakePart()
    {
        var results = new ConcurrentBag<(int, int, int, int, uint)>();

        launch(1, 40, () =>
        {
            var x = (int)threadIdx.x;
            if (x >= 32 || x == 3)
            {
                return;
            }

            results.Add((
                __all_sync(All, x != 3 ? 9 : 0),
                __all_sync(All, x != 4 ? 9 : 0),
                __any_sync(All, x == 4 ? -1 : 0),
                __any_sync(All, x == 3 ? 1 : 0),
                __ballot_sync(All, x % 2 == 1 ? 1 : 0)));
        });

        Assert.Equal(31, results.Count);
        Assert.All(results, result => Assert.Equal((1, 0, 1, 0, 0xAAAAAAA2u), result));
    }

    [Fact]
    public void MatchComparesBits()
    {
        var any = Jagged<uint>();
        var all = Jagged<(uint, int)>();

        launch(1, 8, () =>
        {
            var x = (int)threadIdx.x;
            var odd = x % 2;
            any[0][x] = __match_any_sync(All, odd);
            any[1][x] = __match_any_sync(All, x / 4 == 0 ? 0u : uint.MaxValue);
            any[2][x] = __match_any_sync(All, x == 7 ? long.MinValue : 1L << 40);
            any[3][x] = __match_any_sync(All, ulong.MaxValue - (ulong)odd);
            any[4][x] = __match_any_sync(All, odd == 0 ? 0.0f : -0.0f);
            any[5][x] = __match_any_sync(All, BitConverter.Int64BitsToDouble(0x7FF8000000000001 + odd));

            all[0][x] = (__match_all_sync(All, -1, out var p0), p0);
            all[1][x] = (__match_all_sync(All, (uint)odd, out var p1), p1);
            all[2][x] = (__match_all_sync(All, 1L << 40, out var p2), p2);
            all[3][x] = (__match_all_sync(All, x == 0 ? 0UL : 1UL << 63, out var p3), p3);
            all[4][x] = (__match_all_sync(All, float.NaN, out var p4), p4);
            all[5][x] = (__match_all_sync(All, x == 0 ? 0.0 : -0.0, out var p5), p5);
        });

        for (var x = 0; x < 8; x++)
        {
            var sameParity = x % 2 == 0 ? 0x55u : 0xAAu;
            Assert.Equal(sameParity, any[0][x]);
            Assert.Equal(x < 4 ? 0x0Fu : 0xF0u, any[1][x]);
            Assert.Equal(x == 7 ? 0x80u : 0x7Fu, any[2][x]);
            Assert.Equal(sameParity, any[3][x]);
            Assert.Equal(sameParity, any[4][x]);
            Assert.Equal(sameParity, any[5][x]);
            Assert.Equal((0xFFu, 1), all[0][x]);
            Assert.Equal((0u, 0), all[1][x]);
            Assert.Equal((0xFFu, 1), all[2][x]);
            Assert.Equal((0u, 0), all[3][x]);
            Assert.Equal((0xFFu, 1), all[4][x]);
            Assert.Equal((0u, 0), all[5][x]);
        }
    }

    private static T[][] Jagged<T>() => [.. Enumerable.Range(0, 6).Select(_ => new T[8])];

    [Fact]
    public void ReductionsOfTheLanesThatTakePart()
    {
        var results = new ConcurrentBag<(int, int, int, uint, uint, uint, long, long, long, ulong, ulong, ulong, uint, uint, uint)>();

        launch(1, 6, () =>
        {
            var x = (int)threadIdx.x;
            if (x == 5)
            {
                return;
            }

            // Lane values -2 to 2, and as unsigned numbers.
            var v = x - 2;
            var u = unchecked((uint)v);
            var wide = v * (1L << 40);
            var unsignedWide = unchecked((ulong)wide);
            results.Add((
                __reduce_add_sync(All, v + int.MaxValue),
                __reduce_min_sync(All, v),
                __reduce_max_sync(All, v),
                __reduce_add_sync(All, u),
                __reduce_min_sync(All, u),
                __reduce_max_sync(All, u),
                __reduce_add_sync(All, wide + 1),
                __reduce_min_sync(All, wide),
                __reduce_max_sync(All, wide),
                __reduce_add_sync(All, unsignedWide),
                __reduce_min_sync(All, unsignedWide),
                __reduce_max_sync(All, unsignedWide),
                __reduce_and_sync(All, 0xF0u | (uint)x),
                __reduce_or_sync(All, 1u << x),
                __reduce_xor_sync(All, (uint)x + 1)));
        });

        Assert.Equal(5, results.Count);
        Assert.All(results, result => Assert.Equal(
            (unchecked((int.MaxValue * 5) + 0), -2, 2, 0u, 0u, uint.MaxValue, 5L, -(2L << 40), 2L << 40,
                0UL, 0UL, ulong.MaxValue - (1UL << 40) + 1, 0xF0u, 0x1Fu, 1u),
            result));
    }

    [Fact]
    public void ActiveMaskHasTheLanesThatHaveNotExited()
    {
        var full = new uint[40];
        var afterExits = new uint[40];

        launch(1, 40, () =>
        {
            full[threadIdx.x] = __activemask();
            __syncthreads();
            if (threadIdx.x % 32 >= 4 || threadIdx.x == 33)
            {
                return;
            }

            // The first barrier can complete only when the others have exited.
            __syncthreads();
            afterExits[threadIdx.x] = __activemask();
            __syncthreads();
        });

        Assert.Equal(Enumerable.Range(0, 40).Select(i => i < 32 ? All : 0xFFu), full);
        Assert.Equal((0xFu, 0xDu), (afterExits[0], afterExits[32]));
    }
}
