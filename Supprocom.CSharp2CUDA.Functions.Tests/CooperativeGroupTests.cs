using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class CooperativeGroupTests
{
    [Fact]
    public void G1ToG5RepeatedOneHundredTimes()
    {
        for (var iteration = 0; iteration < 100; iteration++)
        {
            VerifyG1();
            VerifyG2();
            VerifyG3();
            VerifyG4();
            VerifyG5();
        }
    }

    [Fact]
    public void G6TileSyncDoesNotWaitForOtherTiles()
    {
        var finished = 0;
        launch(1, 64, () =>
        {
            var tile = tiled_partition(this_thread_block(), 8);
            if (tile.meta_group_rank() == 0)
            {
                tile.sync();
                Interlocked.Increment(ref finished);
            }
        });

        Assert.Equal(8, finished);
    }

    [Fact]
    public void G7NonPowerOfTwoTileSizeThrowsArgumentException() =>
        Assert.Throws<ArgumentException>("size", () => launch(1, 64, () =>
            _ = tiled_partition(this_thread_block(), 3)));

    [Fact]
    public void G8BlockBarrierArriveDoesNotBlock()
    {
        var flag = 0;
        var passed = 0;
        launch(1, 8, () =>
        {
            var block = this_thread_block();
            if (threadIdx.x == 0)
            {
                var token = block.barrier_arrive();
                Volatile.Write(ref flag, 1);
                block.barrier_wait(token);
            }
            else
            {
                while (Volatile.Read(ref flag) == 0)
                {
                    Thread.Yield();
                }

                block.sync();
            }

            Interlocked.Increment(ref passed);
        });

        Assert.Equal(8, passed);
    }

    [Fact]
    public void G9LargeTileShuffleBroadcastsSourceRank()
    {
        var output = new int[128];
        launch(1, 128, () =>
        {
            var tile = tiled_partition(this_thread_block(), 64);
            output[threadIdx.x] = tile.shfl((int)tile.thread_rank(), 63);
        });

        Assert.All(output, value => Assert.Equal(63, value));
    }

    [Fact]
    public void G10IfElseCoalescedThreadsFormSeparateGroups()
    {
        var sizes = new uint[32];
        launch(1, 32, () =>
        {
            var lane = (int)threadIdx.x;
            coalesced_group group;
            if (lane % 3 == 0)
            {
                group = coalesced_threads();
            }
            else
            {
                var other = coalesced_threads();
                group = other;
            }

            sizes[lane] = group.num_threads();
        });

        Assert.Equal(Enumerable.Range(0, 32).Select(lane => lane % 3 == 0 ? 11u : 21u), sizes);
    }

    [Fact]
    public void G11BinaryPartitionSplitsOddAndEvenLanes()
    {
        uint num = 0;
        uint rank = 0;
        launch(1, 32, () =>
        {
            var tile = tiled_partition(this_thread_block(), 32);
            var lane = (int)threadIdx.x;
            var group = binary_partition(tile, lane % 2 == 1);
            if (lane == 5)
            {
                num = group.num_threads();
                rank = group.thread_rank();
            }
        });

        Assert.Equal(16u, num);
        Assert.Equal(2u, rank);
    }

    [Fact]
    public void G12ToG14TileShuffleUpDownXor()
    {
        var up = 0;
        var down = 0;
        var xor = 0;
        launch(1, 32, () =>
        {
            var tile = tiled_partition(this_thread_block(), 8);
            var lane = (int)threadIdx.x;
            var u = tile.shfl_up(lane, 1);
            var d = tile.shfl_down(lane, 1);
            var x = tile.shfl_xor(lane, 1);
            if (lane == 8)
            {
                up = u;
                xor = x;
            }

            if (lane == 15)
            {
                down = d;
            }
        });

        Assert.Equal(8, up);
        Assert.Equal(15, down);
        Assert.Equal(9, xor);
    }

    [Fact]
    public void G15ToG18TileVotesAndMatchesUseGroupRanks()
    {
        var anyPerTile = new int[4];
        var allPerTile = new int[4];
        uint ballotTile1 = 0;
        uint matchAnyLane8 = 0;
        uint matchAllSame = 0;
        var matchAllSamePred = 0;
        uint matchAllDiff = 0;
        var matchAllDiffPred = 1;

        launch(1, 32, () =>
        {
            var tile = tiled_partition(this_thread_block(), 8);
            var lane = (int)threadIdx.x;
            var tileIdx = (int)tile.meta_group_rank();
            var anyResult = tile.any(lane == 9 ? 1 : 0);
            var allResult = tile.all(lane < 8 ? 1 : 0);
            var ballotResult = tile.ballot(lane == 9 ? 1 : 0);
            var sameParity = tile.match_any(lane % 2);
            var allSame = tile.match_all(lane / 8, out var pSame);
            var allDiff = tile.match_all(lane, out var pDiff);

            if (tile.thread_rank() == 0)
            {
                anyPerTile[tileIdx] = anyResult;
                allPerTile[tileIdx] = allResult;
            }

            if (lane == 8)
            {
                ballotTile1 = ballotResult;
                matchAnyLane8 = sameParity;
                matchAllSame = allSame;
                matchAllSamePred = pSame;
                matchAllDiff = allDiff;
                matchAllDiffPred = pDiff;
            }
        });

        Assert.Equal([0, 1, 0, 0], anyPerTile);
        Assert.Equal([1, 0, 0, 0], allPerTile);
        Assert.Equal(0x2u, ballotTile1);
        Assert.Equal(0x55u, matchAnyLane8);
        Assert.Equal(0xFFu, matchAllSame);
        Assert.Equal(1, matchAllSamePred);
        Assert.Equal(0u, matchAllDiff);
        Assert.Equal(0, matchAllDiffPred);
    }

    [Fact]
    public void G19LargeTileShuffleWithMismatchedSourceThrowsInvalidOperationException() =>
        Assert.Throws<InvalidOperationException>(() => launch(1, 128, () =>
        {
            var tile = tiled_partition(this_thread_block(), 64);
            _ = tile.shfl((int)tile.thread_rank(), tile.thread_rank() % 2);
        }));

    [Fact]
    public void G20LabeledPartitionMetaSizeAndMetaRankFollowAscendingLabels()
    {
        uint metaSize = 0;
        uint metaRank = 0;
        launch(1, 32, () =>
        {
            var tile = tiled_partition(this_thread_block(), 32);
            var lane = (int)threadIdx.x;
            var group = labeled_partition(tile, lane % 3);
            if (lane == 5)
            {
                metaSize = group.meta_group_size();
                metaRank = group.meta_group_rank();
            }
        });

        Assert.Equal(3u, metaSize);
        Assert.Equal(2u, metaRank);
    }

    [Fact]
    public void BlockTileMemoryAndRuntimeThreadGroupPartitionWork()
    {
        var ranks = new uint[16];
        var sizes = new uint[16];
        var blockDimSeen = default(dim3);
        var groupIndexSeen = default(dim3);
        var threadIndexSeen = default(dim3);

        launch(2, new dim3(4, 4, 1), () =>
        {
            var mem = default(block_tile_memory);
            var block = this_thread_block(ref mem);
            thread_group baseGroup = block;
            var sub = tiled_partition(baseGroup, 4u);
            sync(sub);
            if (blockIdx.x == 1)
            {
                ranks[threadIdx.x + (4 * threadIdx.y)] = sub.thread_rank();
                sizes[threadIdx.x + (4 * threadIdx.y)] = sub.size();
                if (threadIdx.x == 2 && threadIdx.y == 1)
                {
                    blockDimSeen = block.dim_threads();
                    groupIndexSeen = block.group_index();
                    threadIndexSeen = block.thread_index();
                }
            }
        });

        Assert.Equal(Enumerable.Range(0, 16).Select(i => (uint)(i % 4)), ranks);
        Assert.All(sizes, s => Assert.Equal(4u, s));
        Assert.Equal(new dim3(4, 4, 1), blockDimSeen);
        Assert.Equal(new dim3(1, 0, 0), groupIndexSeen);
        Assert.Equal(new dim3(2, 1, 0), threadIndexSeen);
    }

    private static void VerifyG1()
    {
        uint rank = 0;
        uint metaRank = 0;
        uint metaSize = 0;
        uint num = 0;

        launch(1, 64, () =>
        {
            var tile = tiled_partition(this_thread_block(), 8);
            if (threadIdx.x == 43)
            {
                rank = tile.thread_rank();
                metaRank = tile.meta_group_rank();
                metaSize = tile.meta_group_size();
                num = tile.num_threads();
            }
        });

        Assert.Equal((3u, 5u, 8u, 8u), (rank, metaRank, metaSize, num));
    }

    private static void VerifyG2()
    {
        uint rank = 0;
        uint metaRank = 0;
        uint metaSize = 0;

        launch(1, 64, () =>
        {
            var outer = tiled_partition(this_thread_block(), 32);
            var inner = tiled_partition(outer, 4);
            if (threadIdx.x == 43)
            {
                rank = inner.thread_rank();
                metaRank = inner.meta_group_rank();
                metaSize = inner.meta_group_size();
            }
        });

        Assert.Equal((3u, 2u, 8u), (rank, metaRank, metaSize));
    }

    private static void VerifyG3()
    {
        var output = new int[64];
        launch(1, 64, () =>
        {
            var tile = tiled_partition(this_thread_block(), 8);
            output[threadIdx.x] = tile.shfl((int)(threadIdx.x * 10), 2);
        });

        var expected = Enumerable.Range(0, 64).Select(i => (((i / 8) * 8) + 2) * 10);
        Assert.Equal(expected, output);
    }

    private static void VerifyG4()
    {
        uint num = 0;
        uint rank = 0;
        uint mask = 0;
        uint metaSize = 0;
        uint metaRank = 0;

        launch(1, 32, () =>
        {
            var lane = (int)threadIdx.x;
            if (lane % 3 == 0)
            {
                var group = coalesced_threads();
                var ballot = group.ballot(1);
                if (lane == 9)
                {
                    num = group.num_threads();
                    rank = group.thread_rank();
                    mask = ballot;
                    metaSize = group.meta_group_size();
                    metaRank = group.meta_group_rank();
                }
            }
        });

        Assert.Equal((11u, 3u, 0x7FFu, 1u, 0u), (num, rank, mask, metaSize, metaRank));
    }

    private static void VerifyG5()
    {
        uint num = 0;
        uint rank = 0;
        var sum = 0;

        launch(1, 32, () =>
        {
            var tile = tiled_partition(this_thread_block(), 32);
            var lane = (int)threadIdx.x;
            var group = labeled_partition(tile, lane % 3 == 0 ? 1 : 0);
            var groupSum = reduce(group, lane, new plus<int>());
            if (lane == 9)
            {
                num = group.num_threads();
                rank = group.thread_rank();
                sum = groupSum;
            }
        });

        Assert.Equal((11u, 3u, 165), (num, rank, sum));
    }
}
