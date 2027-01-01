using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Shared runtime helpers for cooperative group dispatch, votes, shuffles, reductions, scans, and async copies.</summary>
internal static class CooperativeRuntime
{
    public const int MaxTiledPartitionSize = 1024;

    // UGG override: UGG7001
    // Why: CUDA's own limits: the Programming Guide allows values of 32 bytes in coalesced groups and tiles up to 32 threads, and of 8 bytes in larger groups (11.4.2.1, 11.4.2.2, 11.6.3, 11.6.4.1).
    private const int
        MaxValueBytes = 32,
        MaxValueBytesOverAWarp = 8;

    public static void ValidateTileSize(int parentSize, int size, string paramName)
    {
        if (size <= 0 || !BitOperations.IsPow2(size) || size > MaxTiledPartitionSize || parentSize % size != 0)
        {
            throw new ArgumentException(
                $"Tile size {size} must be a power of 2, at most {MaxTiledPartitionSize}, and divide {parentSize}.",
                paramName);
        }
    }

    public static void ValidateRuntimeTileSize(uint parentSize, uint tilesz, string paramName)
    {
        if (tilesz == 0 || tilesz > ThreadBlock.WarpSize || !BitOperations.IsPow2(tilesz) || parentSize % tilesz != 0)
        {
            throw new ArgumentException(
                $"Tile size {tilesz} must be 1, 2, 4, 8, 16, or 32 and divide {parentSize}.",
                paramName);
        }
    }

    public static GroupDescriptor Describe<TGroup>(TGroup group)
    {
        var thread = CudaThread.Current;
        return group switch
        {
            thread_block tb => new GroupDescriptor(
                tb.Block,
                thread,
                new GroupKey(GroupKind.Block, tb.Block.LocalIndex, 0, 0, (uint)tb.Block.ThreadCount),
                thread.Index,
                tb.Block.ThreadCount),
            thread_block_tile tile => new GroupDescriptor(
                tile.Block,
                thread,
                new GroupKey(GroupKind.Tile, tile.Block.LocalIndex, 0, tile.StartThread, tile.TileSize),
                (int)tile.Rank,
                (int)tile.TileSize),
            coalesced_group cg => new GroupDescriptor(
                cg.Block,
                thread,
                new GroupKey(GroupKind.Coalesced, cg.Block.LocalIndex, cg.Warp, 0, cg.LaneMask),
                (int)cg.Rank,
                (int)cg.GroupSize),
            thread_group tg => tg.Describe(thread),
            cluster_group cg => new GroupDescriptor(
                cg.Block,
                thread,
                new GroupKey(GroupKind.Cluster, cg.Block.ClusterState.ClusterId, 0, 0, cg.num_threads()),
                (int)cg.thread_rank(),
                (int)cg.num_threads()),
            grid_group gg => new GroupDescriptor(
                gg.Block,
                thread,
                new GroupKey(GroupKind.Grid, 0, 0, 0, checked((uint)gg.num_threads())),
                checked((int)gg.thread_rank()),
                checked((int)gg.num_threads())),
            _ => throw new NotSupportedException($"Unsupported cooperative group type {typeof(TGroup)}."),
        };
    }

    public static void Sync<TGroup>(TGroup group)
    {
        switch (group)
        {
            case thread_block tb:
                tb.sync();
                break;
            case grid_group gg:
                gg.sync();
                break;
            case cluster_group cg:
                cg.sync();
                break;
            case thread_block_tile tile:
                tile.sync();
                break;
            case coalesced_group cg:
                cg.sync();
                break;
            case thread_group tg:
                tg.sync();
                break;
            default:
                throw new NotSupportedException($"Unsupported cooperative group type {typeof(TGroup)}.");
        }
    }

    // The Programming Guide has reduce, the scans and invoke_one_broadcast for tiles and coalesced groups; its examples of
    // reduce and the scans also pass the block.
    private static GroupDescriptor DescribeForCollective<TGroup, T>(TGroup group, string call)
    {
        var desc = Describe(group);
        if (desc.Key.Kind is GroupKind.Cluster or GroupKind.Grid)
        {
            throw new NotSupportedException($"{call} takes a thread block, a tile or a coalesced group, not a {typeof(TGroup).Name}.");
        }

        AcceptValue<T>(desc, call);
        return desc;
    }

    private static void AcceptValue<T>(GroupDescriptor desc, string call)
    {
        var largest = desc.MemberCount > ThreadBlock.WarpSize ? MaxValueBytesOverAWarp : MaxValueBytes;
        if (Unsafe.SizeOf<T>() > largest)
        {
            throw new NotSupportedException(
                $"{call} takes values of at most {largest} bytes in a group of {desc.MemberCount} threads, not {Unsafe.SizeOf<T>()}.");
        }
    }

    public static ClusterRuntime.SubGroupExchange<T> Exchange<TGroup, T>(TGroup group, string call, T value)
    {
        var desc = Describe(group);
        return Exchange(desc, call, value);
    }

    public static ClusterRuntime.SubGroupExchange<T> Exchange<T>(GroupDescriptor desc, string call, T value) =>
        desc.Key.Kind switch
        {
            GroupKind.Cluster => desc.Block.ClusterState.MeetExchange(
                desc.Thread, call, desc.Key, desc.Rank, desc.MemberCount, value),
            GroupKind.Grid => desc.Block.Runtime.MeetGridExchange(
                desc.Thread, call, desc.Key, desc.Rank, desc.MemberCount, value),
            _ => desc.Block.MeetSubGroup(
                desc.Thread, call, desc.Key, desc.Rank, desc.MemberCount, value),
        };

    private static ClusterRuntime.SubGroupExchange<T> ExchangeEmpty<T>(GroupDescriptor desc, string call)
    {
        // UGG override: UGG7001
        // Why: single-slot array yields default(T) without default! for non-winning broadcast lanes.
        var placeholder = (new T[1])[0];
        return desc.Key.Kind switch
        {
            GroupKind.Cluster => desc.Block.ClusterState.MeetExchange(
                desc.Thread, call, desc.Key, desc.Rank, desc.MemberCount, placeholder, recordValue: false),
            GroupKind.Grid => desc.Block.Runtime.MeetGridExchange(
                desc.Thread, call, desc.Key, desc.Rank, desc.MemberCount, placeholder, recordValue: false),
            _ => desc.Block.MeetSubGroup(
                desc.Thread, call, desc.Key, desc.Rank, desc.MemberCount, placeholder, recordValue: false),
        };
    }

    public static T Reduce<TGroup, T>(TGroup group, string call, T value, Func<T, T, T> combine)
    {
        var desc = DescribeForCollective<TGroup, T>(group, call);
        var exchange = Exchange(desc, call, value);
        return Fold(exchange, combine);
    }

    public static void ReduceUpdate<TGroup, T>(
        TGroup group,
        string call,
        CudaAtomicRef<T> atomic,
        T value,
        Func<T, T, T> combine,
        AtomicOpKind kind)
        where T : unmanaged
    {
        var desc = DescribeForCollective<TGroup, T>(group, call);
        var exchange = Exchange(desc, call, value);
        if (IsLowestPresent(exchange, desc.Rank))
        {
            var total = Fold(exchange, combine);
            _ = ApplyAtomicRelaxed(atomic, total, combine, kind);
        }
    }

    public static void ReduceStore<TGroup, T>(
        TGroup group,
        string call,
        CudaAtomicRef<T> atomic,
        T value,
        Func<T, T, T> combine)
        where T : unmanaged
    {
        var desc = DescribeForCollective<TGroup, T>(group, call);
        var exchange = Exchange(desc, call, value);
        if (IsLowestPresent(exchange, desc.Rank))
        {
            atomic.store(Fold(exchange, combine), CudaCalls.__NV_ATOMIC_RELAXED);
        }
    }

    public static void ReduceStore<TGroup, T>(
        TGroup group,
        string call,
        ref T dst,
        T value,
        Func<T, T, T> combine)
    {
        var desc = DescribeForCollective<TGroup, T>(group, call);
        var exchange = Exchange(desc, call, value);
        if (IsLowestPresent(exchange, desc.Rank))
        {
            dst = Fold(exchange, combine);
            Interlocked.MemoryBarrier();
        }
    }

    public static T Scan<TGroup, T>(
        TGroup group,
        string call,
        T value,
        Func<T, T, T> combine,
        bool inclusive,
        T identity)
    {
        var desc = DescribeForCollective<TGroup, T>(group, call);
        var exchange = Exchange(desc, call, value);
        return ComputeScan(exchange, desc.Rank, combine, inclusive, identity);
    }

    public static T ScanLambda<TGroup, T>(
        TGroup group,
        string call,
        T value,
        Func<T, T, T> combine,
        bool inclusive)
    {
        // UGG override: UGG7001
        // Why: single-slot array yields default(T) without default! as placeholder when combine supplies identity.
        var placeholder = (new T[1])[0];
        return Scan(group, call, value, combine, inclusive, placeholder);
    }

    public static T ScanUpdate<TGroup, T>(
        TGroup group,
        string call,
        CudaAtomicRef<T> atomic,
        T value,
        Func<T, T, T> combine,
        bool inclusive,
        T identity,
        AtomicOpKind kind)
        where T : unmanaged
    {
        var desc = DescribeForCollective<TGroup, T>(group, call);
        var exchange = Exchange(desc, $"{call}:values", value);
        var baseValue = default(T);
        if (IsLowestPresent(exchange, desc.Rank))
        {
            var total = Fold(exchange, combine);
            baseValue = ApplyAtomicRelaxed(atomic, total, combine, kind);
        }

        var broadcast = Exchange(desc, $"{call}:base", baseValue);
        var lowestRank = LowestPresentRank(exchange);
        var sharedBase = broadcast.Values[lowestRank];
        var localScan = ComputeScan(exchange, desc.Rank, combine, inclusive, identity);

        // The order of the Programming Guide's pseudocode; an operator that isn't commutative shows it.
        return combine(localScan, sharedBase);
    }

    public static T ScanUpdateLambda<TGroup, T>(
        TGroup group,
        string call,
        CudaAtomicRef<T> atomic,
        T value,
        Func<T, T, T> combine,
        bool inclusive)
        where T : unmanaged =>
        ScanUpdate(group, call, atomic, value, combine, inclusive, default, AtomicOpKind.Custom);

    public static void InvokeOne<TGroup>(TGroup group, Action fn)
    {
        var desc = Describe(group);
        var exchange = Exchange(desc, "cooperative_groups::invoke_one", 0);
        if (IsLowestPresent(exchange, desc.Rank))
        {
            fn();
        }
    }

    public static T InvokeOneBroadcast<TGroup, T>(TGroup group, Func<T> fn)
    {
        const string call = "cooperative_groups::invoke_one_broadcast";
        var desc = DescribeForCollective<TGroup, T>(group, call);
        var enter = Exchange(desc, $"{call}:enter", 0);
        var lowest = LowestPresentRank(enter);
        if (lowest == desc.Rank)
        {
            var sent = Exchange(desc, $"{call}:result", fn());
            return sent.Values[lowest];
        }

        var received = ExchangeEmpty<T>(desc, $"{call}:result");
        return received.Values[lowest];
    }

    public static void CopyMemory<TGroup, T>(
        TGroup group,
        Span<T> dst,
        ReadOnlySpan<T> src,
        nuint byteCount,
        nuint dstAlign,
        nuint dstAlignBytes,
        nuint srcAlign,
        nuint srcAlignBytes)
        where T : unmanaged
    {
        var desc = Describe(group);
        ValidateSpanBounds(dst, src, byteCount);
        unsafe
        {
            fixed (T* dstPtr = dst, srcPtr = src)
            {
                var dstAddr = (nuint)dstPtr;
                var srcAddr = (nuint)srcPtr;
                ValidateAlignment(dstAddr, dstAlign, dstAlignBytes, nameof(dst));
                ValidateAlignment(srcAddr, srcAlign, srcAlignBytes, nameof(src));
                if (byteCount > 0 && dstAddr < srcAddr + byteCount && srcAddr < dstAddr + byteCount)
                {
                    throw new ArgumentException("Source and destination spans for memcpy_async must not overlap.", nameof(dst));
                }

                ExecuteMemcpyCollective(desc, dstPtr, srcPtr, dstAddr, srcAddr, byteCount);
            }
        }
    }

    private static unsafe void ExecuteMemcpyCollective(
        GroupDescriptor desc,
        void* dstPtr,
        void* srcPtr,
        nuint dstAddr,
        nuint srcAddr,
        nuint byteCount)
    {
        var (meeting, shouldCopy) = desc.Key.Kind switch
        {
            GroupKind.Cluster => desc.Block.ClusterState.EnterMemcpy(
                desc.Key, desc.MemberCount, (nint)dstAddr, (nint)srcAddr, byteCount),
            GroupKind.Grid => desc.Block.Runtime.EnterGridMemcpy(
                desc.Key, desc.MemberCount, (nint)dstAddr, (nint)srcAddr, byteCount),
            _ => desc.Block.EnterSubGroupMemcpy(
                desc.Key, desc.MemberCount, (nint)dstAddr, (nint)srcAddr, byteCount),
        };

        if (shouldCopy)
        {
            Buffer.MemoryCopy(srcPtr, dstPtr, byteCount, byteCount);
        }

        switch (desc.Key.Kind)
        {
            case GroupKind.Cluster:
                desc.Block.ClusterState.JoinMemcpy(desc.Thread, meeting);
                break;
            case GroupKind.Grid:
                desc.Block.Runtime.JoinGridMemcpy(desc.Thread, meeting);
                break;
            default:
                desc.Block.JoinSubGroupMemcpy(desc.Thread, meeting);
                break;
        }
    }

    public static void Wait<TGroup>(TGroup group, string call)
    {
        var desc = Describe(group);
        _ = Exchange(desc, call, 0);
    }

    public static coalesced_group PartitionByLabel<TLabel>(GroupDescriptor desc, TLabel label, string call)
    {
        if (desc.MemberCount > ThreadBlock.WarpSize)
        {
            throw new NotSupportedException("labeled_partition and binary_partition support groups of at most 32 threads.");
        }

        var exchange = Exchange(desc, call, label);
        var comparer = Comparer<TLabel>.Default;
        var distinct = new List<TLabel>();
        var myMask = 0u;
        var thread = desc.Thread;

        for (var r = 0; r < exchange.Present.Length; r++)
        {
            if (!exchange.Present[r])
            {
                continue;
            }

            var other = exchange.Values[r];
            if (!ContainsLabel(distinct, other, comparer))
            {
                distinct.Add(other);
            }

            if (comparer.Compare(other, label) == 0)
            {
                var lane = desc.Key.Kind == GroupKind.Coalesced
                    ? LaneAtRank(desc.Key.MaskOrSize, r)
                    : (desc.Key.Start + r) % ThreadBlock.WarpSize;
                myMask |= 1u << lane;
            }
        }

        distinct.Sort(comparer);
        var metaRank = 0u;
        for (var i = 0; i < distinct.Count; i++)
        {
            if (comparer.Compare(distinct[i], label) == 0)
            {
                metaRank = (uint)i;
                break;
            }
        }

        var rank = (uint)BitOperations.PopCount(myMask & ((1u << thread.Lane) - 1));
        var size = (uint)BitOperations.PopCount(myMask);
        return new coalesced_group(desc.Block, thread.Warp, myMask, rank, size, (uint)distinct.Count, metaRank);
    }

    public static T ShuffleIndex<T>(GroupDescriptor desc, T value, uint srcRank)
        where T : unmanaged
    {
        AcceptValue<T>(desc, "shfl");
        if (desc.MemberCount > ThreadBlock.WarpSize)
        {
            return ShuffleLargeTile(desc, value, srcRank);
        }

        var exchange = Exchange(desc, $"shfl({typeof(T).Name})", value);
        var target = (int)(srcRank % (uint)desc.MemberCount);
        return exchange.Present[target] ? exchange.Values[target] : AllBitsSet<T>();
    }

    public static T ShuffleDelta<T>(GroupDescriptor desc, T value, int delta, bool up)
        where T : unmanaged
    {
        if (desc.MemberCount > ThreadBlock.WarpSize)
        {
            throw new NotSupportedException(
                up ? "shfl_up is not supported for tiles larger than 32 threads."
                   : "shfl_down is not supported for tiles larger than 32 threads.");
        }

        var call = up ? $"shfl_up({typeof(T).Name})" : $"shfl_down({typeof(T).Name})";
        AcceptValue<T>(desc, call);
        var exchange = Exchange(desc, call, value);
        var target = up ? desc.Rank - delta : desc.Rank + delta;
        if (delta < 0 || target < 0 || target >= desc.MemberCount)
        {
            return value;
        }

        return exchange.Present[target] ? exchange.Values[target] : AllBitsSet<T>();
    }

    public static T ShuffleXor<T>(GroupDescriptor desc, T value, int laneMask)
        where T : unmanaged
    {
        if (desc.MemberCount > ThreadBlock.WarpSize)
        {
            throw new NotSupportedException("shfl_xor is not supported for tiles larger than 32 threads.");
        }

        AcceptValue<T>(desc, "shfl_xor");
        var exchange = Exchange(desc, $"shfl_xor({typeof(T).Name})", value);
        var target = desc.Rank ^ laneMask;
        if (target < 0 || target >= desc.MemberCount)
        {
            return value;
        }

        return exchange.Present[target] ? exchange.Values[target] : AllBitsSet<T>();
    }

    public static int VoteAny(GroupDescriptor desc, int predicate)
    {
        var exchange = Exchange(desc, "any", predicate != 0);
        for (var r = 0; r < exchange.Present.Length; r++)
        {
            if (exchange.Present[r] && exchange.Values[r])
            {
                return 1;
            }
        }

        return 0;
    }

    public static int VoteAll(GroupDescriptor desc, int predicate)
    {
        var exchange = Exchange(desc, "all", predicate != 0);
        for (var r = 0; r < exchange.Present.Length; r++)
        {
            if (exchange.Present[r] && !exchange.Values[r])
            {
                return 0;
            }
        }

        return 1;
    }

    public static uint VoteBallot(GroupDescriptor desc, int predicate)
    {
        if (desc.MemberCount > ThreadBlock.WarpSize)
        {
            throw new NotSupportedException("ballot is not supported for tiles larger than 32 threads.");
        }

        var exchange = Exchange(desc, "ballot", predicate != 0);
        var mask = 0u;
        for (var r = 0; r < exchange.Present.Length; r++)
        {
            if (exchange.Present[r] && exchange.Values[r])
            {
                mask |= 1u << r;
            }
        }

        return mask;
    }

    public static uint MatchAny<T>(GroupDescriptor desc, T value)
        where T : unmanaged
    {
        if (desc.MemberCount > ThreadBlock.WarpSize)
        {
            throw new NotSupportedException("match_any is not supported for tiles larger than 32 threads.");
        }

        var exchange = Exchange(desc, $"match_any({typeof(T).Name})", value);
        var mine = MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in value));
        var mask = 0u;
        for (var r = 0; r < exchange.Present.Length; r++)
        {
            if (exchange.Present[r])
            {
                var other = MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in exchange.Values[r]));
                if (mine.SequenceEqual(other))
                {
                    mask |= 1u << r;
                }
            }
        }

        return mask;
    }

    public static uint MatchAll<T>(GroupDescriptor desc, T value, out int pred)
        where T : unmanaged
    {
        if (desc.MemberCount > ThreadBlock.WarpSize)
        {
            throw new NotSupportedException("match_all is not supported for tiles larger than 32 threads.");
        }

        var exchange = Exchange(desc, $"match_all({typeof(T).Name})", value);
        var mine = MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in value));
        var mask = 0u;
        var allMatch = true;
        for (var r = 0; r < exchange.Present.Length; r++)
        {
            if (!exchange.Present[r])
            {
                continue;
            }

            mask |= 1u << r;
            var other = MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in exchange.Values[r]));
            if (!mine.SequenceEqual(other))
            {
                allMatch = false;
            }
        }

        pred = allMatch ? 1 : 0;
        return allMatch ? mask : 0u;
    }

    public static T Add<T>(T left, T right) => NumericOps<T>.Add(left, right);

    public static T Min<T>(T left, T right) => NumericOps<T>.Min(left, right);

    public static T Max<T>(T left, T right) => NumericOps<T>.Max(left, right);

    public static T BitAnd<T>(T left, T right) => NumericOps<T>.BitAnd(left, right);

    public static T BitXor<T>(T left, T right) => NumericOps<T>.BitXor(left, right);

    public static T BitOr<T>(T left, T right) => NumericOps<T>.BitOr(left, right);

    public static T Zero<T>() => NumericOps<T>.Zero();

    public static T AllOnes<T>() => NumericOps<T>.AllOnes();

    public static T MaxValue<T>() => NumericOps<T>.MaxValue();

    public static T MinValue<T>() => NumericOps<T>.MinValue();

    private static T ShuffleLargeTile<T>(GroupDescriptor desc, T value, uint srcRank)
        where T : unmanaged
    {
        var exchange = Exchange(desc, $"shfl({typeof(T).Name})", (value, srcRank));
        for (var r = 0; r < exchange.Present.Length; r++)
        {
            if (exchange.Present[r] && exchange.Values[r].srcRank != srcRank)
            {
                var error = new InvalidOperationException(
                    "thread_block_tile.shfl for tiles larger than 32 requires all threads to pass the same source rank.");
                desc.Block.Runtime.Stop(error);
                throw error;
            }
        }

        var target = (int)(srcRank % (uint)desc.MemberCount);
        return exchange.Present[target] ? exchange.Values[target].value : AllBitsSet<T>();
    }

    private static T AllBitsSet<T>()
        where T : unmanaged
    {
        var result = default(T);
        MemoryMarshal.AsBytes(new Span<T>(ref result)).Fill(byte.MaxValue);
        return result;
    }

    private static void ValidateSpanBounds<T>(Span<T> dst, ReadOnlySpan<T> src, nuint byteCount)
        where T : unmanaged
    {
        var elemSize = (ulong)Unsafe.SizeOf<T>();
        if (byteCount > (ulong)dst.Length * elemSize)
        {
            throw new ArgumentException($"Destination span is smaller than {byteCount} bytes.", nameof(dst));
        }

        if (byteCount > (ulong)src.Length * elemSize)
        {
            throw new ArgumentException($"Source span is smaller than {byteCount} bytes.", nameof(src));
        }
    }

    private static void ValidateAlignment(nuint address, nuint align, nuint byteCount, string paramName)
    {
        if (align == 0 || !BitOperations.IsPow2(align))
        {
            throw new ArgumentException($"Alignment must be a power of 2, not {align}.", paramName);
        }

        if (byteCount % align != 0)
        {
            throw new ArgumentException($"Byte count {byteCount} must be a multiple of alignment {align}.", paramName);
        }

        if (address % align != 0)
        {
            throw new ArgumentException($"Pointer address 0x{address:X} is not aligned to {align} bytes.", paramName);
        }
    }

    private static bool ContainsLabel<TLabel>(List<TLabel> labels, TLabel candidate, Comparer<TLabel> comparer)
    {
        foreach (ref var existing in CollectionsMarshal.AsSpan(labels))
        {
            if (comparer.Compare(existing, candidate) == 0)
            {
                return true;
            }
        }

        return false;
    }

    private static int LaneAtRank(uint laneMask, int rank)
    {
        var left = laneMask;
        for (var i = 0; i < rank; i++)
        {
            left &= left - 1;
        }

        return BitOperations.TrailingZeroCount(left);
    }

    private static int LowestPresentRank<T>(ClusterRuntime.SubGroupExchange<T> exchange)
    {
        for (var r = 0; r < exchange.Present.Length; r++)
        {
            if (exchange.Present[r])
            {
                return r;
            }
        }

        throw new InvalidOperationException("Collective group had no present members.");
    }

    private static bool IsLowestPresent<T>(ClusterRuntime.SubGroupExchange<T> exchange, int rank) =>
        LowestPresentRank(exchange) == rank;

    private static T Fold<T>(ClusterRuntime.SubGroupExchange<T> exchange, Func<T, T, T> combine)
    {
        var first = LowestPresentRank(exchange);
        var acc = exchange.Values[first];
        for (var r = first + 1; r < exchange.Present.Length; r++)
        {
            if (exchange.Present[r])
            {
                acc = combine(acc, exchange.Values[r]);
            }
        }

        return acc;
    }

    private static T ComputeScan<T>(
        ClusterRuntime.SubGroupExchange<T> exchange,
        int myRank,
        Func<T, T, T> combine,
        bool inclusive,
        T identity)
    {
        var hasAcc = false;
        var acc = identity;
        var end = inclusive ? myRank + 1 : myRank;
        for (var r = 0; r < end; r++)
        {
            if (!exchange.Present[r])
            {
                continue;
            }

            if (!hasAcc)
            {
                acc = exchange.Values[r];
                hasAcc = true;
            }
            else
            {
                acc = combine(acc, exchange.Values[r]);
            }
        }

        return acc;
    }

    private static T ApplyAtomicRelaxed<T>(
        CudaAtomicRef<T> atomic,
        T total,
        Func<T, T, T> combine,
        AtomicOpKind kind)
        where T : unmanaged
    {
        const int Relaxed = CudaCalls.__NV_ATOMIC_RELAXED;
        return kind switch
        {
            AtomicOpKind.Add => atomic.fetch_add(total, Relaxed),
            AtomicOpKind.BitAnd => atomic.fetch_and(total, Relaxed),
            AtomicOpKind.BitOr => atomic.fetch_or(total, Relaxed),
            AtomicOpKind.BitXor => atomic.fetch_xor(total, Relaxed),
            AtomicOpKind.Min => atomic.fetch_min(total, Relaxed),
            AtomicOpKind.Max => atomic.fetch_max(total, Relaxed),
            _ => ApplyAtomicCasRelaxed(atomic, total, combine),
        };
    }

    private static T ApplyAtomicCasRelaxed<T>(CudaAtomicRef<T> atomic, T total, Func<T, T, T> combine)
        where T : unmanaged
    {
        const int Relaxed = CudaCalls.__NV_ATOMIC_RELAXED;
        var expected = atomic.load(Relaxed);
        while (true)
        {
            var desired = combine(expected, total);
            var original = expected;
            if (atomic.compare_exchange_weak(ref expected, desired, Relaxed, Relaxed))
            {
                return original;
            }
        }
    }

    internal enum AtomicOpKind
    {
        Custom,
        Add,
        Min,
        Max,
        BitAnd,
        BitXor,
        BitOr,
    }

    internal readonly record struct GroupDescriptor(
        ThreadBlock Block,
        CudaThread Thread,
        GroupKey Key,
        int Rank,
        int MemberCount);

    private static class NumericOps<T>
    {
        public static T Add(T a, T b)
        {
            if (typeof(T) == typeof(int))
            {
                return Unsafe.BitCast<int, T>(unchecked(Unsafe.BitCast<T, int>(a) + Unsafe.BitCast<T, int>(b)));
            }

            if (typeof(T) == typeof(uint))
            {
                return Unsafe.BitCast<uint, T>(unchecked(Unsafe.BitCast<T, uint>(a) + Unsafe.BitCast<T, uint>(b)));
            }

            if (typeof(T) == typeof(long))
            {
                return Unsafe.BitCast<long, T>(unchecked(Unsafe.BitCast<T, long>(a) + Unsafe.BitCast<T, long>(b)));
            }

            if (typeof(T) == typeof(ulong))
            {
                return Unsafe.BitCast<ulong, T>(unchecked(Unsafe.BitCast<T, ulong>(a) + Unsafe.BitCast<T, ulong>(b)));
            }

            if (typeof(T) == typeof(float))
            {
                return Unsafe.BitCast<float, T>(Unsafe.BitCast<T, float>(a) + Unsafe.BitCast<T, float>(b));
            }

            if (typeof(T) == typeof(double))
            {
                return Unsafe.BitCast<double, T>(Unsafe.BitCast<T, double>(a) + Unsafe.BitCast<T, double>(b));
            }

            return AddNarrow(a, b);
        }

        public static T Min(T a, T b)
        {
            if (typeof(T) == typeof(int))
            {
                return Select(Unsafe.BitCast<T, int>(a), Unsafe.BitCast<T, int>(b), minimum: true);
            }

            if (typeof(T) == typeof(uint))
            {
                return Select(Unsafe.BitCast<T, uint>(a), Unsafe.BitCast<T, uint>(b), minimum: true);
            }

            if (typeof(T) == typeof(long))
            {
                return Select(Unsafe.BitCast<T, long>(a), Unsafe.BitCast<T, long>(b), minimum: true);
            }

            if (typeof(T) == typeof(ulong))
            {
                return Select(Unsafe.BitCast<T, ulong>(a), Unsafe.BitCast<T, ulong>(b), minimum: true);
            }

            if (typeof(T) == typeof(float))
            {
                return Select(Unsafe.BitCast<T, float>(a), Unsafe.BitCast<T, float>(b), minimum: true);
            }

            if (typeof(T) == typeof(double))
            {
                return Select(Unsafe.BitCast<T, double>(a), Unsafe.BitCast<T, double>(b), minimum: true);
            }

            return CompareNarrow(a, b, minimum: true);
        }

        public static T Max(T a, T b)
        {
            if (typeof(T) == typeof(int))
            {
                return Select(Unsafe.BitCast<T, int>(a), Unsafe.BitCast<T, int>(b), minimum: false);
            }

            if (typeof(T) == typeof(uint))
            {
                return Select(Unsafe.BitCast<T, uint>(a), Unsafe.BitCast<T, uint>(b), minimum: false);
            }

            if (typeof(T) == typeof(long))
            {
                return Select(Unsafe.BitCast<T, long>(a), Unsafe.BitCast<T, long>(b), minimum: false);
            }

            if (typeof(T) == typeof(ulong))
            {
                return Select(Unsafe.BitCast<T, ulong>(a), Unsafe.BitCast<T, ulong>(b), minimum: false);
            }

            if (typeof(T) == typeof(float))
            {
                return Select(Unsafe.BitCast<T, float>(a), Unsafe.BitCast<T, float>(b), minimum: false);
            }

            if (typeof(T) == typeof(double))
            {
                return Select(Unsafe.BitCast<T, double>(a), Unsafe.BitCast<T, double>(b), minimum: false);
            }

            return CompareNarrow(a, b, minimum: false);
        }

        public static T BitAnd(T a, T b)
        {
            if (typeof(T) == typeof(int))
            {
                return Unsafe.BitCast<int, T>(Unsafe.BitCast<T, int>(a) & Unsafe.BitCast<T, int>(b));
            }

            if (typeof(T) == typeof(uint))
            {
                return Unsafe.BitCast<uint, T>(Unsafe.BitCast<T, uint>(a) & Unsafe.BitCast<T, uint>(b));
            }

            if (typeof(T) == typeof(long))
            {
                return Unsafe.BitCast<long, T>(Unsafe.BitCast<T, long>(a) & Unsafe.BitCast<T, long>(b));
            }

            if (typeof(T) == typeof(ulong))
            {
                return Unsafe.BitCast<ulong, T>(Unsafe.BitCast<T, ulong>(a) & Unsafe.BitCast<T, ulong>(b));
            }

            return BitAndNarrow(a, b);
        }

        public static T BitXor(T a, T b)
        {
            if (typeof(T) == typeof(int))
            {
                return Unsafe.BitCast<int, T>(Unsafe.BitCast<T, int>(a) ^ Unsafe.BitCast<T, int>(b));
            }

            if (typeof(T) == typeof(uint))
            {
                return Unsafe.BitCast<uint, T>(Unsafe.BitCast<T, uint>(a) ^ Unsafe.BitCast<T, uint>(b));
            }

            if (typeof(T) == typeof(long))
            {
                return Unsafe.BitCast<long, T>(Unsafe.BitCast<T, long>(a) ^ Unsafe.BitCast<T, long>(b));
            }

            if (typeof(T) == typeof(ulong))
            {
                return Unsafe.BitCast<ulong, T>(Unsafe.BitCast<T, ulong>(a) ^ Unsafe.BitCast<T, ulong>(b));
            }

            return BitXorNarrow(a, b);
        }

        public static T BitOr(T a, T b)
        {
            if (typeof(T) == typeof(int))
            {
                return Unsafe.BitCast<int, T>(Unsafe.BitCast<T, int>(a) | Unsafe.BitCast<T, int>(b));
            }

            if (typeof(T) == typeof(uint))
            {
                return Unsafe.BitCast<uint, T>(Unsafe.BitCast<T, uint>(a) | Unsafe.BitCast<T, uint>(b));
            }

            if (typeof(T) == typeof(long))
            {
                return Unsafe.BitCast<long, T>(Unsafe.BitCast<T, long>(a) | Unsafe.BitCast<T, long>(b));
            }

            if (typeof(T) == typeof(ulong))
            {
                return Unsafe.BitCast<ulong, T>(Unsafe.BitCast<T, ulong>(a) | Unsafe.BitCast<T, ulong>(b));
            }

            return BitOrNarrow(a, b);
        }

        public static T Zero()
        {
            if (typeof(T) == typeof(int))
            {
                return Unsafe.BitCast<int, T>(0);
            }

            if (typeof(T) == typeof(uint))
            {
                return Unsafe.BitCast<uint, T>(0u);
            }

            if (typeof(T) == typeof(long))
            {
                return Unsafe.BitCast<long, T>(0L);
            }

            if (typeof(T) == typeof(ulong))
            {
                return Unsafe.BitCast<ulong, T>(0UL);
            }

            if (typeof(T) == typeof(float))
            {
                return Unsafe.BitCast<float, T>(0f);
            }

            if (typeof(T) == typeof(double))
            {
                return Unsafe.BitCast<double, T>(0.0);
            }

            return ZeroNarrow();
        }

        private static T ZeroNarrow()
        {
            if (typeof(T) == typeof(short))
            {
                return Unsafe.BitCast<short, T>((short)0);
            }

            if (typeof(T) == typeof(ushort))
            {
                return Unsafe.BitCast<ushort, T>((ushort)0);
            }

            if (typeof(T) == typeof(sbyte))
            {
                return Unsafe.BitCast<sbyte, T>((sbyte)0);
            }

            if (typeof(T) == typeof(byte))
            {
                return Unsafe.BitCast<byte, T>((byte)0);
            }

            if (typeof(T) == typeof(Half))
            {
                return Unsafe.BitCast<Half, T>(Half.Zero);
            }

            throw new NotSupportedException($"No zero identity is defined for {typeof(T)}.");
        }

        public static T AllOnes()
        {
            if (typeof(T) == typeof(int))
            {
                return Unsafe.BitCast<int, T>(-1);
            }

            if (typeof(T) == typeof(uint))
            {
                return Unsafe.BitCast<uint, T>(uint.MaxValue);
            }

            if (typeof(T) == typeof(long))
            {
                return Unsafe.BitCast<long, T>(-1L);
            }

            if (typeof(T) == typeof(ulong))
            {
                return Unsafe.BitCast<ulong, T>(ulong.MaxValue);
            }

            if (typeof(T) == typeof(short))
            {
                return Unsafe.BitCast<short, T>((short)-1);
            }

            if (typeof(T) == typeof(ushort))
            {
                return Unsafe.BitCast<ushort, T>(ushort.MaxValue);
            }

            if (typeof(T) == typeof(sbyte))
            {
                return Unsafe.BitCast<sbyte, T>((sbyte)-1);
            }

            if (typeof(T) == typeof(byte))
            {
                return Unsafe.BitCast<byte, T>(byte.MaxValue);
            }

            throw new NotSupportedException($"No all-ones identity is defined for {typeof(T)}.");
        }

        public static T MaxValue()
        {
            if (typeof(T) == typeof(int))
            {
                return Unsafe.BitCast<int, T>(int.MaxValue);
            }

            if (typeof(T) == typeof(uint))
            {
                return Unsafe.BitCast<uint, T>(uint.MaxValue);
            }

            if (typeof(T) == typeof(long))
            {
                return Unsafe.BitCast<long, T>(long.MaxValue);
            }

            if (typeof(T) == typeof(ulong))
            {
                return Unsafe.BitCast<ulong, T>(ulong.MaxValue);
            }

            if (typeof(T) == typeof(float))
            {
                return Unsafe.BitCast<float, T>(float.PositiveInfinity);
            }

            if (typeof(T) == typeof(double))
            {
                return Unsafe.BitCast<double, T>(double.PositiveInfinity);
            }

            return MaxValueNarrow();
        }

        public static T MinValue()
        {
            if (typeof(T) == typeof(int))
            {
                return Unsafe.BitCast<int, T>(int.MinValue);
            }

            if (typeof(T) == typeof(uint))
            {
                return Unsafe.BitCast<uint, T>(uint.MinValue);
            }

            if (typeof(T) == typeof(long))
            {
                return Unsafe.BitCast<long, T>(long.MinValue);
            }

            if (typeof(T) == typeof(ulong))
            {
                return Unsafe.BitCast<ulong, T>(ulong.MinValue);
            }

            if (typeof(T) == typeof(float))
            {
                return Unsafe.BitCast<float, T>(float.NegativeInfinity);
            }

            if (typeof(T) == typeof(double))
            {
                return Unsafe.BitCast<double, T>(double.NegativeInfinity);
            }

            return MinValueNarrow();
        }

        private static T Select<TNum>(TNum x, TNum y, bool minimum)
            where TNum : unmanaged, IComparisonOperators<TNum, TNum, bool>
        {
            var chosen = minimum ? (x < y ? x : y) : (x > y ? x : y);
            return Unsafe.BitCast<TNum, T>(chosen);
        }

        private static T AddNarrow(T a, T b)
        {
            if (typeof(T) == typeof(short))
            {
                return Unsafe.BitCast<short, T>(unchecked((short)(Unsafe.BitCast<T, short>(a) + Unsafe.BitCast<T, short>(b))));
            }

            if (typeof(T) == typeof(ushort))
            {
                return Unsafe.BitCast<ushort, T>(unchecked((ushort)(Unsafe.BitCast<T, ushort>(a) + Unsafe.BitCast<T, ushort>(b))));
            }

            if (typeof(T) == typeof(sbyte))
            {
                return Unsafe.BitCast<sbyte, T>(unchecked((sbyte)(Unsafe.BitCast<T, sbyte>(a) + Unsafe.BitCast<T, sbyte>(b))));
            }

            if (typeof(T) == typeof(byte))
            {
                return Unsafe.BitCast<byte, T>(unchecked((byte)(Unsafe.BitCast<T, byte>(a) + Unsafe.BitCast<T, byte>(b))));
            }

            if (typeof(T) == typeof(Half))
            {
                return Unsafe.BitCast<Half, T>(Unsafe.BitCast<T, Half>(a) + Unsafe.BitCast<T, Half>(b));
            }

            throw new NotSupportedException($"cooperative_groups::plus is not supported for {typeof(T)}.");
        }

        private static T CompareNarrow(T a, T b, bool minimum)
        {
            if (typeof(T) == typeof(short))
            {
                return Select(Unsafe.BitCast<T, short>(a), Unsafe.BitCast<T, short>(b), minimum);
            }

            if (typeof(T) == typeof(ushort))
            {
                return Select(Unsafe.BitCast<T, ushort>(a), Unsafe.BitCast<T, ushort>(b), minimum);
            }

            if (typeof(T) == typeof(sbyte))
            {
                return Select(Unsafe.BitCast<T, sbyte>(a), Unsafe.BitCast<T, sbyte>(b), minimum);
            }

            if (typeof(T) == typeof(byte))
            {
                return Select(Unsafe.BitCast<T, byte>(a), Unsafe.BitCast<T, byte>(b), minimum);
            }

            if (typeof(T) == typeof(Half))
            {
                return Select(Unsafe.BitCast<T, Half>(a), Unsafe.BitCast<T, Half>(b), minimum);
            }

            var name = minimum ? "less" : "greater";
            throw new NotSupportedException($"cooperative_groups::{name} is not supported for {typeof(T)}.");
        }

        private static T BitAndNarrow(T a, T b)
        {
            if (typeof(T) == typeof(short))
            {
                return Unsafe.BitCast<short, T>((short)(Unsafe.BitCast<T, short>(a) & Unsafe.BitCast<T, short>(b)));
            }

            if (typeof(T) == typeof(ushort))
            {
                return Unsafe.BitCast<ushort, T>((ushort)(Unsafe.BitCast<T, ushort>(a) & Unsafe.BitCast<T, ushort>(b)));
            }

            if (typeof(T) == typeof(sbyte))
            {
                return Unsafe.BitCast<sbyte, T>((sbyte)(Unsafe.BitCast<T, sbyte>(a) & Unsafe.BitCast<T, sbyte>(b)));
            }

            if (typeof(T) == typeof(byte))
            {
                return Unsafe.BitCast<byte, T>((byte)(Unsafe.BitCast<T, byte>(a) & Unsafe.BitCast<T, byte>(b)));
            }

            throw new NotSupportedException($"cooperative_groups::bit_and is not supported for {typeof(T)}.");
        }

        private static T BitXorNarrow(T a, T b)
        {
            if (typeof(T) == typeof(short))
            {
                return Unsafe.BitCast<short, T>((short)(Unsafe.BitCast<T, short>(a) ^ Unsafe.BitCast<T, short>(b)));
            }

            if (typeof(T) == typeof(ushort))
            {
                return Unsafe.BitCast<ushort, T>((ushort)(Unsafe.BitCast<T, ushort>(a) ^ Unsafe.BitCast<T, ushort>(b)));
            }

            if (typeof(T) == typeof(sbyte))
            {
                return Unsafe.BitCast<sbyte, T>((sbyte)(Unsafe.BitCast<T, sbyte>(a) ^ Unsafe.BitCast<T, sbyte>(b)));
            }

            if (typeof(T) == typeof(byte))
            {
                return Unsafe.BitCast<byte, T>((byte)(Unsafe.BitCast<T, byte>(a) ^ Unsafe.BitCast<T, byte>(b)));
            }

            throw new NotSupportedException($"cooperative_groups::bit_xor is not supported for {typeof(T)}.");
        }

        private static T BitOrNarrow(T a, T b)
        {
            if (typeof(T) == typeof(short))
            {
                return Unsafe.BitCast<short, T>((short)(Unsafe.BitCast<T, short>(a) | Unsafe.BitCast<T, short>(b)));
            }

            if (typeof(T) == typeof(ushort))
            {
                return Unsafe.BitCast<ushort, T>((ushort)(Unsafe.BitCast<T, ushort>(a) | Unsafe.BitCast<T, ushort>(b)));
            }

            if (typeof(T) == typeof(sbyte))
            {
                return Unsafe.BitCast<sbyte, T>((sbyte)(Unsafe.BitCast<T, sbyte>(a) | Unsafe.BitCast<T, sbyte>(b)));
            }

            if (typeof(T) == typeof(byte))
            {
                return Unsafe.BitCast<byte, T>((byte)(Unsafe.BitCast<T, byte>(a) | Unsafe.BitCast<T, byte>(b)));
            }

            throw new NotSupportedException($"cooperative_groups::bit_or is not supported for {typeof(T)}.");
        }

        private static T MaxValueNarrow()
        {
            if (typeof(T) == typeof(short))
            {
                return Unsafe.BitCast<short, T>(short.MaxValue);
            }

            if (typeof(T) == typeof(ushort))
            {
                return Unsafe.BitCast<ushort, T>(ushort.MaxValue);
            }

            if (typeof(T) == typeof(sbyte))
            {
                return Unsafe.BitCast<sbyte, T>(sbyte.MaxValue);
            }

            if (typeof(T) == typeof(byte))
            {
                return Unsafe.BitCast<byte, T>(byte.MaxValue);
            }

            if (typeof(T) == typeof(Half))
            {
                return Unsafe.BitCast<Half, T>(Half.PositiveInfinity);
            }

            throw new NotSupportedException($"No maximum identity is defined for {typeof(T)}.");
        }

        private static T MinValueNarrow()
        {
            if (typeof(T) == typeof(short))
            {
                return Unsafe.BitCast<short, T>(short.MinValue);
            }

            if (typeof(T) == typeof(ushort))
            {
                return Unsafe.BitCast<ushort, T>(ushort.MinValue);
            }

            if (typeof(T) == typeof(sbyte))
            {
                return Unsafe.BitCast<sbyte, T>(sbyte.MinValue);
            }

            if (typeof(T) == typeof(byte))
            {
                return Unsafe.BitCast<byte, T>(byte.MinValue);
            }

            if (typeof(T) == typeof(Half))
            {
                return Unsafe.BitCast<Half, T>(Half.NegativeInfinity);
            }

            throw new NotSupportedException($"No minimum identity is defined for {typeof(T)}.");
        }
    }
}
