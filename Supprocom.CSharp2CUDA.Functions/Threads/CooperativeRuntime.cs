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
                new GroupKey(GroupKind.Cluster, 0, 0, 0, cg.num_threads()),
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

    public static ClusterRuntime.SubGroupExchange<T> Exchange<T>(GroupDescriptor desc, string call, T value, bool recordValue = true) =>
        desc.Meetings("grid_group collective operations require").Exchange(desc, call, value, recordValue);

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
        where T : unmanaged =>
        Scan(group, call, value, combine, inclusive, default);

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
        where T : unmanaged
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

        var received = Exchange(desc, $"{call}:result", default(T), recordValue: false);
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
        var meetings = desc.Meetings("grid_group.memcpy_async requires");
        var (meeting, shouldCopy) = meetings.EnterMemcpy(desc, (nint)dstAddr, (nint)srcAddr, byteCount);
        if (shouldCopy)
        {
            Buffer.MemoryCopy(srcPtr, dstPtr, byteCount, byteCount);
        }

        meetings.JoinMemcpy(desc.Thread, meeting);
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

    public static T Add<T>(T left, T right) => Numbers<T>.Of.Plus(left, right);

    public static T Min<T>(T left, T right) => Numbers<T>.Of.Min(left, right);

    public static T Max<T>(T left, T right) => Numbers<T>.Of.Max(left, right);

    public static T BitAnd<T>(T left, T right) => Bits(left, right, TileArithmetic.BitOpKind.And, "bit_and");

    public static T BitXor<T>(T left, T right) => Bits(left, right, TileArithmetic.BitOpKind.Xor, "bit_xor");

    public static T BitOr<T>(T left, T right) => Bits(left, right, TileArithmetic.BitOpKind.Or, "bit_or");

    public static T Zero<T>() => Numbers<T>.Of.Zero();

    public static T AllOnes<T>() => Numbers<T>.Of.AllOnes();

    public static T MaxValue<T>() => Numbers<T>.Of.MaxValue();

    public static T MinValue<T>() => Numbers<T>.Of.MinValue();

    private static T Bits<T>(T left, T right, TileArithmetic.BitOpKind kind, string name) =>
        Numbers<T>.Of.IsInteger
            ? Numbers<T>.Of.Bits(left, right, kind)
            : throw new NotSupportedException($"cooperative_groups::{name} is not supported for {typeof(T)}.");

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
        int MemberCount)
    {
        /// <summary>Returns where the group meets.</summary>
        /// <param name="gridUse">What a grid group needs a cooperative launch for, as the error's first words.</param>
        public GroupMeetings Meetings(string gridUse) => Key.Kind switch
        {
            GroupKind.Cluster => Block.Cluster,
            GroupKind.Grid => Block.Runtime.Grid(gridUse),
            _ => Block.Group,
        };
    }
}
