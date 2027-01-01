using System.Numerics;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    private const int UnspecifiedCallerLine = 0;

    /// <summary>Launches <paramref name="kernel"/> with every block of the grid running concurrently so grid-wide sync is valid.</summary>
    /// <param name="grid">The number of blocks in the grid.</param>
    /// <param name="block">The number of threads in each block.</param>
    /// <param name="sharedBytes">The dynamic shared memory size in bytes for each block.</param>
    /// <param name="kernel">What each thread does.</param>
    /// <remarks>
    /// <para>
    /// Each block gets its own threads and shared memory. <c>this_grid().is_valid()</c> returns <see langword="true"/>
    /// inside this launch. Deadlock detection spans all blocks of the grid. If the system refuses to start a thread,
    /// <see cref="InvalidOperationException"/> is thrown.
    /// </para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group" and <c>cudaLaunchCooperativeKernel</c>.</para>
    /// </remarks>
    [CudaName("cudaLaunchCooperativeKernel")]
    public static void cudaLaunchCooperativeKernel(dim3 grid, dim3 block, int sharedBytes, Action kernel)
    {
        ArgumentNullException.ThrowIfNull(kernel);
        DeviceRuntime.RunGrid(() => ClusterRuntime.Run(grid, block, sharedBytes, kernel, cluster: null, isCooperative: true));
    }

    /// <summary>Returns the cooperative group representing the calling thread's block.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Group".</para>
    /// </remarks>
    [CudaName("cooperative_groups::this_thread_block")]
    public static thread_block this_thread_block() => new(CudaThread.Current.Block);

    /// <summary>Returns the cooperative group representing the calling thread's block, accepting tile scratch memory.</summary>
    /// <param name="memory">Tile scratch storage (unused on the processor).</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("cooperative_groups::this_thread_block")]
    public static thread_block this_thread_block(ref block_tile_memory memory)
    {
        _ = memory;
        return new thread_block(CudaThread.Current.Block);
    }

    /// <summary>Returns the cooperative group representing the entire grid.</summary>
    /// <remarks>
    /// <para>Result: exact; <see cref="grid_group.is_valid"/> is <see langword="true"/> only under <see cref="cudaLaunchCooperativeKernel"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("cooperative_groups::this_grid")]
    public static grid_group this_grid() => new(CudaThread.Current.Block);

    /// <summary>Returns a coalesced group of lanes from the calling warp that meet at the same source location.</summary>
    /// <param name="file">Filled in by the compiler.</param>
    /// <param name="line">Filled in by the compiler.</param>
    /// <remarks>
    /// <para>
    /// "Active together" is defined here as every unfinished lane of the warp reaching this call at the same source
    /// location while every remaining unfinished lane waits in another call or has exited. Lanes at different source
    /// locations never join the same group. <c>meta_group_size</c> is 1 and <c>meta_group_rank</c> is 0.
    /// </para>
    /// <para>Result: exact under that definition.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
    /// </remarks>
    [CudaName("cooperative_groups::coalesced_threads")]
    public static coalesced_group coalesced_threads(
        [CallerFilePath] string file = "",
        [CallerLineNumber] int line = UnspecifiedCallerLine)
    {
        var thread = CudaThread.Current;
        var mask = thread.Block.Runtime.MeetCoalesced(thread, file, line);
        var rank = (uint)BitOperations.PopCount(mask & ((1u << thread.Lane) - 1));
        var count = (uint)BitOperations.PopCount(mask);
        return new coalesced_group(thread.Block, thread.Warp, mask, rank, count, metaGroupSize: 1, metaGroupRank: 0);
    }

    /// <summary>Partitions a <see cref="thread_block"/> into consecutive tiles of <paramref name="size"/> threads.</summary>
    /// <param name="parent">The parent thread block.</param>
    /// <param name="size">The tile size (a power of 2, at most 1024, dividing the parent's size).</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("cooperative_groups::tiled_partition")]
    public static thread_block_tile tiled_partition(thread_block parent, [CudaTemplateArgument] int size)
    {
        var block = parent.Block;
        var parentSize = block.ThreadCount;
        CooperativeRuntime.ValidateTileSize(parentSize, size, nameof(size));
        var parentRank = CudaThread.Current.Index;
        var metaRank = parentRank / size;
        var rank = parentRank % size;
        return new thread_block_tile(block, metaRank * size, (uint)size, (uint)rank, (uint)(parentSize / size), (uint)metaRank);
    }

    /// <summary>Partitions a <see cref="thread_block_tile"/> into consecutive sub-tiles of <paramref name="size"/> threads.</summary>
    /// <param name="parent">The parent tile.</param>
    /// <param name="size">The sub-tile size (a power of 2, at most 1024, dividing the parent's size).</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("cooperative_groups::tiled_partition")]
    public static thread_block_tile tiled_partition(thread_block_tile parent, [CudaTemplateArgument] int size)
    {
        var block = parent.Block;
        var parentSize = (int)parent.TileSize;
        CooperativeRuntime.ValidateTileSize(parentSize, size, nameof(size));
        var parentRank = (int)parent.Rank;
        var metaRank = parentRank / size;
        var rank = parentRank % size;
        return new thread_block_tile(
            block,
            parent.StartThread + (metaRank * size),
            (uint)size,
            (uint)rank,
            (uint)(parentSize / size),
            (uint)metaRank);
    }

    /// <summary>Partitions a <see cref="thread_group"/> into tiles of runtime size <paramref name="tilesz"/> (1, 2, 4, 8, 16, or 32).</summary>
    /// <param name="parent">The parent thread group.</param>
    /// <param name="tilesz">The runtime tile size (1, 2, 4, 8, 16, or 32, dividing the parent's size).</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Group".</para>
    /// </remarks>
    [CudaName("cooperative_groups::tiled_partition")]
    public static thread_group tiled_partition(thread_group parent, uint tilesz)
    {
        var block = parent.Block;
        var parentSize = parent.size();
        CooperativeRuntime.ValidateRuntimeTileSize(parentSize, tilesz, nameof(tilesz));
        var parentRank = parent.thread_rank();
        var metaRank = parentRank / tilesz;
        var rank = parentRank % tilesz;
        return new thread_group(block, parent.StartThread + (int)(metaRank * tilesz), tilesz, rank, isBlock: false);
    }

    /// <summary>Partitions a <see cref="coalesced_group"/> by equal <paramref name="label"/> values.</summary>
    /// <typeparam name="TLabel">The label type.</typeparam>
    /// <param name="g">The parent coalesced group.</param>
    /// <param name="label">The calling member's label.</param>
    /// <remarks>
    /// <para><c>meta_group_size</c> is the number of distinct labels and <c>meta_group_rank</c> is the caller's label index in ascending order.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Labeled Partition".</para>
    /// </remarks>
    [CudaName("cooperative_groups::labeled_partition")]
    public static coalesced_group labeled_partition<TLabel>(coalesced_group g, TLabel label) =>
        CooperativeRuntime.PartitionByLabel(CooperativeRuntime.Describe(g), label, $"labeled_partition({typeof(TLabel).Name})");

    /// <summary>Partitions a <see cref="thread_block_tile"/> (at most 32 threads) by equal <paramref name="label"/> values.</summary>
    /// <typeparam name="TLabel">The label type.</typeparam>
    /// <param name="g">The parent tile.</param>
    /// <param name="label">The calling member's label.</param>
    /// <remarks>
    /// <para><c>meta_group_size</c> is the number of distinct labels and <c>meta_group_rank</c> is the caller's label index in ascending order.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Labeled Partition".</para>
    /// </remarks>
    [CudaName("cooperative_groups::labeled_partition")]
    public static coalesced_group labeled_partition<TLabel>(thread_block_tile g, TLabel label) =>
        CooperativeRuntime.PartitionByLabel(CooperativeRuntime.Describe(g), label, $"labeled_partition({typeof(TLabel).Name})");

    /// <summary>Partitions a <see cref="coalesced_group"/> into two groups according to <paramref name="pred"/>.</summary>
    /// <param name="g">The parent coalesced group.</param>
    /// <param name="pred">The calling member's predicate.</param>
    /// <remarks>
    /// <para><c>meta_group_size</c> is the number of distinct predicate values present and <c>meta_group_rank</c> orders <see langword="false"/> before <see langword="true"/>.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Binary Partition".</para>
    /// </remarks>
    [CudaName("cooperative_groups::binary_partition")]
    public static coalesced_group binary_partition(coalesced_group g, bool pred) =>
        CooperativeRuntime.PartitionByLabel(CooperativeRuntime.Describe(g), pred ? 1 : 0, "binary_partition");

    /// <summary>Partitions a <see cref="thread_block_tile"/> (at most 32 threads) into two groups according to <paramref name="pred"/>.</summary>
    /// <param name="g">The parent tile.</param>
    /// <param name="pred">The calling member's predicate.</param>
    /// <remarks>
    /// <para><c>meta_group_size</c> is the number of distinct predicate values present and <c>meta_group_rank</c> orders <see langword="false"/> before <see langword="true"/>.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Binary Partition".</para>
    /// </remarks>
    [CudaName("cooperative_groups::binary_partition")]
    public static coalesced_group binary_partition(thread_block_tile g, bool pred) =>
        CooperativeRuntime.PartitionByLabel(CooperativeRuntime.Describe(g), pred ? 1 : 0, "binary_partition");

    /// <summary>Synchronizes all unfinished members of <paramref name="group"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <param name="group">The group to synchronize.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Synchronization".</para>
    /// </remarks>
    [CudaName("cooperative_groups::sync")]
    public static void sync<TGroup>(TGroup group) => CooperativeRuntime.Sync(group);

    /// <summary>Reduces <paramref name="val"/> across <paramref name="group"/> using <paramref name="op"/> in ascending rank order.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The binary reduction operator.</param>
    /// <remarks>
    /// <para>Result: exact for wrapping integer arithmetic; left-to-right rounded order for floating point.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce")]
    public static T reduce<TGroup, T>(TGroup group, T val, Func<T, T, T> op) =>
        CooperativeRuntime.Reduce(group, $"reduce({typeof(T).Name})", val, op);

    /// <summary>Reduces <paramref name="val"/> across <paramref name="group"/> using <see cref="plus{T}"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact for wrapping integer arithmetic; left-to-right rounded order for floating point.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce")]
    public static T reduce<TGroup, T>(TGroup group, T val, plus<T> op)
    {
        _ = op;
        return CooperativeRuntime.Reduce(group, $"reduce+({typeof(T).Name})", val, CooperativeRuntime.Add);
    }

    /// <summary>Reduces <paramref name="val"/> across <paramref name="group"/> using <see cref="less{T}"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce")]
    public static T reduce<TGroup, T>(TGroup group, T val, less<T> op)
    {
        _ = op;
        return CooperativeRuntime.Reduce(group, $"reduce<({typeof(T).Name})", val, CooperativeRuntime.Min);
    }

    /// <summary>Reduces <paramref name="val"/> across <paramref name="group"/> using <see cref="greater{T}"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce")]
    public static T reduce<TGroup, T>(TGroup group, T val, greater<T> op)
    {
        _ = op;
        return CooperativeRuntime.Reduce(group, $"reduce>({typeof(T).Name})", val, CooperativeRuntime.Max);
    }

    /// <summary>Reduces <paramref name="val"/> across <paramref name="group"/> using <see cref="bit_and{T}"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce")]
    public static T reduce<TGroup, T>(TGroup group, T val, bit_and<T> op)
    {
        _ = op;
        return CooperativeRuntime.Reduce(group, $"reduce&({typeof(T).Name})", val, CooperativeRuntime.BitAnd);
    }

    /// <summary>Reduces <paramref name="val"/> across <paramref name="group"/> using <see cref="bit_xor{T}"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce")]
    public static T reduce<TGroup, T>(TGroup group, T val, bit_xor<T> op)
    {
        _ = op;
        return CooperativeRuntime.Reduce(group, $"reduce^({typeof(T).Name})", val, CooperativeRuntime.BitXor);
    }

    /// <summary>Reduces <paramref name="val"/> across <paramref name="group"/> using <see cref="bit_or{T}"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce")]
    public static T reduce<TGroup, T>(TGroup group, T val, bit_or<T> op)
    {
        _ = op;
        return CooperativeRuntime.Reduce(group, $"reduce|({typeof(T).Name})", val, CooperativeRuntime.BitOr);
    }

    /// <summary>Reduces <paramref name="val"/> across <paramref name="group"/> and applies the total once to <paramref name="atomic"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The binary reduction operator.</param>
    /// <remarks>
    /// <para>Result: exact; updated once per group with relaxed memory ordering.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_update_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_update_async")]
    public static void reduce_update_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, Func<T, T, T> op)
        where T : unmanaged =>
        CooperativeRuntime.ReduceUpdate(
            group, $"reduce_update_async({typeof(T).Name})", atomic, val, op, CooperativeRuntime.AtomicOpKind.Custom);

    /// <summary>Reduces <paramref name="val"/> using <see cref="plus{T}"/> and updates <paramref name="atomic"/> once per group.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact for integers; updated once per group with relaxed memory ordering.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_update_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_update_async")]
    public static void reduce_update_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, plus<T> op)
        where T : unmanaged
    {
        _ = op;
        CooperativeRuntime.ReduceUpdate(
            group, $"reduce_update_async+({typeof(T).Name})", atomic, val, CooperativeRuntime.Add, CooperativeRuntime.AtomicOpKind.Add);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="less{T}"/> and updates <paramref name="atomic"/> once per group.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact; updated once per group with relaxed memory ordering.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_update_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_update_async")]
    public static void reduce_update_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, less<T> op)
        where T : unmanaged
    {
        _ = op;
        CooperativeRuntime.ReduceUpdate(
            group, $"reduce_update_async<({typeof(T).Name})", atomic, val, CooperativeRuntime.Min, CooperativeRuntime.AtomicOpKind.Min);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="greater{T}"/> and updates <paramref name="atomic"/> once per group.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact; updated once per group with relaxed memory ordering.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_update_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_update_async")]
    public static void reduce_update_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, greater<T> op)
        where T : unmanaged
    {
        _ = op;
        CooperativeRuntime.ReduceUpdate(
            group, $"reduce_update_async>({typeof(T).Name})", atomic, val, CooperativeRuntime.Max, CooperativeRuntime.AtomicOpKind.Max);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="bit_and{T}"/> and updates <paramref name="atomic"/> once per group.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact; updated once per group with relaxed memory ordering.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_update_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_update_async")]
    public static void reduce_update_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, bit_and<T> op)
        where T : unmanaged
    {
        _ = op;
        CooperativeRuntime.ReduceUpdate(
            group, $"reduce_update_async&({typeof(T).Name})", atomic, val, CooperativeRuntime.BitAnd, CooperativeRuntime.AtomicOpKind.BitAnd);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="bit_xor{T}"/> and updates <paramref name="atomic"/> once per group.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact; updated once per group with relaxed memory ordering.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_update_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_update_async")]
    public static void reduce_update_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, bit_xor<T> op)
        where T : unmanaged
    {
        _ = op;
        CooperativeRuntime.ReduceUpdate(
            group, $"reduce_update_async^({typeof(T).Name})", atomic, val, CooperativeRuntime.BitXor, CooperativeRuntime.AtomicOpKind.BitXor);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="bit_or{T}"/> and updates <paramref name="atomic"/> once per group.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact; updated once per group with relaxed memory ordering.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_update_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_update_async")]
    public static void reduce_update_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, bit_or<T> op)
        where T : unmanaged
    {
        _ = op;
        CooperativeRuntime.ReduceUpdate(
            group, $"reduce_update_async|({typeof(T).Name})", atomic, val, CooperativeRuntime.BitOr, CooperativeRuntime.AtomicOpKind.BitOr);
    }

    /// <summary>Reduces <paramref name="val"/> across <paramref name="group"/> and stores the total once into <paramref name="atomic"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The binary reduction operator.</param>
    /// <remarks>
    /// <para>Result: exact; stored once per group with relaxed memory ordering.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, Func<T, T, T> op)
        where T : unmanaged =>
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async({typeof(T).Name})", atomic, val, op);

    /// <summary>Reduces <paramref name="val"/> using <see cref="plus{T}"/> and stores the total once into <paramref name="atomic"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact for integers; left-to-right rounded order for floating point.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, plus<T> op)
        where T : unmanaged
    {
        _ = op;
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async+({typeof(T).Name})", atomic, val, CooperativeRuntime.Add);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="less{T}"/> and stores the total once into <paramref name="atomic"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, less<T> op)
        where T : unmanaged
    {
        _ = op;
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async<({typeof(T).Name})", atomic, val, CooperativeRuntime.Min);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="greater{T}"/> and stores the total once into <paramref name="atomic"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, greater<T> op)
        where T : unmanaged
    {
        _ = op;
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async>({typeof(T).Name})", atomic, val, CooperativeRuntime.Max);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="bit_and{T}"/> and stores the total once into <paramref name="atomic"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, bit_and<T> op)
        where T : unmanaged
    {
        _ = op;
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async&({typeof(T).Name})", atomic, val, CooperativeRuntime.BitAnd);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="bit_xor{T}"/> and stores the total once into <paramref name="atomic"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, bit_xor<T> op)
        where T : unmanaged
    {
        _ = op;
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async^({typeof(T).Name})", atomic, val, CooperativeRuntime.BitXor);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="bit_or{T}"/> and stores the total once into <paramref name="atomic"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, bit_or<T> op)
        where T : unmanaged
    {
        _ = op;
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async|({typeof(T).Name})", atomic, val, CooperativeRuntime.BitOr);
    }

    /// <summary>Reduces <paramref name="val"/> across <paramref name="group"/> and writes the total once to <paramref name="dst"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="dst">The destination location.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The binary reduction operator.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, ref T dst, T val, Func<T, T, T> op) =>
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async_ref({typeof(T).Name})", ref dst, val, op);

    /// <summary>Reduces <paramref name="val"/> using <see cref="plus{T}"/> and writes the total once to <paramref name="dst"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="dst">The destination location.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact for integers; left-to-right rounded order for floating point.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, ref T dst, T val, plus<T> op)
    {
        _ = op;
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async_ref+({typeof(T).Name})", ref dst, val, CooperativeRuntime.Add);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="less{T}"/> and writes the total once to <paramref name="dst"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="dst">The destination location.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, ref T dst, T val, less<T> op)
    {
        _ = op;
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async_ref<({typeof(T).Name})", ref dst, val, CooperativeRuntime.Min);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="greater{T}"/> and writes the total once to <paramref name="dst"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="dst">The destination location.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, ref T dst, T val, greater<T> op)
    {
        _ = op;
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async_ref>({typeof(T).Name})", ref dst, val, CooperativeRuntime.Max);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="bit_and{T}"/> and writes the total once to <paramref name="dst"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="dst">The destination location.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, ref T dst, T val, bit_and<T> op)
    {
        _ = op;
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async_ref&({typeof(T).Name})", ref dst, val, CooperativeRuntime.BitAnd);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="bit_xor{T}"/> and writes the total once to <paramref name="dst"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="dst">The destination location.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, ref T dst, T val, bit_xor<T> op)
    {
        _ = op;
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async_ref^({typeof(T).Name})", ref dst, val, CooperativeRuntime.BitXor);
    }

    /// <summary>Reduces <paramref name="val"/> using <see cref="bit_or{T}"/> and writes the total once to <paramref name="dst"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="dst">The destination location.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — reduce_store_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::reduce_store_async")]
    public static void reduce_store_async<TGroup, T>(TGroup group, ref T dst, T val, bit_or<T> op)
    {
        _ = op;
        CooperativeRuntime.ReduceStore(group, $"reduce_store_async_ref|({typeof(T).Name})", ref dst, val, CooperativeRuntime.BitOr);
    }

    /// <summary>Computes an inclusive prefix sum across <paramref name="group"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <remarks>
    /// <para>Result: exact for wrapping integer arithmetic; left-to-right rounded order for floating point.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan")]
    public static T inclusive_scan<TGroup, T>(TGroup group, T val) =>
        CooperativeRuntime.Scan(group, $"inclusive_scan+({typeof(T).Name})", val, CooperativeRuntime.Add, inclusive: true, CooperativeRuntime.Zero<T>());

    /// <summary>Computes an inclusive prefix scan across <paramref name="group"/> using <paramref name="op"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The binary scan operator.</param>
    /// <remarks>
    /// <para>Result: exact for wrapping integer arithmetic; left-to-right rounded order for floating point.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan")]
    public static T inclusive_scan<TGroup, T>(TGroup group, T val, Func<T, T, T> op) =>
        CooperativeRuntime.ScanLambda(group, $"inclusive_scan({typeof(T).Name})", val, op, inclusive: true);

    /// <summary>Computes an inclusive prefix scan across <paramref name="group"/> using <see cref="plus{T}"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact for wrapping integer arithmetic; left-to-right rounded order for floating point.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan")]
    public static T inclusive_scan<TGroup, T>(TGroup group, T val, plus<T> op)
    {
        _ = op;
        return CooperativeRuntime.Scan(group, $"inclusive_scan+({typeof(T).Name})", val, CooperativeRuntime.Add, inclusive: true, CooperativeRuntime.Zero<T>());
    }

    /// <summary>Computes an inclusive prefix scan across <paramref name="group"/> using <see cref="less{T}"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan")]
    public static T inclusive_scan<TGroup, T>(TGroup group, T val, less<T> op)
    {
        _ = op;
        return CooperativeRuntime.Scan(group, $"inclusive_scan<({typeof(T).Name})", val, CooperativeRuntime.Min, inclusive: true, CooperativeRuntime.MaxValue<T>());
    }

    /// <summary>Computes an inclusive prefix scan across <paramref name="group"/> using <see cref="greater{T}"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan")]
    public static T inclusive_scan<TGroup, T>(TGroup group, T val, greater<T> op)
    {
        _ = op;
        return CooperativeRuntime.Scan(group, $"inclusive_scan>({typeof(T).Name})", val, CooperativeRuntime.Max, inclusive: true, CooperativeRuntime.MinValue<T>());
    }

    /// <summary>Computes an inclusive prefix scan across <paramref name="group"/> using <see cref="bit_and{T}"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan")]
    public static T inclusive_scan<TGroup, T>(TGroup group, T val, bit_and<T> op)
    {
        _ = op;
        return CooperativeRuntime.Scan(group, $"inclusive_scan&({typeof(T).Name})", val, CooperativeRuntime.BitAnd, inclusive: true, CooperativeRuntime.AllOnes<T>());
    }

    /// <summary>Computes an inclusive prefix scan across <paramref name="group"/> using <see cref="bit_xor{T}"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan")]
    public static T inclusive_scan<TGroup, T>(TGroup group, T val, bit_xor<T> op)
    {
        _ = op;
        return CooperativeRuntime.Scan(group, $"inclusive_scan^({typeof(T).Name})", val, CooperativeRuntime.BitXor, inclusive: true, CooperativeRuntime.Zero<T>());
    }

    /// <summary>Computes an inclusive prefix scan across <paramref name="group"/> using <see cref="bit_or{T}"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan")]
    public static T inclusive_scan<TGroup, T>(TGroup group, T val, bit_or<T> op)
    {
        _ = op;
        return CooperativeRuntime.Scan(group, $"inclusive_scan|({typeof(T).Name})", val, CooperativeRuntime.BitOr, inclusive: true, CooperativeRuntime.Zero<T>());
    }

    /// <summary>Computes an exclusive prefix sum across <paramref name="group"/> (rank 0 returns 0).</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <remarks>
    /// <para>Result: exact for wrapping integer arithmetic; left-to-right rounded order for floating point.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan")]
    public static T exclusive_scan<TGroup, T>(TGroup group, T val) =>
        CooperativeRuntime.Scan(group, $"exclusive_scan+({typeof(T).Name})", val, CooperativeRuntime.Add, inclusive: false, CooperativeRuntime.Zero<T>());

    /// <summary>Computes an exclusive prefix scan across <paramref name="group"/> using <paramref name="op"/> (rank 0 returns <c>default</c>).</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The binary scan operator.</param>
    /// <remarks>
    /// <para>Result: exact for wrapping integer arithmetic; left-to-right rounded order for floating point; rank 0 returns <c>default(T)</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan")]
    public static T exclusive_scan<TGroup, T>(TGroup group, T val, Func<T, T, T> op) =>
        CooperativeRuntime.ScanLambda(group, $"exclusive_scan({typeof(T).Name})", val, op, inclusive: false);

    /// <summary>Computes an exclusive prefix scan across <paramref name="group"/> using <see cref="plus{T}"/> (rank 0 returns 0).</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact for wrapping integer arithmetic; left-to-right rounded order for floating point.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan")]
    public static T exclusive_scan<TGroup, T>(TGroup group, T val, plus<T> op)
    {
        _ = op;
        return CooperativeRuntime.Scan(group, $"exclusive_scan+({typeof(T).Name})", val, CooperativeRuntime.Add, inclusive: false, CooperativeRuntime.Zero<T>());
    }

    /// <summary>Computes an exclusive prefix scan across <paramref name="group"/> using <see cref="less{T}"/> (rank 0 returns max value).</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan")]
    public static T exclusive_scan<TGroup, T>(TGroup group, T val, less<T> op)
    {
        _ = op;
        return CooperativeRuntime.Scan(group, $"exclusive_scan<({typeof(T).Name})", val, CooperativeRuntime.Min, inclusive: false, CooperativeRuntime.MaxValue<T>());
    }

    /// <summary>Computes an exclusive prefix scan across <paramref name="group"/> using <see cref="greater{T}"/> (rank 0 returns min value).</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan")]
    public static T exclusive_scan<TGroup, T>(TGroup group, T val, greater<T> op)
    {
        _ = op;
        return CooperativeRuntime.Scan(group, $"exclusive_scan>({typeof(T).Name})", val, CooperativeRuntime.Max, inclusive: false, CooperativeRuntime.MinValue<T>());
    }

    /// <summary>Computes an exclusive prefix scan across <paramref name="group"/> using <see cref="bit_and{T}"/> (rank 0 returns all ones).</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan")]
    public static T exclusive_scan<TGroup, T>(TGroup group, T val, bit_and<T> op)
    {
        _ = op;
        return CooperativeRuntime.Scan(group, $"exclusive_scan&({typeof(T).Name})", val, CooperativeRuntime.BitAnd, inclusive: false, CooperativeRuntime.AllOnes<T>());
    }

    /// <summary>Computes an exclusive prefix scan across <paramref name="group"/> using <see cref="bit_xor{T}"/> (rank 0 returns 0).</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan")]
    public static T exclusive_scan<TGroup, T>(TGroup group, T val, bit_xor<T> op)
    {
        _ = op;
        return CooperativeRuntime.Scan(group, $"exclusive_scan^({typeof(T).Name})", val, CooperativeRuntime.BitXor, inclusive: false, CooperativeRuntime.Zero<T>());
    }

    /// <summary>Computes an exclusive prefix scan across <paramref name="group"/> using <see cref="bit_or{T}"/> (rank 0 returns 0).</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Scan".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan")]
    public static T exclusive_scan<TGroup, T>(TGroup group, T val, bit_or<T> op)
    {
        _ = op;
        return CooperativeRuntime.Scan(group, $"exclusive_scan|({typeof(T).Name})", val, CooperativeRuntime.BitOr, inclusive: false, CooperativeRuntime.Zero<T>());
    }

    /// <summary>Adds the group total once to <paramref name="atomic"/> (relaxed) and returns each member's inclusive sum plus the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <remarks>
    /// <para>Result: exact for integers.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — inclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan_update")]
    public static T inclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val)
        where T : unmanaged =>
        CooperativeRuntime.ScanUpdate(
            group, $"inclusive_scan_update+({typeof(T).Name})", atomic, val, CooperativeRuntime.Add, inclusive: true, CooperativeRuntime.Zero<T>(), CooperativeRuntime.AtomicOpKind.Add);

    /// <summary>Applies the group total once to <paramref name="atomic"/> (relaxed) and returns each member's inclusive scan combined with the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The binary scan operator.</param>
    /// <remarks>
    /// <para>Result: exact for integers.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — inclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan_update")]
    public static T inclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, Func<T, T, T> op)
        where T : unmanaged
    {
        ArgumentNullException.ThrowIfNull(op);
        return CooperativeRuntime.ScanUpdateLambda(
            group, $"inclusive_scan_update({typeof(T).Name})", atomic, val, op, inclusive: true);
    }

    /// <summary>Applies the group total using <see cref="plus{T}"/> once to <paramref name="atomic"/> and returns each member's inclusive scan plus the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact for integers.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — inclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan_update")]
    public static T inclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, plus<T> op)
        where T : unmanaged
    {
        _ = op;
        return CooperativeRuntime.ScanUpdate(
            group, $"inclusive_scan_update+({typeof(T).Name})", atomic, val, CooperativeRuntime.Add, inclusive: true, CooperativeRuntime.Zero<T>(), CooperativeRuntime.AtomicOpKind.Add);
    }

    /// <summary>Applies the group minimum once to <paramref name="atomic"/> and returns each member's inclusive scan combined with the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — inclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan_update")]
    public static T inclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, less<T> op)
        where T : unmanaged
    {
        _ = op;
        return CooperativeRuntime.ScanUpdate(
            group, $"inclusive_scan_update<({typeof(T).Name})", atomic, val, CooperativeRuntime.Min, inclusive: true, CooperativeRuntime.MaxValue<T>(), CooperativeRuntime.AtomicOpKind.Min);
    }

    /// <summary>Applies the group maximum once to <paramref name="atomic"/> and returns each member's inclusive scan combined with the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — inclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan_update")]
    public static T inclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, greater<T> op)
        where T : unmanaged
    {
        _ = op;
        return CooperativeRuntime.ScanUpdate(
            group, $"inclusive_scan_update>({typeof(T).Name})", atomic, val, CooperativeRuntime.Max, inclusive: true, CooperativeRuntime.MinValue<T>(), CooperativeRuntime.AtomicOpKind.Max);
    }

    /// <summary>Applies the group bitwise AND once to <paramref name="atomic"/> and returns each member's inclusive scan combined with the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — inclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan_update")]
    public static T inclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, bit_and<T> op)
        where T : unmanaged
    {
        _ = op;
        return CooperativeRuntime.ScanUpdate(
            group, $"inclusive_scan_update&({typeof(T).Name})", atomic, val, CooperativeRuntime.BitAnd, inclusive: true, CooperativeRuntime.AllOnes<T>(), CooperativeRuntime.AtomicOpKind.BitAnd);
    }

    /// <summary>Applies the group bitwise XOR once to <paramref name="atomic"/> and returns each member's inclusive scan combined with the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — inclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan_update")]
    public static T inclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, bit_xor<T> op)
        where T : unmanaged
    {
        _ = op;
        return CooperativeRuntime.ScanUpdate(
            group, $"inclusive_scan_update^({typeof(T).Name})", atomic, val, CooperativeRuntime.BitXor, inclusive: true, CooperativeRuntime.Zero<T>(), CooperativeRuntime.AtomicOpKind.BitXor);
    }

    /// <summary>Applies the group bitwise OR once to <paramref name="atomic"/> and returns each member's inclusive scan combined with the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — inclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::inclusive_scan_update")]
    public static T inclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, bit_or<T> op)
        where T : unmanaged
    {
        _ = op;
        return CooperativeRuntime.ScanUpdate(
            group, $"inclusive_scan_update|({typeof(T).Name})", atomic, val, CooperativeRuntime.BitOr, inclusive: true, CooperativeRuntime.Zero<T>(), CooperativeRuntime.AtomicOpKind.BitOr);
    }

    /// <summary>Adds the group total once to <paramref name="atomic"/> (relaxed) and returns each member's exclusive sum plus the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <remarks>
    /// <para>Result: exact for integers.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — exclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan_update")]
    public static T exclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val)
        where T : unmanaged =>
        CooperativeRuntime.ScanUpdate(
            group, $"exclusive_scan_update+({typeof(T).Name})", atomic, val, CooperativeRuntime.Add, inclusive: false, CooperativeRuntime.Zero<T>(), CooperativeRuntime.AtomicOpKind.Add);

    /// <summary>Applies the group total once to <paramref name="atomic"/> (relaxed) and returns each member's exclusive scan combined with the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The binary scan operator.</param>
    /// <remarks>
    /// <para>Result: exact for integers; rank 0 combines the prior value with <c>default(T)</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — exclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan_update")]
    public static T exclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, Func<T, T, T> op)
        where T : unmanaged
    {
        ArgumentNullException.ThrowIfNull(op);
        return CooperativeRuntime.ScanUpdateLambda(
            group, $"exclusive_scan_update({typeof(T).Name})", atomic, val, op, inclusive: false);
    }

    /// <summary>Applies the group total using <see cref="plus{T}"/> once to <paramref name="atomic"/> and returns each member's exclusive scan plus the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact for integers.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — exclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan_update")]
    public static T exclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, plus<T> op)
        where T : unmanaged
    {
        _ = op;
        return CooperativeRuntime.ScanUpdate(
            group, $"exclusive_scan_update+({typeof(T).Name})", atomic, val, CooperativeRuntime.Add, inclusive: false, CooperativeRuntime.Zero<T>(), CooperativeRuntime.AtomicOpKind.Add);
    }

    /// <summary>Applies the group minimum once to <paramref name="atomic"/> and returns each member's exclusive scan combined with the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — exclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan_update")]
    public static T exclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, less<T> op)
        where T : unmanaged
    {
        _ = op;
        return CooperativeRuntime.ScanUpdate(
            group, $"exclusive_scan_update<({typeof(T).Name})", atomic, val, CooperativeRuntime.Min, inclusive: false, CooperativeRuntime.MaxValue<T>(), CooperativeRuntime.AtomicOpKind.Min);
    }

    /// <summary>Applies the group maximum once to <paramref name="atomic"/> and returns each member's exclusive scan combined with the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — exclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan_update")]
    public static T exclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, greater<T> op)
        where T : unmanaged
    {
        _ = op;
        return CooperativeRuntime.ScanUpdate(
            group, $"exclusive_scan_update>({typeof(T).Name})", atomic, val, CooperativeRuntime.Max, inclusive: false, CooperativeRuntime.MinValue<T>(), CooperativeRuntime.AtomicOpKind.Max);
    }

    /// <summary>Applies the group bitwise AND once to <paramref name="atomic"/> and returns each member's exclusive scan combined with the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — exclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan_update")]
    public static T exclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, bit_and<T> op)
        where T : unmanaged
    {
        _ = op;
        return CooperativeRuntime.ScanUpdate(
            group, $"exclusive_scan_update&({typeof(T).Name})", atomic, val, CooperativeRuntime.BitAnd, inclusive: false, CooperativeRuntime.AllOnes<T>(), CooperativeRuntime.AtomicOpKind.BitAnd);
    }

    /// <summary>Applies the group bitwise XOR once to <paramref name="atomic"/> and returns each member's exclusive scan combined with the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — exclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan_update")]
    public static T exclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, bit_xor<T> op)
        where T : unmanaged
    {
        _ = op;
        return CooperativeRuntime.ScanUpdate(
            group, $"exclusive_scan_update^({typeof(T).Name})", atomic, val, CooperativeRuntime.BitXor, inclusive: false, CooperativeRuntime.Zero<T>(), CooperativeRuntime.AtomicOpKind.BitXor);
    }

    /// <summary>Applies the group bitwise OR once to <paramref name="atomic"/> and returns each member's exclusive scan combined with the prior value.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="atomic">The target atomic reference.</param>
    /// <param name="val">The calling member's value.</param>
    /// <param name="op">The operator tag.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — exclusive_scan_update".</para>
    /// </remarks>
    [CudaName("cooperative_groups::exclusive_scan_update")]
    public static T exclusive_scan_update<TGroup, T>(TGroup group, CudaAtomicRef<T> atomic, T val, bit_or<T> op)
        where T : unmanaged
    {
        _ = op;
        return CooperativeRuntime.ScanUpdate(
            group, $"exclusive_scan_update|({typeof(T).Name})", atomic, val, CooperativeRuntime.BitOr, inclusive: false, CooperativeRuntime.Zero<T>(), CooperativeRuntime.AtomicOpKind.BitOr);
    }

    /// <summary>Invokes <paramref name="fn"/> once on the lowest-ranked participating member of <paramref name="group"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="fn">The action to run once.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — invoke_one".</para>
    /// </remarks>
    [CudaName("cooperative_groups::invoke_one")]
    public static void invoke_one<TGroup>(TGroup group, Action fn)
    {
        ArgumentNullException.ThrowIfNull(fn);
        CooperativeRuntime.InvokeOne(group, fn);
    }

    /// <summary>Invokes <paramref name="fn"/> once on the lowest-ranked participating member and broadcasts its result to all members.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The return type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="fn">The function to run once.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — invoke_one_broadcast".</para>
    /// </remarks>
    [CudaName("cooperative_groups::invoke_one_broadcast")]
    public static T invoke_one_broadcast<TGroup, T>(TGroup group, Func<T> fn)
    {
        ArgumentNullException.ThrowIfNull(fn);
        return CooperativeRuntime.InvokeOneBroadcast(group, fn);
    }

    /// <summary>Collectively copies <paramref name="shapeBytes"/> bytes from <paramref name="src"/> to <paramref name="dst"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged element type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="dst">The destination span.</param>
    /// <param name="src">The source span.</param>
    /// <param name="shapeBytes">The byte count to copy.</param>
    /// <remarks>
    /// <para>Each distinct <c>(dst, src, count)</c> triple is copied once; overlapping spans throw <see cref="ArgumentException"/>.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — memcpy_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::memcpy_async")]
    public static void memcpy_async<TGroup, T>(TGroup group, Span<T> dst, ReadOnlySpan<T> src, nuint shapeBytes)
        where T : unmanaged =>
        CooperativeRuntime.CopyMemory(group, dst, src, shapeBytes, dstAlign: 1, dstAlignBytes: shapeBytes, srcAlign: 1, srcAlignBytes: shapeBytes);

    /// <summary>Collectively copies <c>min(dstElements, srcElements)</c> elements from <paramref name="src"/> to <paramref name="dst"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged element type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="dst">The destination span.</param>
    /// <param name="dstElements">The destination element count.</param>
    /// <param name="src">The source span.</param>
    /// <param name="srcElements">The source element count.</param>
    /// <remarks>
    /// <para>Each distinct <c>(dst, src, count)</c> triple is copied once; overlapping spans throw <see cref="ArgumentException"/>.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — memcpy_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::memcpy_async")]
    public static void memcpy_async<TGroup, T>(
        TGroup group,
        Span<T> dst,
        nuint dstElements,
        ReadOnlySpan<T> src,
        nuint srcElements)
        where T : unmanaged
    {
        var count = dstElements < srcElements ? dstElements : srcElements;
        var byteCount = checked(count * (nuint)Unsafe.SizeOf<T>());
        CooperativeRuntime.CopyMemory(group, dst, src, byteCount, dstAlign: 1, dstAlignBytes: byteCount, srcAlign: 1, srcAlignBytes: byteCount);
    }

    /// <summary>Collectively copies <paramref name="shape"/> bytes from <paramref name="src"/> to <paramref name="dst"/>, enforcing alignment.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged element type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="dst">The destination span.</param>
    /// <param name="src">The source span.</param>
    /// <param name="shape">The aligned byte count to copy.</param>
    /// <remarks>
    /// <para>Both pointers must be aligned to <see cref="aligned_size_t.align"/> and overlapping spans throw <see cref="ArgumentException"/>.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — memcpy_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::memcpy_async")]
    public static void memcpy_async<TGroup, T>(TGroup group, Span<T> dst, ReadOnlySpan<T> src, aligned_size_t shape)
        where T : unmanaged =>
        CooperativeRuntime.CopyMemory(group, dst, src, shape.ByteSize, shape.Alignment, shape.ByteSize, shape.Alignment, shape.ByteSize);

    /// <summary>Collectively copies <c>min(dstLayout.size, srcLayout.size)</c> bytes, enforcing each side's alignment.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <typeparam name="T">The unmanaged element type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="dst">The destination span.</param>
    /// <param name="dstLayout">The destination aligned size.</param>
    /// <param name="src">The source span.</param>
    /// <param name="srcLayout">The source aligned size.</param>
    /// <remarks>
    /// <para>Each pointer must satisfy its layout's alignment and overlapping spans throw <see cref="ArgumentException"/>.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — memcpy_async".</para>
    /// </remarks>
    [CudaName("cooperative_groups::memcpy_async")]
    public static void memcpy_async<TGroup, T>(
        TGroup group,
        Span<T> dst,
        aligned_size_t dstLayout,
        ReadOnlySpan<T> src,
        aligned_size_t srcLayout)
        where T : unmanaged
    {
        var byteCount = dstLayout.ByteSize < srcLayout.ByteSize ? dstLayout.ByteSize : srcLayout.ByteSize;
        CooperativeRuntime.CopyMemory(
            group, dst, src, byteCount, dstLayout.Alignment, dstLayout.ByteSize, srcLayout.Alignment, srcLayout.ByteSize);
    }

    /// <summary>Waits for all prior <see cref="memcpy_async{TGroup, T}(TGroup, Span{T}, ReadOnlySpan{T}, nuint)"/> operations in <paramref name="group"/> to complete.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — wait".</para>
    /// </remarks>
    [CudaName("cooperative_groups::wait")]
    public static void wait<TGroup>(TGroup group) =>
        CooperativeRuntime.Wait(group, "cooperative_groups::wait");

    /// <summary>Waits until at most <paramref name="numStages"/> prior <c>memcpy_async</c> stages remain in flight in <paramref name="group"/>.</summary>
    /// <typeparam name="TGroup">The cooperative group type.</typeparam>
    /// <param name="group">The cooperative group.</param>
    /// <param name="numStages">The number of trailing stages permitted to remain pending (must be non-negative).</param>
    /// <remarks>
    /// <para>On the processor, all prior copies are already completed when this group meeting finishes.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — wait_prior".</para>
    /// </remarks>
    [CudaName("cooperative_groups::wait_prior")]
    public static void wait_prior<TGroup>(TGroup group, [CudaTemplateArgument] int numStages)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(numStages);
        CooperativeRuntime.Wait(group, "cooperative_groups::wait_prior");
    }
}
