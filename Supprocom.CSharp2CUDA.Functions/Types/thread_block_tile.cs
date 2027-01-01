namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cooperative_groups::thread_block_tile</c>: a power-of-two partition of a block or larger tile.</summary>
/// <remarks>
/// <para>Tiles larger than 32 threads support <see cref="sync"/>, <see cref="shfl{T}"/> (with uniform source rank), <see cref="any"/>, <see cref="all"/>, and rank/size queries.</para>
/// <para>Result: exact.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
/// </remarks>
[CudaName("cooperative_groups::thread_block_tile")]
public readonly struct thread_block_tile : ICooperativeGroup
{
    private readonly ThreadBlock? _block;
    private readonly int _startThread;
    private readonly uint _size;
    private readonly uint _rank;
    private readonly uint _metaGroupSize;
    private readonly uint _metaGroupRank;

    internal thread_block_tile(
        ThreadBlock block,
        int startThread,
        uint size,
        uint rank,
        uint metaGroupSize,
        uint metaGroupRank)
    {
        _block = block;
        _startThread = startThread;
        _size = size;
        _rank = rank;
        _metaGroupSize = metaGroupSize;
        _metaGroupRank = metaGroupRank;
    }

    internal ThreadBlock Block => _block ?? throw new InvalidOperationException(
        "CUDA's built-in variables, barriers, warp calls and shared memory exist only inside CudaCalls.launch.");

    internal int StartThread => _startThread;

    internal uint TileSize => _size;

    internal uint Rank => _rank;

    private CooperativeRuntime.GroupDescriptor Describe() =>
        new(
            Block,
            CudaThread.Current,
            new GroupKey(GroupKind.Tile, Block.LocalIndex, 0, _startThread, _size),
            (int)_rank,
            (int)_size);

    /// <summary>Waits until every unfinished member of this tile has arrived.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("sync")]
    public void sync() => _ = CooperativeRuntime.Exchange(Describe(), "sync", 0);

    /// <summary>Returns the number of threads in this tile.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("num_threads")]
    public uint num_threads() => _size;

    /// <summary>Returns the calling thread's zero-based rank within this tile.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("thread_rank")]
    public uint thread_rank() => _rank;

    /// <summary>Returns the number of tiles created from the parent group.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("meta_group_size")]
    public uint meta_group_size() => _metaGroupSize;

    /// <summary>Returns the zero-based rank of this tile within its parent group.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("meta_group_rank")]
    public uint meta_group_rank() => _metaGroupRank;

    /// <summary>Returns the number of threads in this tile (alias for <see cref="num_threads"/>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("size")]
    public uint size() => _size;

    /// <summary>Returns the value held by member <paramref name="srcRank"/> modulo the tile size.</summary>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="value">The calling member's value.</param>
    /// <param name="srcRank">The source rank within the tile.</param>
    /// <remarks>
    /// <para>For tiles larger than 32 threads, all members must pass the same <paramref name="srcRank"/>, otherwise <see cref="InvalidOperationException"/> is thrown.</para>
    /// <para>Result: exact bit-for-bit value transfer; all bits set if the source member already exited.</para>
    /// <para>Takes values of at most 32 bytes, or 8 in a tile of more than 32 threads; larger ones throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("shfl")]
    public T shfl<T>(T value, uint srcRank)
        where T : unmanaged =>
        CooperativeRuntime.ShuffleIndex(Describe(), value, srcRank);

    /// <summary>Returns the value held by the member <paramref name="delta"/> ranks below, or <paramref name="value"/> if out of range.</summary>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="value">The calling member's value.</param>
    /// <param name="delta">The rank offset downward.</param>
    /// <remarks>
    /// <para>Result: exact bit-for-bit value transfer; supported for tile sizes up to 32.</para>
    /// <para>Takes values of at most 32 bytes; larger ones throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("shfl_up")]
    public T shfl_up<T>(T value, int delta)
        where T : unmanaged =>
        CooperativeRuntime.ShuffleDelta(Describe(), value, delta, up: true);

    /// <summary>Returns the value held by the member <paramref name="delta"/> ranks above, or <paramref name="value"/> if out of range.</summary>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="value">The calling member's value.</param>
    /// <param name="delta">The rank offset upward.</param>
    /// <remarks>
    /// <para>Result: exact bit-for-bit value transfer; supported for tile sizes up to 32.</para>
    /// <para>Takes values of at most 32 bytes; larger ones throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("shfl_down")]
    public T shfl_down<T>(T value, int delta)
        where T : unmanaged =>
        CooperativeRuntime.ShuffleDelta(Describe(), value, delta, up: false);

    /// <summary>Returns the value held by the member whose rank is this member's rank XOR <paramref name="laneMask"/>.</summary>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="value">The calling member's value.</param>
    /// <param name="laneMask">The rank XOR mask.</param>
    /// <remarks>
    /// <para>Result: exact bit-for-bit value transfer; supported for tile sizes up to 32.</para>
    /// <para>Takes values of at most 32 bytes; larger ones throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("shfl_xor")]
    public T shfl_xor<T>(T value, int laneMask)
        where T : unmanaged =>
        CooperativeRuntime.ShuffleXor(Describe(), value, laneMask);

    /// <summary>Returns 1 if <paramref name="predicate"/> is nonzero for any member of the tile, else 0.</summary>
    /// <param name="predicate">The calling member's predicate.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("any")]
    public int any(int predicate) => CooperativeRuntime.VoteAny(Describe(), predicate);

    /// <summary>Returns 1 if <paramref name="predicate"/> is nonzero for every participating member of the tile, else 0.</summary>
    /// <param name="predicate">The calling member's predicate.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("all")]
    public int all(int predicate) => CooperativeRuntime.VoteAll(Describe(), predicate);

    /// <summary>Returns a bitmask with bit <c>rank</c> set for each participating member with nonzero <paramref name="predicate"/>.</summary>
    /// <param name="predicate">The calling member's predicate.</param>
    /// <remarks>
    /// <para>Result: exact; supported for tile sizes up to 32.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("ballot")]
    public uint ballot(int predicate) => CooperativeRuntime.VoteBallot(Describe(), predicate);

    /// <summary>Returns a bitmask of tile ranks whose <paramref name="value"/> matches this member's value bit-for-bit.</summary>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="value">The calling member's value.</param>
    /// <remarks>
    /// <para>Result: exact bitwise comparison; supported for tile sizes up to 32.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("match_any")]
    public uint match_any<T>(T value)
        where T : unmanaged =>
        CooperativeRuntime.MatchAny(Describe(), value);

    int ICooperativeGroup.GroupSize => (int)size();

    void ICooperativeGroup.GroupSync() => sync();

    /// <summary>Sets <paramref name="pred"/> to 1 and returns the rank mask if all participating members hold identical bits, else 0.</summary>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="value">The calling member's value.</param>
    /// <param name="pred">Set to 1 if all members match, else 0.</param>
    /// <remarks>
    /// <para>Result: exact bitwise comparison; supported for tile sizes up to 32.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
    /// </remarks>
    [CudaName("match_all")]
    public uint match_all<T>(T value, out int pred)
        where T : unmanaged =>
        CooperativeRuntime.MatchAll(Describe(), value, out pred);
}
