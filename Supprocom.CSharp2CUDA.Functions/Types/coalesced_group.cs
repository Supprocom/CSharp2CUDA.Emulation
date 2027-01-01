namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cooperative_groups::coalesced_group</c>: a subgroup of lanes within a single warp.</summary>
/// <remarks>
/// <para>
/// Ballot and match masks are indexed by group rank (<c>0 .. num_threads() - 1</c>). For <c>coalesced_threads</c>,
/// <c>meta_group_size</c> is 1 and <c>meta_group_rank</c> is 0; for <c>labeled_partition</c> and
/// <c>binary_partition</c>, <c>meta_group_size</c> is the number of distinct labels and <c>meta_group_rank</c> is
/// the zero-based position of the caller's label in ascending order.
/// </para>
/// <para>Result: exact.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
/// </remarks>
[CudaName("cooperative_groups::coalesced_group")]
public readonly struct coalesced_group : ICooperativeGroup
{
    private readonly ThreadBlock? _block;
    private readonly int _warp;
    private readonly uint _laneMask;
    private readonly uint _rank;
    private readonly uint _size;
    private readonly uint _metaGroupSize;
    private readonly uint _metaGroupRank;

    internal coalesced_group(
        ThreadBlock block,
        int warp,
        uint laneMask,
        uint rank,
        uint size,
        uint metaGroupSize,
        uint metaGroupRank)
    {
        _block = block;
        _warp = warp;
        _laneMask = laneMask;
        _rank = rank;
        _size = size;
        _metaGroupSize = metaGroupSize;
        _metaGroupRank = metaGroupRank;
    }

    internal ThreadBlock Block => _block ?? throw new InvalidOperationException(
        "CUDA's built-in variables, barriers, warp calls and shared memory exist only inside CudaCalls.launch.");

    internal int Warp => _warp;

    internal uint LaneMask => _laneMask;

    internal uint Rank => _rank;

    internal uint GroupSize => _size;

    private CooperativeRuntime.GroupDescriptor Describe() =>
        new(
            Block,
            CudaThread.Current,
            new GroupKey(GroupKind.Coalesced, Block.LocalIndex, _warp, 0, _laneMask),
            (int)_rank,
            (int)_size);

    /// <summary>Waits until every unfinished member of this coalesced group has arrived.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
    /// </remarks>
    [CudaName("sync")]
    public void sync() => _ = CooperativeRuntime.Exchange(Describe(), "sync", 0);

    /// <summary>Returns the number of lanes in this group.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
    /// </remarks>
    [CudaName("num_threads")]
    public uint num_threads() => _size;

    /// <summary>Returns the calling lane's zero-based rank within this group.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
    /// </remarks>
    [CudaName("thread_rank")]
    public uint thread_rank() => _rank;

    /// <summary>Returns the number of sibling groups created alongside this group.</summary>
    /// <remarks>
    /// <para>Result: exact (1 for <c>coalesced_threads</c>; distinct label count for <c>labeled_partition</c>/<c>binary_partition</c>).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
    /// </remarks>
    [CudaName("meta_group_size")]
    public uint meta_group_size() => _metaGroupSize;

    /// <summary>Returns the zero-based rank of this group among its siblings.</summary>
    /// <remarks>
    /// <para>Result: exact (0 for <c>coalesced_threads</c>; ascending label index for <c>labeled_partition</c>/<c>binary_partition</c>).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
    /// </remarks>
    [CudaName("meta_group_rank")]
    public uint meta_group_rank() => _metaGroupRank;

    /// <summary>Returns the number of lanes in this group (alias for <see cref="num_threads"/>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
    /// </remarks>
    [CudaName("size")]
    public uint size() => _size;

    /// <summary>Returns the value held by member <paramref name="srcRank"/> modulo the group size.</summary>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="value">The calling member's value.</param>
    /// <param name="srcRank">The source rank within the group.</param>
    /// <remarks>
    /// <para>Result: exact bit-for-bit value transfer; all bits set if the source member already exited.</para>
    /// <para>Takes values of at most 32 bytes; larger ones throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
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
    /// <para>Result: exact bit-for-bit value transfer.</para>
    /// <para>Takes values of at most 32 bytes; larger ones throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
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
    /// <para>Result: exact bit-for-bit value transfer.</para>
    /// <para>Takes values of at most 32 bytes; larger ones throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
    /// </remarks>
    [CudaName("shfl_down")]
    public T shfl_down<T>(T value, int delta)
        where T : unmanaged =>
        CooperativeRuntime.ShuffleDelta(Describe(), value, delta, up: false);

    /// <summary>Returns 1 if <paramref name="predicate"/> is nonzero for any member of the group, else 0.</summary>
    /// <param name="predicate">The calling member's predicate.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
    /// </remarks>
    [CudaName("any")]
    public int any(int predicate) => CooperativeRuntime.VoteAny(Describe(), predicate);

    /// <summary>Returns 1 if <paramref name="predicate"/> is nonzero for every participating member of the group, else 0.</summary>
    /// <param name="predicate">The calling member's predicate.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
    /// </remarks>
    [CudaName("all")]
    public int all(int predicate) => CooperativeRuntime.VoteAll(Describe(), predicate);

    /// <summary>Returns a bitmask with bit <c>rank</c> set for each participating member with nonzero <paramref name="predicate"/>.</summary>
    /// <param name="predicate">The calling member's predicate.</param>
    /// <remarks>
    /// <para>Bits are indexed by rank within the group (not warp lane number).</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
    /// </remarks>
    [CudaName("ballot")]
    public uint ballot(int predicate) => CooperativeRuntime.VoteBallot(Describe(), predicate);

    /// <summary>Returns a bitmask of group ranks whose <paramref name="value"/> matches this member's value bit-for-bit.</summary>
    /// <typeparam name="T">The unmanaged value type.</typeparam>
    /// <param name="value">The calling member's value.</param>
    /// <remarks>
    /// <para>Result: exact bitwise comparison indexed by group rank.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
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
    /// <para>Result: exact bitwise comparison indexed by group rank.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Coalesced Groups".</para>
    /// </remarks>
    [CudaName("match_all")]
    public uint match_all<T>(T value, out int pred)
        where T : unmanaged =>
        CooperativeRuntime.MatchAll(Describe(), value, out pred);
}
