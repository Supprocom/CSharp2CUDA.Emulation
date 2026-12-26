using System.Diagnostics.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cooperative_groups::thread_group</c>: a handle representing a thread block or a run-time tile partition.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Group".</para>
/// </remarks>
[CudaName("cooperative_groups::thread_group")]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "The implicit conversion mirrors CUDA's conversion from thread_block to thread_group.")]
public readonly record struct thread_group : ICooperativeGroup
{
    private readonly ThreadBlock? _block;
    private readonly int _startThread;
    private readonly uint _size;
    private readonly uint _rank;
    private readonly bool _isBlock;

    internal thread_group(ThreadBlock block, int startThread, uint size, uint rank, bool isBlock)
    {
        _block = block;
        _startThread = startThread;
        _size = size;
        _rank = rank;
        _isBlock = isBlock;
    }

    internal ThreadBlock Block => _block ?? throw new InvalidOperationException(
        "CUDA's built-in variables, barriers, warp calls and shared memory exist only inside CudaCalls.launch.");

    internal int StartThread => _startThread;

    internal CooperativeRuntime.GroupDescriptor Describe(CudaThread thread) =>
        _isBlock
            ? new CooperativeRuntime.GroupDescriptor(
                Block,
                thread,
                new GroupKey(GroupKind.Block, Block.LocalIndex, 0, 0, (uint)Block.ThreadCount),
                thread.Index,
                Block.ThreadCount)
            : new CooperativeRuntime.GroupDescriptor(
                Block,
                thread,
                new GroupKey(GroupKind.Tile, Block.LocalIndex, 0, _startThread, _size),
                (int)_rank,
                (int)_size);

    /// <summary>Implicitly converts a <see cref="thread_block"/> to a <see cref="thread_group"/>.</summary>
    /// <param name="block">The thread block group.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Group".</para>
    /// </remarks>
    [CudaName("thread_group")]
    public static implicit operator thread_group(thread_block block)
    {
        var inner = block.Block;
        return new thread_group(inner, 0, (uint)inner.ThreadCount, (uint)CudaThread.Current.Index, isBlock: true);
    }

    /// <summary>Waits until every unfinished member of this group has arrived.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Group".</para>
    /// </remarks>
    [CudaName("sync")]
    public void sync()
    {
        if (_isBlock)
        {
            new thread_block(Block).sync();
            return;
        }

        _ = CooperativeRuntime.Exchange(Describe(CudaThread.Current), "sync", 0);
    }

    /// <summary>Returns the number of threads in this group.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Group".</para>
    /// </remarks>
    [CudaName("num_threads")]
    public uint num_threads() => _size;

    /// <summary>Returns the calling thread's zero-based rank within this group.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Group".</para>
    /// </remarks>
    [CudaName("thread_rank")]
    public uint thread_rank() => _rank;

    int ICooperativeGroup.GroupSize => (int)size();

    void ICooperativeGroup.GroupSync() => sync();

    /// <summary>Returns the number of threads in this group (alias for <see cref="num_threads"/>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Group".</para>
    /// </remarks>
    [CudaName("size")]
    public uint size() => _size;
}
