using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cooperative_groups::thread_block</c>: all threads of the calling thread block.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Group".</para>
/// </remarks>
[CudaName("cooperative_groups::thread_block")]
public readonly record struct thread_block : ICooperativeGroup
{
    private readonly ThreadBlock? _block;

    internal thread_block(ThreadBlock block)
    {
        _block = block;
    }

    internal ThreadBlock Block => _block ?? throw new InvalidOperationException(
        "CUDA's built-in variables, barriers, warp calls and shared memory exist only inside CudaCalls.launch.");

    /// <summary>Waits until every unfinished thread of the block has arrived at this barrier.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Group".</para>
    /// </remarks>
    [CudaName("sync")]
    public void sync()
    {
        var block = Block;
        var thread = CudaThread.Current;
        var round = block.ArriveBlock(thread);
        block.WaitBlock(thread, round, thread.GlobalId, block.Runtime.WaveId, "thread_block.sync");
    }

    /// <summary>Records this thread's arrival at the block barrier without blocking.</summary>
    /// <returns>An arrival token that must be passed once to <see cref="barrier_wait"/>.</returns>
    /// <remarks>
    /// <para>Calling <c>barrier_arrive</c> twice without an intervening <c>barrier_wait</c> throws <see cref="InvalidOperationException"/>.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Group".</para>
    /// </remarks>
    [CudaName("barrier_arrive")]
    public arrival_token barrier_arrive()
    {
        var block = Block;
        var thread = CudaThread.Current;
        var round = block.ArriveBlock(thread);
        return new arrival_token(round, thread.GlobalId, block.Runtime.WaveId);
    }

    /// <summary>Waits until every unfinished thread of the block has arrived at least as often as <paramref name="token"/>.</summary>
    /// <param name="token">The arrival token returned by <see cref="barrier_arrive"/>.</param>
    /// <remarks>
    /// <para>Reusing a token or passing an invalid token throws <see cref="InvalidOperationException"/>.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Group".</para>
    /// </remarks>
    [CudaName("barrier_wait")]
    public void barrier_wait(arrival_token token) =>
        Block.WaitBlock(CudaThread.Current, token.Round, token.OwnerId, token.WaveId, "thread_block.barrier_wait");

    /// <summary>Returns the calling thread's zero-based linear rank within the block.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Group".</para>
    /// </remarks>
    [CudaName("thread_rank")]
    public uint thread_rank()
    {
        _ = Block;
        return (uint)CudaThread.Current.Index;
    }

    /// <summary>Returns the 3D index of this block within the grid (<c>blockIdx</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Group".</para>
    /// </remarks>
    [CudaName("group_index")]
    public dim3 group_index() => new(Block.BlockIdx);

    /// <summary>Returns the 3D index of the calling thread within the block (<c>threadIdx</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Group".</para>
    /// </remarks>
    [CudaName("thread_index")]
    public dim3 thread_index()
    {
        _ = Block;
        return new dim3(CudaThread.Current.ThreadIdx);
    }

    /// <summary>Returns the dimensions of the block in threads (<c>blockDim</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Group".</para>
    /// </remarks>
    [CudaName("dim_threads")]
    public dim3 dim_threads() => Block.BlockDim;

    /// <summary>Returns the total number of threads in the block.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Group".</para>
    /// </remarks>
    [CudaName("num_threads")]
    public uint num_threads() => (uint)Block.ThreadCount;

    /// <summary>Returns the total number of threads in the block (alias for <see cref="num_threads"/>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Group".</para>
    /// </remarks>
    [CudaName("size")]
    public uint size() => (uint)Block.ThreadCount;

    /// <summary>Returns the dimensions of the block in threads (<c>blockDim</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Group".</para>
    /// </remarks>
    [CudaName("group_dim")]
    public dim3 group_dim() => Block.BlockDim;

    int ICooperativeGroup.GroupSize => (int)size();

    void ICooperativeGroup.GroupSync() => sync();

    /// <summary>Token returned by <see cref="barrier_arrive"/> for a <see cref="thread_block"/> barrier.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Group".</para>
    /// </remarks>
    [CudaName("cooperative_groups::thread_block::arrival_token")]
    [StructLayout(LayoutKind.Sequential)]
    public readonly record struct arrival_token
    {
        private readonly long _round;
        private readonly int _ownerId;
        private readonly int _waveId;

        internal arrival_token(long round, int ownerId, int waveId)
        {
            _round = round;
            _ownerId = ownerId;
            _waveId = waveId;
        }

        internal long Round => _round;

        internal int OwnerId => _ownerId;

        internal int WaveId => _waveId;
    }
}
