using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cooperative_groups::grid_group</c>: all threads of the grid.</summary>
/// <remarks>
/// <para>
/// Rank, count, index, and cluster queries work under both <c>launch</c> and <c>cudaLaunchCooperativeKernel</c>.
/// <see cref="is_valid"/> is <see langword="true"/> only under <c>cudaLaunchCooperativeKernel</c>; calling
/// <see cref="sync"/>, <see cref="barrier_arrive"/>, or <see cref="barrier_wait"/> under <c>launch</c> throws
/// <see cref="InvalidOperationException"/>.
/// </para>
/// <para>Result: exact.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group" and "Thread Block Clusters".</para>
/// </remarks>
[CudaName("cooperative_groups::grid_group")]
public readonly struct grid_group
{
    private readonly ThreadBlock? _block;

    internal grid_group(ThreadBlock block)
    {
        _block = block;
    }

    internal ThreadBlock Block => _block ?? throw new InvalidOperationException(
        "CUDA's built-in variables, barriers, warp calls and shared memory exist only inside CudaCalls.launch.");

    private GroupMeetings Barrier => Block.Runtime.Grid("grid_group synchronization requires");

    /// <summary>Returns whether grid-wide synchronization is valid for this launch.</summary>
    /// <remarks>
    /// <para>Result: exact (<see langword="true"/> under <c>cudaLaunchCooperativeKernel</c>, <see langword="false"/> under <c>launch</c>).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("is_valid")]
    public bool is_valid() => Block.Runtime.IsCooperative;

    /// <summary>Waits until every unfinished thread of the cooperative grid has arrived at this barrier.</summary>
    /// <remarks>
    /// <para>Throws <see cref="InvalidOperationException"/> if the kernel was not launched via <c>cudaLaunchCooperativeKernel</c>.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("sync")]
    public void sync()
    {
        var block = Block;
        var thread = CudaThread.Current;
        var round = Barrier.Arrive(thread);
        Barrier.Wait(thread, round, thread.GlobalId, block.Runtime.WaveId, "grid_group.sync");
    }

    /// <summary>Records this thread's arrival at the grid barrier without blocking.</summary>
    /// <returns>An arrival token that must be passed once to <see cref="barrier_wait"/>.</returns>
    /// <remarks>
    /// <para>Throws <see cref="InvalidOperationException"/> outside a cooperative launch or if called twice without waiting.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("barrier_arrive")]
    public arrival_token barrier_arrive()
    {
        var block = Block;
        var thread = CudaThread.Current;
        var round = Barrier.Arrive(thread);
        return new arrival_token(round, thread.GlobalId, block.Runtime.WaveId);
    }

    /// <summary>Waits until every unfinished thread of the cooperative grid has arrived at least as often as <paramref name="token"/>.</summary>
    /// <param name="token">The arrival token returned by <see cref="barrier_arrive"/>.</param>
    /// <remarks>
    /// <para>Reusing a token or calling outside a cooperative launch throws <see cref="InvalidOperationException"/>.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("barrier_wait")]
    public void barrier_wait(arrival_token token) =>
        Barrier.Wait(CudaThread.Current, token.Round, token.OwnerId, token.WaveId, "grid_group.barrier_wait");

    /// <summary>Returns the calling thread's zero-based linear rank within the grid (x fastest).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("thread_rank")]
    public ulong thread_rank() =>
        (block_rank() * (ulong)Block.ThreadCount) + (ulong)CudaThread.Current.Index;

    /// <summary>Returns the calling block's zero-based linear rank within the grid (x fastest).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("block_rank")]
    public ulong block_rank()
    {
        var block = Block;
        var b = block.BlockIdx;
        var g = block.GridDim;
        return b.x + ((ulong)g.x * (b.y + ((ulong)g.y * b.z)));
    }

    /// <summary>Returns the calling block's cluster's zero-based linear rank within the grid (x fastest).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group" and "Thread Block Clusters".</para>
    /// </remarks>
    [CudaName("cluster_rank")]
    public ulong cluster_rank()
    {
        var ci = cluster_index();
        var dc = Block.Runtime.DimClusters;
        return ci.x + ((ulong)dc.x * (ci.y + ((ulong)dc.y * ci.z)));
    }

    /// <summary>Returns the total number of threads in the grid.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("num_threads")]
    public ulong num_threads() => num_blocks() * (ulong)Block.ThreadCount;

    /// <summary>Returns the total number of blocks in the grid.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("num_blocks")]
    public ulong num_blocks()
    {
        var g = Block.GridDim;
        return (ulong)g.x * g.y * g.z;
    }

    /// <summary>Returns the total number of clusters in the grid.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group" and "Thread Block Clusters".</para>
    /// </remarks>
    [CudaName("num_clusters")]
    public ulong num_clusters()
    {
        var dc = Block.Runtime.DimClusters;
        return (ulong)dc.x * dc.y * dc.z;
    }

    /// <summary>Returns the dimensions of the grid in blocks (<c>gridDim</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("dim_blocks")]
    public dim3 dim_blocks() => Block.GridDim;

    /// <summary>Returns the dimensions of the grid in clusters (<c>gridDim / clusterDim</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group" and "Thread Block Clusters".</para>
    /// </remarks>
    [CudaName("dim_clusters")]
    public dim3 dim_clusters() => Block.Runtime.DimClusters;

    /// <summary>Returns the 3D index of the calling block within the grid (<c>blockIdx</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("block_index")]
    public dim3 block_index() => new(Block.BlockIdx);

    /// <summary>Returns the 3D index of the calling block's cluster within the grid (<c>blockIdx / clusterDim</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group" and "Thread Block Clusters".</para>
    /// </remarks>
    [CudaName("cluster_index")]
    public dim3 cluster_index()
    {
        var block = Block;
        var b = block.BlockIdx;
        var c = block.Runtime.ClusterDim;
        return new dim3(b.x / c.x, b.y / c.y, b.z / c.z);
    }

    /// <summary>Returns the total number of threads in the grid (alias for <see cref="num_threads"/>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("size")]
    public ulong size() => num_threads();

    /// <summary>Returns the dimensions of the grid in blocks (<c>gridDim</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("group_dim")]
    public dim3 group_dim() => Block.GridDim;

    /// <summary>Token returned by <see cref="barrier_arrive"/> for a <see cref="grid_group"/> barrier.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Grid Group".</para>
    /// </remarks>
    [CudaName("cooperative_groups::grid_group::arrival_token")]
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct arrival_token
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
