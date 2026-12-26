using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cooperative_groups::cluster_group</c>: all threads of the calling thread block cluster.</summary>
/// <remarks>
/// <para>A launch without a cluster size behaves as a cluster of (1, 1, 1).</para>
/// <para>Result: exact.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group" and "Thread Block Clusters".</para>
/// </remarks>
[CudaName("cooperative_groups::cluster_group")]
public readonly record struct cluster_group
{
    private readonly ThreadBlock? _block;

    internal cluster_group(ThreadBlock block)
    {
        _block = block;
    }

    internal ThreadBlock Block => _block ?? throw new InvalidOperationException(
        "CUDA's built-in variables, barriers, warp calls and shared memory exist only inside CudaCalls.launch.");

    /// <summary>Waits until every unfinished thread of the cluster has arrived at this barrier.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("sync")]
    public void sync()
    {
        var block = Block;
        var thread = CudaThread.Current;
        var round = block.ClusterState.Arrive(thread);
        block.ClusterState.Wait(thread, round, thread.GlobalId, block.Runtime.WaveId, "cluster_group.sync");
    }

    /// <summary>Records this thread's arrival at the cluster barrier without blocking.</summary>
    /// <returns>An arrival token that must be passed once to <see cref="barrier_wait"/>.</returns>
    /// <remarks>
    /// <para>Calling <c>barrier_arrive</c> twice without waiting throws <see cref="InvalidOperationException"/>.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("barrier_arrive")]
    public arrival_token barrier_arrive()
    {
        var block = Block;
        var thread = CudaThread.Current;
        var round = block.ClusterState.Arrive(thread);
        return new arrival_token(round, thread.GlobalId, block.Runtime.WaveId);
    }

    /// <summary>Waits until every unfinished thread of the cluster has arrived at least as often as <paramref name="t"/>.</summary>
    /// <param name="t">The arrival token returned by <see cref="barrier_arrive"/>.</param>
    /// <remarks>
    /// <para>Reusing a token or passing an invalid token throws <see cref="InvalidOperationException"/>.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("barrier_wait")]
    public void barrier_wait(arrival_token t) =>
        Block.ClusterState.Wait(CudaThread.Current, t.Round, t.OwnerId, t.WaveId, "cluster_group.barrier_wait");

    /// <summary>Returns the calling thread's zero-based linear rank within the cluster (x fastest).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("thread_rank")]
    public uint thread_rank()
    {
        var block = Block;
        return (block_rank() * (uint)block.ThreadCount) + (uint)CudaThread.Current.Index;
    }

    /// <summary>Returns the calling block's zero-based linear rank within the cluster (x fastest).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("block_rank")]
    public uint block_rank() => (uint)Block.BlockRankInCluster;

    /// <summary>Returns the total number of threads in the cluster.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("num_threads")]
    public uint num_threads() => num_blocks() * (uint)Block.ThreadCount;

    /// <summary>Returns the total number of blocks in the cluster.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("num_blocks")]
    public uint num_blocks()
    {
        var c = Block.Runtime.ClusterDim;
        return c.x * c.y * c.z;
    }

    /// <summary>Returns the total number of threads in the cluster (alias for <see cref="num_threads"/>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("size")]
    public uint size() => num_threads();

    /// <summary>Returns the dimensions of the cluster in threads (<c>blockDim * clusterDim</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("dim_threads")]
    public dim3 dim_threads()
    {
        var block = Block;
        var b = block.BlockDim;
        var c = block.Runtime.ClusterDim;
        return new dim3(b.x * c.x, b.y * c.y, b.z * c.z);
    }

    /// <summary>Returns the dimensions of the cluster in blocks.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("dim_blocks")]
    public dim3 dim_blocks() => Block.Runtime.ClusterDim;

    /// <summary>Returns the 3D index of the calling block within the cluster (<c>blockIdx % clusterDim</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("block_index")]
    public dim3 block_index() => new(Block.ClusterOffset);

    /// <summary>Returns the rank of the block in the cluster whose shared memory holds <paramref name="addr"/>.</summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="addr">A location in the cluster's shared memory.</param>
    /// <remarks>
    /// <para>Throws <see cref="ArgumentException"/> if <paramref name="addr"/> is outside the cluster's shared memory (CUDA leaves that undefined).</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("query_shared_rank")]
    public unsafe uint query_shared_rank<T>(ref readonly T addr)
        where T : unmanaged
    {
        var block = Block;
        block.ThrowIfStopped();
        var pointer = (nint)Unsafe.AsPointer(ref Unsafe.AsRef(in addr));
        var blocks = block.ClusterBlocks;
        for (var i = 0; i < blocks.Length; i++)
        {
            if (blocks[i].Shared.Contains(pointer))
            {
                return (uint)i;
            }
        }

        throw new ArgumentException("The address is not in the cluster's shared memory.", nameof(addr));
    }

    /// <summary>Maps a shared-memory location in this block to the matching variable and offset in block <paramref name="rank"/>.</summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="addr">A location in this block's shared memory.</param>
    /// <param name="rank">The target block rank within <c>[0, num_blocks())</c>.</param>
    /// <remarks>
    /// <para>Result: exact; returns a direct reference to the target block's pinned shared memory, creating it if not yet requested there.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("map_shared_rank")]
    public unsafe ref T map_shared_rank<T>(ref T addr, int rank)
        where T : unmanaged
    {
        var block = Block;
        block.ThrowIfStopped();
        ArgumentOutOfRangeException.ThrowIfNegative(rank);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(rank, block.ClusterBlocks.Length);

        var pointer = (nint)Unsafe.AsPointer(ref addr);
        if (!block.Shared.TryLocate(pointer, out var variable, out var byteOffset))
        {
            throw new ArgumentException("The address is not in this block's shared memory.", nameof(addr));
        }

        var targetStart = variable.EnsureIn(block.ClusterBlocks[rank].Shared);
        return ref Unsafe.AsRef<T>((void*)(targetStart + byteOffset));
    }

    /// <summary>Maps a shared-memory span in this block to the matching variable and offset in block <paramref name="rank"/>.</summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="addr">A span within this block's shared memory.</param>
    /// <param name="rank">The target block rank within <c>[0, num_blocks())</c>.</param>
    /// <remarks>
    /// <para>Result: exact; returns a span over the target block's pinned shared memory, creating it if not yet requested there.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("map_shared_rank")]
    public unsafe Span<T> map_shared_rank<T>(Span<T> addr, int rank)
        where T : unmanaged
    {
        var block = Block;
        block.ThrowIfStopped();
        ArgumentOutOfRangeException.ThrowIfNegative(rank);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(rank, block.ClusterBlocks.Length);

        if (addr.IsEmpty)
        {
            throw new ArgumentException("The address is not in this block's shared memory.", nameof(addr));
        }

        var pointer = (nint)Unsafe.AsPointer(ref MemoryMarshal.GetReference(addr));
        if (!block.Shared.TryLocate(pointer, out var variable, out var byteOffset))
        {
            throw new ArgumentException("The address is not in this block's shared memory.", nameof(addr));
        }

        var spanBytes = checked((long)addr.Length * Unsafe.SizeOf<T>());
        if (byteOffset + spanBytes > variable.ByteLength)
        {
            throw new ArgumentException("The address range extends outside this block's shared memory.", nameof(addr));
        }

        var targetStart = variable.EnsureIn(block.ClusterBlocks[rank].Shared);
        return new Span<T>((void*)(targetStart + byteOffset), addr.Length);
    }

    /// <summary>Token returned by <see cref="barrier_arrive"/> for a <see cref="cluster_group"/> barrier.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("cooperative_groups::cluster_group::arrival_token")]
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
