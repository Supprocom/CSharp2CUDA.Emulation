namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Partitions a <see cref="tensor_span{T}"/> into contiguous non-overlapping tiles of shape <typeparamref name="TTile"/>.</summary>
/// <typeparam name="T">The element type.</typeparam>
/// <typeparam name="TTile">The compile-time tile shape.</typeparam>
/// <remarks>
/// <para>
/// Default padding is zero (<c>0</c>/<c>+0.0</c>); calling <c>load_masked</c> on <see cref="Fp8E8M0"/> without an
/// explicit padding value throws <see cref="InvalidOperationException"/>. Tiles wholly outside the tensor extents
/// throw <see cref="ArgumentOutOfRangeException"/> even in masked variants; unmasked operations also reject partially
/// out-of-bounds tiles.
/// </para>
/// <para>Result: exact (out-of-bounds unmasked and wholly out-of-bounds masked accesses are undefined in CUDA and throw here).</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>.</para>
/// </remarks>
[CudaName("cuda::tiles::partition_view")]
public readonly struct partition_view<T, TTile>
    where T : unmanaged
    where TTile : struct, IShape
{
    private readonly tensor_span<T> _span;
    private readonly ulong[] _chunkStrides;
    private readonly bool _hasPad;
    private readonly T _pad;

    /// <summary>Creates a partition view with default zero padding.</summary>
    public partition_view(tensor_span<T> span)
    {
        var dims = TileShape.Dims<TTile>();
        if (span.Extents.Rank != dims.Length)
        {
            throw new ArgumentException("tensor_span rank must match tile shape rank.", nameof(span));
        }

        _span = span;
        _chunkStrides = TileViewOps.PartitionStrides(dims);
        _hasPad = false;
        _pad = TileArithmetic.ZeroUnchecked<T>();
    }

    /// <summary>Creates a partition view with an explicit out-of-bounds padding value.</summary>
    public partition_view(tensor_span<T> span, T padding)
        : this(span)
    {
        _hasPad = true;
        _pad = padding;
    }

    /// <summary>Loads an in-bounds tile at tile coordinates <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that isn't wholly inside the extents throws <see cref="ArgumentOutOfRangeException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>load</c>.</para>
    /// </remarks>
    [CudaName("load")]
    public tile<T, TTile> load(params uint[] idx) =>
        TileViewOps.LoadChunk<T, TTile>(_span, _chunkStrides, idx, masked: false, _hasPad, _pad);

    /// <summary>Loads a tile at <paramref name="idx"/>, filling out-of-bounds lanes with the padding value (default zero).</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that starts outside the extents throws <see cref="ArgumentOutOfRangeException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>load_masked</c>.</para>
    /// </remarks>
    [CudaName("load_masked")]
    public tile<T, TTile> load_masked(params uint[] idx) =>
        TileViewOps.LoadChunk<T, TTile>(_span, _chunkStrides, idx, masked: true, _hasPad, _pad);

    /// <summary>Stores an in-bounds tile at tile coordinates <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that isn't wholly inside the extents throws <see cref="ArgumentOutOfRangeException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>store</c>.</para>
    /// </remarks>
    [CudaName("store")]
    public void store(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.StoreChunk(_span, _chunkStrides, value, idx, masked: false);

    /// <summary>Stores a tile at <paramref name="idx"/>, ignoring out-of-bounds lanes.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that starts outside the extents throws <see cref="ArgumentOutOfRangeException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>store_masked</c>.</para>
    /// </remarks>
    [CudaName("store_masked")]
    public void store_masked(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.StoreChunk(_span, _chunkStrides, value, idx, masked: true);

    /// <summary>Atomically loads an in-bounds tile. The thread scope is the default one, system.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that isn't wholly inside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or acquire.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_load</c>.</para>
    /// </remarks>
    [CudaName("atomic_load")]
    public tile<T, TTile> atomic_load(memory_order order, params uint[] idx) =>
        TileViewOps.AtomicLoadChunk<T, TTile>(_span, _chunkStrides, idx, false, _hasPad, _pad, order, thread_scope.system);

    /// <summary>Atomically loads an in-bounds tile.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that isn't wholly inside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or acquire.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_load</c>.</para>
    /// </remarks>
    [CudaName("atomic_load")]
    public tile<T, TTile> atomic_load(memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicLoadChunk<T, TTile>(_span, _chunkStrides, idx, false, _hasPad, _pad, order, scope);

    /// <summary>Atomically loads a tile, filling out-of-bounds lanes with padding. The thread scope is the default one, system.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that starts outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or acquire.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_load_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_load_masked")]
    public tile<T, TTile> atomic_load_masked(memory_order order, params uint[] idx) =>
        TileViewOps.AtomicLoadChunk<T, TTile>(_span, _chunkStrides, idx, true, _hasPad, _pad, order, thread_scope.system);

    /// <summary>Atomically loads a tile, filling out-of-bounds lanes with padding.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that starts outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or acquire.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_load_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_load_masked")]
    public tile<T, TTile> atomic_load_masked(memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicLoadChunk<T, TTile>(_span, _chunkStrides, idx, true, _hasPad, _pad, order, scope);

    /// <summary>Atomically stores an in-bounds tile. The thread scope is the default one, system.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that isn't wholly inside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or release.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_store</c>.</para>
    /// </remarks>
    [CudaName("atomic_store")]
    public void atomic_store(in tile<T, TTile> value, memory_order order, params uint[] idx) =>
        TileViewOps.AtomicStoreChunk(_span, _chunkStrides, value, idx, false, order, thread_scope.system);

    /// <summary>Atomically stores an in-bounds tile.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that isn't wholly inside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or release.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_store</c>.</para>
    /// </remarks>
    [CudaName("atomic_store")]
    public void atomic_store(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicStoreChunk(_span, _chunkStrides, value, idx, false, order, scope);

    /// <summary>Atomically stores in-bounds lanes of a tile. The thread scope is the default one, system.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that starts outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or release.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_store_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_store_masked")]
    public void atomic_store_masked(in tile<T, TTile> value, memory_order order, params uint[] idx) =>
        TileViewOps.AtomicStoreChunk(_span, _chunkStrides, value, idx, true, order, thread_scope.system);

    /// <summary>Atomically stores in-bounds lanes of a tile.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that starts outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or release.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_store_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_store_masked")]
    public void atomic_store_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicStoreChunk(_span, _chunkStrides, value, idx, true, order, scope);

    /// <summary>Atomically adds <paramref name="value"/> into the tile at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that isn't wholly inside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers, float, double, Half and BFloat16; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_add</c>.</para>
    /// </remarks>
    [CudaName("atomic_add")]
    public void atomic_add(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.Add);

    /// <summary>Atomically adds in-bounds lanes of <paramref name="value"/> into the tile at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that starts outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers, float, double, Half and BFloat16; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_add_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_add_masked")]
    public void atomic_add_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.Add);

    /// <summary>Atomically subtracts <paramref name="value"/> from the tile at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that isn't wholly inside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers, float, double, Half and BFloat16; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_sub</c>.</para>
    /// </remarks>
    [CudaName("atomic_sub")]
    public void atomic_sub(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.Sub);

    /// <summary>Atomically subtracts in-bounds lanes of <paramref name="value"/> from the tile at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that starts outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers, float, double, Half and BFloat16; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_sub_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_sub_masked")]
    public void atomic_sub_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.Sub);

    /// <summary>Atomically applies bitwise AND with <paramref name="value"/> at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that isn't wholly inside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_and</c>.</para>
    /// </remarks>
    [CudaName("atomic_and")]
    public void atomic_and(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.And);

    /// <summary>Atomically applies bitwise AND on in-bounds lanes at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that starts outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_and_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_and_masked")]
    public void atomic_and_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.And);

    /// <summary>Atomically applies bitwise OR with <paramref name="value"/> at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that isn't wholly inside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_or</c>.</para>
    /// </remarks>
    [CudaName("atomic_or")]
    public void atomic_or(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.Or);

    /// <summary>Atomically applies bitwise OR on in-bounds lanes at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that starts outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_or_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_or_masked")]
    public void atomic_or_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.Or);

    /// <summary>Atomically applies bitwise XOR with <paramref name="value"/> at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that isn't wholly inside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_xor</c>.</para>
    /// </remarks>
    [CudaName("atomic_xor")]
    public void atomic_xor(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.Xor);

    /// <summary>Atomically applies bitwise XOR on in-bounds lanes at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that starts outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_xor_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_xor_masked")]
    public void atomic_xor_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.Xor);

    /// <summary>Atomically stores the minimum with <paramref name="value"/> at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that isn't wholly inside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_min</c>.</para>
    /// </remarks>
    [CudaName("atomic_min")]
    public void atomic_min(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.Min);

    /// <summary>Atomically stores the minimum on in-bounds lanes at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that starts outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_min_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_min_masked")]
    public void atomic_min_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.Min);

    /// <summary>Atomically stores the maximum with <paramref name="value"/> at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that isn't wholly inside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_max</c>.</para>
    /// </remarks>
    [CudaName("atomic_max")]
    public void atomic_max(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.Max);

    /// <summary>Atomically stores the maximum on in-bounds lanes at <paramref name="idx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; a tile that starts outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed, <paramref name="scope"/> device or block. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partition_view</c>, <c>atomic_max_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_max_masked")]
    public void atomic_max_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.Max);
}
