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
public readonly struct partition_view<T, TTile> : IEquatable<partition_view<T, TTile>>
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
    [CudaName("load")]
    public tile<T, TTile> load(params uint[] idx) =>
        TileViewOps.LoadChunk<T, TTile>(_span, _chunkStrides, idx, masked: false, _hasPad, _pad);

    /// <summary>Loads a tile at <paramref name="idx"/>, filling out-of-bounds lanes with the padding value (default zero).</summary>
    [CudaName("load_masked")]
    public tile<T, TTile> load_masked(params uint[] idx) =>
        TileViewOps.LoadChunk<T, TTile>(_span, _chunkStrides, idx, masked: true, _hasPad, _pad);

    /// <summary>Stores an in-bounds tile at tile coordinates <paramref name="idx"/>.</summary>
    [CudaName("store")]
    public void store(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.StoreChunk(_span, _chunkStrides, value, idx, masked: false);

    /// <summary>Stores a tile at <paramref name="idx"/>, ignoring out-of-bounds lanes.</summary>
    [CudaName("store_masked")]
    public void store_masked(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.StoreChunk(_span, _chunkStrides, value, idx, masked: true);

    /// <summary>Atomically adds <paramref name="value"/> into the tile at <paramref name="idx"/> (relaxed, device scope).</summary>
    [CudaName("atomic_add")]
    public void atomic_add(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, memory_order.relaxed, thread_scope.device, TileViewOps.Op.Add);

    /// <summary>Atomically adds <paramref name="value"/> into the tile at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_add")]
    public void atomic_add(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.Add);

    /// <summary>Atomically adds in-bounds lanes of <paramref name="value"/> into the tile at <paramref name="idx"/>.</summary>
    [CudaName("atomic_add_masked")]
    public void atomic_add_masked(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, memory_order.relaxed, thread_scope.device, TileViewOps.Op.Add);

    /// <summary>Atomically adds in-bounds lanes of <paramref name="value"/> into the tile at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_add_masked")]
    public void atomic_add_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.Add);

    /// <summary>Atomically subtracts <paramref name="value"/> from the tile at <paramref name="idx"/> (relaxed, device scope).</summary>
    [CudaName("atomic_sub")]
    public void atomic_sub(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, memory_order.relaxed, thread_scope.device, TileViewOps.Op.Sub);

    /// <summary>Atomically subtracts <paramref name="value"/> from the tile at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_sub")]
    public void atomic_sub(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.Sub);

    /// <summary>Atomically subtracts in-bounds lanes of <paramref name="value"/> from the tile at <paramref name="idx"/>.</summary>
    [CudaName("atomic_sub_masked")]
    public void atomic_sub_masked(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, memory_order.relaxed, thread_scope.device, TileViewOps.Op.Sub);

    /// <summary>Atomically subtracts in-bounds lanes of <paramref name="value"/> from the tile at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_sub_masked")]
    public void atomic_sub_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.Sub);

    /// <summary>Atomically applies bitwise AND with <paramref name="value"/> at <paramref name="idx"/> (relaxed, device scope).</summary>
    [CudaName("atomic_and")]
    public void atomic_and(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, memory_order.relaxed, thread_scope.device, TileViewOps.Op.And);

    /// <summary>Atomically applies bitwise AND with <paramref name="value"/> at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_and")]
    public void atomic_and(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.And);

    /// <summary>Atomically applies bitwise AND on in-bounds lanes at <paramref name="idx"/>.</summary>
    [CudaName("atomic_and_masked")]
    public void atomic_and_masked(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, memory_order.relaxed, thread_scope.device, TileViewOps.Op.And);

    /// <summary>Atomically applies bitwise AND on in-bounds lanes at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_and_masked")]
    public void atomic_and_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.And);

    /// <summary>Atomically applies bitwise OR with <paramref name="value"/> at <paramref name="idx"/> (relaxed, device scope).</summary>
    [CudaName("atomic_or")]
    public void atomic_or(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, memory_order.relaxed, thread_scope.device, TileViewOps.Op.Or);

    /// <summary>Atomically applies bitwise OR with <paramref name="value"/> at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_or")]
    public void atomic_or(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.Or);

    /// <summary>Atomically applies bitwise OR on in-bounds lanes at <paramref name="idx"/>.</summary>
    [CudaName("atomic_or_masked")]
    public void atomic_or_masked(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, memory_order.relaxed, thread_scope.device, TileViewOps.Op.Or);

    /// <summary>Atomically applies bitwise OR on in-bounds lanes at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_or_masked")]
    public void atomic_or_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.Or);

    /// <summary>Atomically applies bitwise XOR with <paramref name="value"/> at <paramref name="idx"/> (relaxed, device scope).</summary>
    [CudaName("atomic_xor")]
    public void atomic_xor(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, memory_order.relaxed, thread_scope.device, TileViewOps.Op.Xor);

    /// <summary>Atomically applies bitwise XOR with <paramref name="value"/> at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_xor")]
    public void atomic_xor(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.Xor);

    /// <summary>Atomically applies bitwise XOR on in-bounds lanes at <paramref name="idx"/>.</summary>
    [CudaName("atomic_xor_masked")]
    public void atomic_xor_masked(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, memory_order.relaxed, thread_scope.device, TileViewOps.Op.Xor);

    /// <summary>Atomically applies bitwise XOR on in-bounds lanes at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_xor_masked")]
    public void atomic_xor_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.Xor);

    /// <summary>Atomically stores the minimum with <paramref name="value"/> at <paramref name="idx"/> (relaxed, device scope).</summary>
    [CudaName("atomic_min")]
    public void atomic_min(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, memory_order.relaxed, thread_scope.device, TileViewOps.Op.Min);

    /// <summary>Atomically stores the minimum with <paramref name="value"/> at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_min")]
    public void atomic_min(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.Min);

    /// <summary>Atomically stores the minimum on in-bounds lanes at <paramref name="idx"/>.</summary>
    [CudaName("atomic_min_masked")]
    public void atomic_min_masked(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, memory_order.relaxed, thread_scope.device, TileViewOps.Op.Min);

    /// <summary>Atomically stores the minimum on in-bounds lanes at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_min_masked")]
    public void atomic_min_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.Min);

    /// <summary>Atomically stores the maximum with <paramref name="value"/> at <paramref name="idx"/> (relaxed, device scope).</summary>
    [CudaName("atomic_max")]
    public void atomic_max(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, memory_order.relaxed, thread_scope.device, TileViewOps.Op.Max);

    /// <summary>Atomically stores the maximum with <paramref name="value"/> at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_max")]
    public void atomic_max(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, false, order, scope, TileViewOps.Op.Max);

    /// <summary>Atomically stores the maximum on in-bounds lanes at <paramref name="idx"/>.</summary>
    [CudaName("atomic_max_masked")]
    public void atomic_max_masked(in tile<T, TTile> value, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, memory_order.relaxed, thread_scope.device, TileViewOps.Op.Max);

    /// <summary>Atomically stores the maximum on in-bounds lanes at <paramref name="idx"/> with explicit order and scope.</summary>
    [CudaName("atomic_max_masked")]
    public void atomic_max_masked(in tile<T, TTile> value, memory_order order, thread_scope scope, params uint[] idx) =>
        TileViewOps.AtomicReduceChunk(_span, _chunkStrides, value, idx, true, order, scope, TileViewOps.Op.Max);

    /// <summary>Returns <see langword="true"/> if both views reference the same span and padding.</summary>
    public bool Equals(partition_view<T, TTile> other) =>
        _span.Equals(other._span)
        && _hasPad == other._hasPad
        && EqualityComparer<T>.Default.Equals(_pad, other._pad);

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is partition_view<T, TTile> other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode() => HashCode.Combine(_span, _hasPad, _pad);

    /// <summary>Tests two <see cref="partition_view{T, TTile}"/> values for equality.</summary>
    public static bool operator ==(partition_view<T, TTile> left, partition_view<T, TTile> right) => left.Equals(right);

    /// <summary>Tests two <see cref="partition_view{T, TTile}"/> values for inequality.</summary>
    public static bool operator !=(partition_view<T, TTile> left, partition_view<T, TTile> right) => !left.Equals(right);
}
