namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Views non-adjacent chunks of a <see cref="tensor_span{T}"/> along a designated gather-scatter dimension.</summary>
/// <typeparam name="T">The element type.</typeparam>
/// <typeparam name="TTile">The compile-time tile shape.</typeparam>
/// <remarks>
/// <para>
/// Along the gather-scatter axis (<c>dim</c>), operations accept a rank-1 index tile <c>g</c> of length equal to
/// <typeparamref name="TTile"/> along <c>dim</c>. Other axes take scalar starting positions <c>i_k</c> in ascending
/// axis order via <c>scalarIndices</c>. All <c>i_k</c> must satisfy <c>0 &lt;= i_k &lt; e_k</c> and all <c>g(j_d)</c>
/// must satisfy <c>0 &lt;= g(j_d)</c>; in masked operations, <c>g(j_d) &gt;= e_d</c> is allowed and yields padding on
/// load or is skipped on store. Reduction member atomics are not provided by <c>gather_scatter_view</c>.
/// </para>
/// <para>Result: exact (negative indices and out-of-bounds scalar coordinates throw <see cref="ArgumentOutOfRangeException"/>).</para>
/// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::gather_scatter_view</c>.</para>
/// </remarks>
[CudaName("cuda::tiles::gather_scatter_view")]
public readonly struct gather_scatter_view<T, TTile>
    where T : unmanaged
    where TTile : struct, IShape
{
    private readonly tensor_span<T> _span;
    private readonly int _dim;
    private readonly bool _hasPad;
    private readonly T _pad;

    /// <summary>Creates a gather-scatter view along axis <paramref name="dim"/> with default zero padding.</summary>
    public gather_scatter_view(tensor_span<T> span, int dim)
    {
        var dims = TileShape.Dims<TTile>();
        if (span.Extents.Rank != dims.Length)
        {
            throw new ArgumentException("tensor_span rank must match tile shape rank.", nameof(span));
        }

        TileShape.ValidateAxis(dim, dims.Length);
        _span = span;
        _dim = dim;
        _hasPad = false;
        _pad = TileArithmetic.ZeroUnchecked<T>();
    }

    /// <summary>Creates a gather-scatter view along axis <paramref name="dim"/> with explicit out-of-bounds padding.</summary>
    public gather_scatter_view(tensor_span<T> span, int dim, T padding)
        : this(span, dim)
    {
        _hasPad = true;
        _pad = padding;
    }

    /// <summary>Loads elements using gather indices along the view axis and scalar starts along all other axes.</summary>
    /// <remarks>
    /// <para>Result: exact; an index or element outside the extents throws <see cref="ArgumentOutOfRangeException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::gather_scatter_view</c>, <c>load</c>.</para>
    /// </remarks>
    [CudaName("load")]
    public tile<T, TTile> load<TG>(in tile<int, TG> gatherIndices, params int[] scalarIndices)
        where TG : struct, IShape =>
        LoadCore(gatherIndices, scalarIndices, masked: false, order: null, thread_scope.device);

    /// <summary>Loads elements with masking: <c>g(j) &gt;= e_dim</c> yields the padding value.</summary>
    /// <remarks>
    /// <para>Result: exact; an element past the extents gives the padding value; a negative index or a scalar index outside its extent throws <see cref="ArgumentOutOfRangeException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::gather_scatter_view</c>, <c>load_masked</c>.</para>
    /// </remarks>
    [CudaName("load_masked")]
    public tile<T, TTile> load_masked<TG>(in tile<int, TG> gatherIndices, params int[] scalarIndices)
        where TG : struct, IShape =>
        LoadCore(gatherIndices, scalarIndices, masked: true, order: null, thread_scope.device);

    /// <summary>Stores elements using scatter indices along the view axis and scalar starts along all other axes.</summary>
    /// <remarks>
    /// <para>Result: exact; an index or element outside the extents throws <see cref="ArgumentOutOfRangeException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::gather_scatter_view</c>, <c>store</c>.</para>
    /// </remarks>
    [CudaName("store")]
    public void store<TG>(in tile<T, TTile> value, in tile<int, TG> gatherIndices, params int[] scalarIndices)
        where TG : struct, IShape =>
        StoreCore(value, gatherIndices, scalarIndices, masked: false, order: null, thread_scope.device);

    /// <summary>Stores elements with masking: <c>g(j) &gt;= e_dim</c> is skipped.</summary>
    /// <remarks>
    /// <para>Result: exact; an element past the extents is skipped; a negative index or a scalar index outside its extent throws <see cref="ArgumentOutOfRangeException"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::gather_scatter_view</c>, <c>store_masked</c>.</para>
    /// </remarks>
    [CudaName("store_masked")]
    public void store_masked<TG>(in tile<T, TTile> value, in tile<int, TG> gatherIndices, params int[] scalarIndices)
        where TG : struct, IShape =>
        StoreCore(value, gatherIndices, scalarIndices, masked: true, order: null, thread_scope.device);

    /// <summary>Atomically loads elements. The thread scope is the default one, system.</summary>
    /// <remarks>
    /// <para>Result: exact; an index or element outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or acquire.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::gather_scatter_view</c>, <c>atomic_load</c>.</para>
    /// </remarks>
    [CudaName("atomic_load")]
    public tile<T, TTile> atomic_load<TG>(in tile<int, TG> gatherIndices, memory_order order, params int[] scalarIndices)
        where TG : struct, IShape =>
        LoadCore(gatherIndices, scalarIndices, masked: false, order, thread_scope.system);

    /// <summary>Atomically loads elements.</summary>
    /// <remarks>
    /// <para>Result: exact; an index or element outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or acquire.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::gather_scatter_view</c>, <c>atomic_load</c>.</para>
    /// </remarks>
    [CudaName("atomic_load")]
    public tile<T, TTile> atomic_load<TG>(in tile<int, TG> gatherIndices, memory_order order, thread_scope scope, params int[] scalarIndices)
        where TG : struct, IShape =>
        LoadCore(gatherIndices, scalarIndices, masked: false, order, scope);

    /// <summary>Atomically loads elements with masking. The thread scope is the default one, system.</summary>
    /// <remarks>
    /// <para>Result: exact; an element past the extents gives the padding value; a negative index or a scalar index outside its extent throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or acquire.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::gather_scatter_view</c>, <c>atomic_load_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_load_masked")]
    public tile<T, TTile> atomic_load_masked<TG>(in tile<int, TG> gatherIndices, memory_order order, params int[] scalarIndices)
        where TG : struct, IShape =>
        LoadCore(gatherIndices, scalarIndices, masked: true, order, thread_scope.system);

    /// <summary>Atomically loads elements with masking.</summary>
    /// <remarks>
    /// <para>Result: exact; an element past the extents gives the padding value; a negative index or a scalar index outside its extent throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or acquire.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::gather_scatter_view</c>, <c>atomic_load_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_load_masked")]
    public tile<T, TTile> atomic_load_masked<TG>(in tile<int, TG> gatherIndices, memory_order order, thread_scope scope, params int[] scalarIndices)
        where TG : struct, IShape =>
        LoadCore(gatherIndices, scalarIndices, masked: true, order, scope);

    /// <summary>Atomically stores elements. The thread scope is the default one, system.</summary>
    /// <remarks>
    /// <para>Result: exact; an index or element outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or release.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::gather_scatter_view</c>, <c>atomic_store</c>.</para>
    /// </remarks>
    [CudaName("atomic_store")]
    public void atomic_store<TG>(in tile<T, TTile> value, in tile<int, TG> gatherIndices, memory_order order, params int[] scalarIndices)
        where TG : struct, IShape =>
        StoreCore(value, gatherIndices, scalarIndices, masked: false, order, thread_scope.system);

    /// <summary>Atomically stores elements.</summary>
    /// <remarks>
    /// <para>Result: exact; an index or element outside the extents throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or release.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::gather_scatter_view</c>, <c>atomic_store</c>.</para>
    /// </remarks>
    [CudaName("atomic_store")]
    public void atomic_store<TG>(in tile<T, TTile> value, in tile<int, TG> gatherIndices, memory_order order, thread_scope scope, params int[] scalarIndices)
        where TG : struct, IShape =>
        StoreCore(value, gatherIndices, scalarIndices, masked: false, order, scope);

    /// <summary>Atomically stores elements with masking. The thread scope is the default one, system.</summary>
    /// <remarks>
    /// <para>Result: exact; an element past the extents is skipped; a negative index or a scalar index outside its extent throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or release.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::gather_scatter_view</c>, <c>atomic_store_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_store_masked")]
    public void atomic_store_masked<TG>(in tile<T, TTile> value, in tile<int, TG> gatherIndices, memory_order order, params int[] scalarIndices)
        where TG : struct, IShape =>
        StoreCore(value, gatherIndices, scalarIndices, masked: true, order, thread_scope.system);

    /// <summary>Atomically stores elements with masking.</summary>
    /// <remarks>
    /// <para>Result: exact; an element past the extents is skipped; a negative index or a scalar index outside its extent throws <see cref="ArgumentOutOfRangeException"/>. Each element is one atomic operation, the tile as a whole is not. <paramref name="order"/> is relaxed or release.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::gather_scatter_view</c>, <c>atomic_store_masked</c>.</para>
    /// </remarks>
    [CudaName("atomic_store_masked")]
    public void atomic_store_masked<TG>(in tile<T, TTile> value, in tile<int, TG> gatherIndices, memory_order order, thread_scope scope, params int[] scalarIndices)
        where TG : struct, IShape =>
        StoreCore(value, gatherIndices, scalarIndices, masked: true, order, scope);

    private tile<T, TTile> LoadCore<TG>(
        in tile<int, TG> gatherIndices,
        int[] scalarIndices,
        bool masked,
        memory_order? order,
        thread_scope scope)
        where TG : struct, IShape
    {
        if (order is { } mode)
        {
            TileAtomics.ValidateLoadMode(mode, scope);
        }

        var bases = ValidateIndices<TG>(TileShape.Dims<TTile>(), gatherIndices, scalarIndices);
        var padValue = TileViewOps.PadValue(masked, _hasPad, _pad);
        return TileViewOps.Load<T, TTile>(_span, Places(gatherIndices, bases, masked), padValue, order);
    }

    private void StoreCore<TG>(
        in tile<T, TTile> value,
        in tile<int, TG> gatherIndices,
        int[] scalarIndices,
        bool masked,
        memory_order? order,
        thread_scope scope)
        where TG : struct, IShape
    {
        if (order is { } mode)
        {
            TileAtomics.ValidateStoreMode(mode, scope);
        }

        var bases = ValidateIndices<TG>(TileShape.Dims<TTile>(), gatherIndices, scalarIndices);
        TileViewOps.Store(_span, Places(gatherIndices, bases, masked), value, order);
    }

    // The place in memory of every element of the tile; -1 where a masked coordinate lies outside the extents.
    private int[] Places<TG>(in tile<int, TG> gatherIndices, int[] bases, bool masked)
        where TG : struct, IShape
    {
        var dims = TileShape.Dims<TTile>();
        var extStrides = TileViewOps.ExtentStrides(_span.Extents);
        var places = new int[TileShape.Count<TTile>()];
        var local = new int[dims.Length];
        var dataLength = _span.Data.Length;
        for (var i = 0; i < places.Length; i++)
        {
            TileShape.Unravel(i, dims, local);
            places[i] = ResolveLinear(gatherIndices, bases, local, extStrides, dataLength, masked);
        }

        return places;
    }

    private int[] ValidateIndices<TG>(int[] dims, in tile<int, TG> gatherIndices, int[] scalarIndices)
        where TG : struct, IShape
    {
        var gDims = TileShape.Dims<TG>();
        if (gDims.Length != 1 || gDims[0] != dims[_dim])
        {
            throw new ArgumentException("Gather index tile must be rank-1 with length matching tile shape along dim.", nameof(gatherIndices));
        }

        if (scalarIndices.Length != dims.Length - 1)
        {
            throw new ArgumentException("Expected one scalar index for every axis other than dim.", nameof(scalarIndices));
        }

        var bases = new int[dims.Length];
        var s = 0;
        for (var k = 0; k < dims.Length; k++)
        {
            if (k == _dim)
            {
                continue;
            }

            var val = scalarIndices[s++];
            if (val < 0 || (uint)val >= _span.Extents[k])
            {
                throw new ArgumentOutOfRangeException(nameof(scalarIndices), val, $"Scalar index on axis {k} must be in 0..{_span.Extents[k] - 1}.");
            }

            bases[k] = val;
        }

        return bases;
    }

    private int ResolveLinear<TG>(
        in tile<int, TG> gatherIndices,
        int[] bases,
        int[] local,
        ulong[] extStrides,
        int dataLength,
        bool masked)
        where TG : struct, IShape
    {
        var acc = 0UL;
        for (var k = 0; k < bases.Length; k++)
        {
            long coord;
            if (k == _dim)
            {
                coord = gatherIndices[local[k]];
                if (coord < 0)
                {
                    throw new ArgumentOutOfRangeException(nameof(gatherIndices), coord, "Gather indices must be non-negative.");
                }
            }
            else
            {
                coord = (long)bases[k] + local[k];
            }

            if ((ulong)coord >= _span.Extents[k])
            {
                if (!masked)
                {
                    throw new ArgumentOutOfRangeException(nameof(gatherIndices), coord, $"Coordinate on axis {k} is outside extent {_span.Extents[k]}.");
                }

                return -1;
            }

            acc += (ulong)coord * extStrides[k];
        }

        if (acc >= (ulong)dataLength)
        {
            throw new ArgumentOutOfRangeException(nameof(gatherIndices), acc, "Computed element offset exceeds backing memory.");
        }

        return (int)acc;
    }
}
