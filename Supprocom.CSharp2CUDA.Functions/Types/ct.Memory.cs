namespace Supprocom.CSharp2CUDA.Functions;

public static partial class ct
{
    /// <summary>Creates a tile pointer referring to the start of <paramref name="data"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5.</para>
    /// </remarks>
    [CudaName("&")]
    public static ptr<T> make_ptr<T>(Memory<T> data) => new(data, 0);

    /// <summary>Loads values from a tile of pointers (out-of-bounds lanes throw <see cref="ArgumentOutOfRangeException"/>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::load</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::load")]
    public static tile<T, S> load<T, S>(in tile<ptr<T>, S> addresses)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = addresses[i].ElementRef();
        }

        return new tile<T, S>(result);
    }

    /// <summary>Loads values from pointers where <paramref name="mask"/> is <see langword="true"/>, returning <paramref name="pad"/> otherwise.</summary>
    /// <remarks>
    /// <para>Result: exact (masked-off lanes never touch memory).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::load_masked</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::load_masked")]
    public static tile<T, S> load_masked<T, S>(in tile<ptr<T>, S> addresses, in tile<bool, S> mask, T pad)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = mask[i] ? addresses[i].ElementRef() : pad;
        }

        return new tile<T, S>(result);
    }

    /// <summary>Loads values from pointers where <paramref name="mask"/> is <see langword="true"/>, returning zero otherwise.</summary>
    /// <remarks>
    /// <para>Result: returns zero (<c>0</c>/<c>+0.0</c>) for masked-off lanes (unspecified in CUDA; invalid for <see cref="Fp8E8M0"/>).</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::load_masked</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::load_masked")]
    public static tile<T, S> load_masked<T, S>(in tile<ptr<T>, S> addresses, in tile<bool, S> mask)
        where S : struct, IShape =>
        load_masked(addresses, mask, TileArithmetic.Zero<T>());

    /// <summary>Stores values to a tile of pointers (out-of-bounds lanes throw <see cref="ArgumentOutOfRangeException"/>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::store</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::store")]
    public static void store<T, S>(in tile<ptr<T>, S> addresses, in tile<T, S> values)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        for (var i = 0; i < count; i++)
        {
            addresses[i].ElementRef() = values[i];
        }
    }

    /// <summary>Stores values to pointers only where <paramref name="mask"/> is <see langword="true"/>.</summary>
    /// <remarks>
    /// <para>Result: exact (masked-off lanes never touch memory).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::store_masked</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::store_masked")]
    public static void store_masked<T, S>(in tile<ptr<T>, S> addresses, in tile<T, S> values, in tile<bool, S> mask)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        for (var i = 0; i < count; i++)
        {
            if (mask[i])
            {
                addresses[i].ElementRef() = values[i];
            }
        }
    }

    /// <summary>Atomically loads elements from a tile of pointers.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_load</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::atomic_load")]
    public static tile<T, S> atomic_load<T, S>(
        in tile<ptr<T>, S> addresses,
        memory_order order = memory_order.relaxed,
        thread_scope scope = thread_scope.device)
        where S : struct, IShape
    {
        TileAtomics.ValidateLoadMode(order, scope);
        var count = TileShape.Count<S>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = TileAtomics.AtomicRead(addresses[i].Memory, addresses[i].ValidateOffset(nameof(addresses)), order);
        }

        return new tile<T, S>(result);
    }

    /// <summary>Atomically loads elements where <paramref name="mask"/> is <see langword="true"/>, returning <paramref name="pad"/> otherwise.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_load_masked</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::atomic_load_masked")]
    public static tile<T, S> atomic_load_masked<T, S>(
        in tile<ptr<T>, S> addresses,
        in tile<bool, S> mask,
        T pad)
        where S : struct, IShape =>
        atomic_load_masked(addresses, mask, pad, memory_order.relaxed, thread_scope.device);

    /// <summary>Atomically loads elements where <paramref name="mask"/> is <see langword="true"/>, returning <paramref name="pad"/> otherwise.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_load_masked</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::atomic_load_masked")]
    public static tile<T, S> atomic_load_masked<T, S>(
        in tile<ptr<T>, S> addresses,
        in tile<bool, S> mask,
        T pad,
        memory_order order,
        thread_scope scope)
        where S : struct, IShape
    {
        TileAtomics.ValidateLoadMode(order, scope);
        var count = TileShape.Count<S>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = mask[i]
                ? TileAtomics.AtomicRead(addresses[i].Memory, addresses[i].ValidateOffset(nameof(addresses)), order)
                : pad;
        }

        return new tile<T, S>(result);
    }

    /// <summary>Atomically loads elements where <paramref name="mask"/> is <see langword="true"/>, returning zero otherwise, with relaxed device ordering.</summary>
    /// <remarks>
    /// <para>Result: returns zero (<c>0</c>/<c>+0.0</c>) for masked-off lanes (unspecified in CUDA; invalid for <see cref="Fp8E8M0"/>).</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_load_masked</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::atomic_load_masked")]
    public static tile<T, S> atomic_load_masked<T, S>(
        in tile<ptr<T>, S> addresses,
        in tile<bool, S> mask)
        where S : struct, IShape =>
        atomic_load_masked(addresses, mask, TileArithmetic.Zero<T>(), memory_order.relaxed, thread_scope.device);

    /// <summary>Atomically loads elements where <paramref name="mask"/> is <see langword="true"/>, returning zero otherwise, with device scope.</summary>
    /// <remarks>
    /// <para>Result: returns zero (<c>0</c>/<c>+0.0</c>) for masked-off lanes (unspecified in CUDA; invalid for <see cref="Fp8E8M0"/>).</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_load_masked</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::atomic_load_masked")]
    public static tile<T, S> atomic_load_masked<T, S>(
        in tile<ptr<T>, S> addresses,
        in tile<bool, S> mask,
        memory_order order)
        where S : struct, IShape =>
        atomic_load_masked(addresses, mask, TileArithmetic.Zero<T>(), order, thread_scope.device);

    /// <summary>Atomically loads elements where <paramref name="mask"/> is <see langword="true"/>, returning zero otherwise.</summary>
    /// <remarks>
    /// <para>Result: returns zero (<c>0</c>/<c>+0.0</c>) for masked-off lanes (unspecified in CUDA; invalid for <see cref="Fp8E8M0"/>).</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_load_masked</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::atomic_load_masked")]
    public static tile<T, S> atomic_load_masked<T, S>(
        in tile<ptr<T>, S> addresses,
        in tile<bool, S> mask,
        memory_order order,
        thread_scope scope)
        where S : struct, IShape =>
        atomic_load_masked(addresses, mask, TileArithmetic.Zero<T>(), order, scope);

    /// <summary>Atomically stores elements to a tile of pointers.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_store</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::atomic_store")]
    public static void atomic_store<T, S>(
        in tile<ptr<T>, S> addresses,
        in tile<T, S> values,
        memory_order order = memory_order.relaxed,
        thread_scope scope = thread_scope.device)
        where S : struct, IShape
    {
        TileAtomics.ValidateStoreMode(order, scope);
        var count = TileShape.Count<S>();
        for (var i = 0; i < count; i++)
        {
            TileAtomics.AtomicWrite(addresses[i].Memory, addresses[i].ValidateOffset(nameof(addresses)), values[i], order);
        }
    }

    /// <summary>Atomically stores elements only where <paramref name="mask"/> is <see langword="true"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_store_masked</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::atomic_store_masked")]
    public static void atomic_store_masked<T, S>(
        in tile<ptr<T>, S> addresses,
        in tile<T, S> values,
        in tile<bool, S> mask,
        memory_order order = memory_order.relaxed,
        thread_scope scope = thread_scope.device)
        where S : struct, IShape
    {
        TileAtomics.ValidateStoreMode(order, scope);
        var count = TileShape.Count<S>();
        for (var i = 0; i < count; i++)
        {
            if (mask[i])
            {
                TileAtomics.AtomicWrite(addresses[i].Memory, addresses[i].ValidateOffset(nameof(addresses)), values[i], order);
            }
        }
    }
}
