namespace Supprocom.CSharp2CUDA.Functions;

public static partial class ct
{
    /// <summary>Atomically adds <paramref name="value"/> at <paramref name="address"/> and returns the old value.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers, float, double, Half and BFloat16; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_add</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_add")]
    public static T atomic_add<T>(ptr<T> address, T value, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged =>
        Update(address, value, order, scope, TileViewOps.Op.Add);

    /// <summary>Atomically adds each lane of <paramref name="values"/> at its address and returns the old values.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers, float, double, Half and BFloat16; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_add</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_add")]
    public static tile<T, S> atomic_add<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, null, order, scope, TileViewOps.Op.Add);

    /// <summary>The same as atomic_add for the lanes where <paramref name="mask"/> is <see langword="true"/>.</summary>
    /// <remarks><para>Result: exact; masked-off lanes are not accessed and return zero (unspecified in CUDA).</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_add_masked</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_add_masked")]
    public static tile<T, S> atomic_add_masked<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, in tile<bool, S> mask, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, mask, order, scope, TileViewOps.Op.Add);

    /// <summary>Atomically subtracts <paramref name="value"/> at <paramref name="address"/> and returns the old value.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers, float, double, Half and BFloat16; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_sub</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_sub")]
    public static T atomic_sub<T>(ptr<T> address, T value, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged =>
        Update(address, value, order, scope, TileViewOps.Op.Sub);

    /// <summary>Atomically subtracts each lane of <paramref name="values"/> at its address and returns the old values.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers, float, double, Half and BFloat16; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_sub</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_sub")]
    public static tile<T, S> atomic_sub<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, null, order, scope, TileViewOps.Op.Sub);

    /// <summary>The same as atomic_sub for the lanes where <paramref name="mask"/> is <see langword="true"/>.</summary>
    /// <remarks><para>Result: exact; masked-off lanes are not accessed and return zero (unspecified in CUDA).</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_sub_masked</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_sub_masked")]
    public static tile<T, S> atomic_sub_masked<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, in tile<bool, S> mask, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, mask, order, scope, TileViewOps.Op.Sub);

    /// <summary>Atomically applies bitwise AND with <paramref name="value"/> at <paramref name="address"/> and returns the old value.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_and</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_and")]
    public static T atomic_and<T>(ptr<T> address, T value, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged =>
        Update(address, value, order, scope, TileViewOps.Op.And);

    /// <summary>Atomically applies bitwise AND with each lane of <paramref name="values"/> at its address and returns the old values.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_and</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_and")]
    public static tile<T, S> atomic_and<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, null, order, scope, TileViewOps.Op.And);

    /// <summary>The same as atomic_and for the lanes where <paramref name="mask"/> is <see langword="true"/>.</summary>
    /// <remarks><para>Result: exact; masked-off lanes are not accessed and return zero (unspecified in CUDA).</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_and_masked</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_and_masked")]
    public static tile<T, S> atomic_and_masked<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, in tile<bool, S> mask, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, mask, order, scope, TileViewOps.Op.And);

    /// <summary>Atomically applies bitwise OR with <paramref name="value"/> at <paramref name="address"/> and returns the old value.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_or</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_or")]
    public static T atomic_or<T>(ptr<T> address, T value, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged =>
        Update(address, value, order, scope, TileViewOps.Op.Or);

    /// <summary>Atomically applies bitwise OR with each lane of <paramref name="values"/> at its address and returns the old values.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_or</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_or")]
    public static tile<T, S> atomic_or<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, null, order, scope, TileViewOps.Op.Or);

    /// <summary>The same as atomic_or for the lanes where <paramref name="mask"/> is <see langword="true"/>.</summary>
    /// <remarks><para>Result: exact; masked-off lanes are not accessed and return zero (unspecified in CUDA).</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_or_masked</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_or_masked")]
    public static tile<T, S> atomic_or_masked<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, in tile<bool, S> mask, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, mask, order, scope, TileViewOps.Op.Or);

    /// <summary>Atomically applies bitwise XOR with <paramref name="value"/> at <paramref name="address"/> and returns the old value.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_xor</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_xor")]
    public static T atomic_xor<T>(ptr<T> address, T value, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged =>
        Update(address, value, order, scope, TileViewOps.Op.Xor);

    /// <summary>Atomically applies bitwise XOR with each lane of <paramref name="values"/> at its address and returns the old values.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_xor</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_xor")]
    public static tile<T, S> atomic_xor<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, null, order, scope, TileViewOps.Op.Xor);

    /// <summary>The same as atomic_xor for the lanes where <paramref name="mask"/> is <see langword="true"/>.</summary>
    /// <remarks><para>Result: exact; masked-off lanes are not accessed and return zero (unspecified in CUDA).</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_xor_masked</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_xor_masked")]
    public static tile<T, S> atomic_xor_masked<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, in tile<bool, S> mask, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, mask, order, scope, TileViewOps.Op.Xor);

    /// <summary>Atomically stores the maximum with <paramref name="value"/> at <paramref name="address"/> and returns the old value.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_max</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_max")]
    public static T atomic_max<T>(ptr<T> address, T value, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged =>
        Update(address, value, order, scope, TileViewOps.Op.Max);

    /// <summary>Atomically stores the maximum with each lane of <paramref name="values"/> at its address and returns the old values.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_max</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_max")]
    public static tile<T, S> atomic_max<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, null, order, scope, TileViewOps.Op.Max);

    /// <summary>The same as atomic_max for the lanes where <paramref name="mask"/> is <see langword="true"/>.</summary>
    /// <remarks><para>Result: exact; masked-off lanes are not accessed and return zero (unspecified in CUDA).</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_max_masked</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_max_masked")]
    public static tile<T, S> atomic_max_masked<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, in tile<bool, S> mask, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, mask, order, scope, TileViewOps.Op.Max);

    /// <summary>Atomically stores the minimum with <paramref name="value"/> at <paramref name="address"/> and returns the old value.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_min</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_min")]
    public static T atomic_min<T>(ptr<T> address, T value, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged =>
        Update(address, value, order, scope, TileViewOps.Op.Min);

    /// <summary>Atomically stores the minimum with each lane of <paramref name="values"/> at its address and returns the old values.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_min</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_min")]
    public static tile<T, S> atomic_min<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, null, order, scope, TileViewOps.Op.Min);

    /// <summary>The same as atomic_min for the lanes where <paramref name="mask"/> is <see langword="true"/>.</summary>
    /// <remarks><para>Result: exact; masked-off lanes are not accessed and return zero (unspecified in CUDA).</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_min_masked</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_min_masked")]
    public static tile<T, S> atomic_min_masked<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, in tile<bool, S> mask, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, mask, order, scope, TileViewOps.Op.Min);

    /// <summary>Atomically exchanges <paramref name="value"/> into <paramref name="address"/> and returns the old value.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers, float and double; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_xchg</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_xchg")]
    public static T atomic_xchg<T>(ptr<T> address, T value, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged =>
        Update(address, value, order, scope, TileViewOps.Op.Xchg);

    /// <summary>Atomically exchanges each lane of <paramref name="values"/> into its address and returns the old values.</summary>
    /// <remarks><para>Result: exact. Element types: 32 or 64 bit integers, float and double; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_xchg</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_xchg")]
    public static tile<T, S> atomic_xchg<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, null, order, scope, TileViewOps.Op.Xchg);

    /// <summary>The same as atomic_xchg for the lanes where <paramref name="mask"/> is <see langword="true"/>.</summary>
    /// <remarks><para>Result: exact; masked-off lanes are not accessed and return zero (unspecified in CUDA).</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_xchg_masked</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_xchg_masked")]
    public static tile<T, S> atomic_xchg_masked<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> values, in tile<bool, S> mask, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => Update(addresses, values, mask, order, scope, TileViewOps.Op.Xchg);

    /// <summary>Atomically stores <paramref name="value"/> at <paramref name="address"/> if it holds <paramref name="compare"/>, and returns the old value.</summary>
    /// <remarks><para>Result: exact; values are compared bit for bit. Element types: 32 or 64 bit integers, float and double; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_compare_exchange</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static T atomic_compare_exchange<T>(
        ptr<T> address, T compare, T value, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
    {
        TileAtomics.ValidateMode(order, scope);
        return TileAtomics.CompareExchange(ref address.ElementRef(), compare, value);
    }

    /// <summary>The same as the scalar form, per lane; returns the old values.</summary>
    /// <remarks><para>Result: exact; values are compared bit for bit. Element types: 32 or 64 bit integers, float and double; others throw <see cref="NotSupportedException"/>.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_compare_exchange</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static tile<T, S> atomic_compare_exchange<T, S>(
        in tile<ptr<T>, S> addresses, in tile<T, S> compare, in tile<T, S> values, memory_order order, thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => CompareExchange(addresses, compare, values, null, order, scope);

    /// <summary>The same as atomic_compare_exchange for the lanes where <paramref name="mask"/> is <see langword="true"/>; the other lanes return <paramref name="compare"/>.</summary>
    /// <remarks><para>Result: exact; masked-off lanes are not accessed.</para><para>Source: CUDA Tile C++ API Reference v13.5, Memory Operations, <c>cuda::tiles::atomic_compare_exchange_masked</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_compare_exchange_masked")]
    public static tile<T, S> atomic_compare_exchange_masked<T, S>(
        in tile<ptr<T>, S> addresses,
        in tile<T, S> compare,
        in tile<T, S> values,
        in tile<bool, S> mask,
        memory_order order,
        thread_scope scope = thread_scope.system)
        where T : unmanaged
        where S : struct, IShape => CompareExchange(addresses, compare, values, mask, order, scope);

    private static T Update<T>(ptr<T> address, T value, memory_order order, thread_scope scope, TileViewOps.Op op)
        where T : unmanaged
    {
        TileAtomics.ValidateMode(order, scope);
        return TileAtomics.Update(ref address.ElementRef(), value, op);
    }

    private static tile<T, S> Update<T, S>(
        in tile<ptr<T>, S> addresses,
        in tile<T, S> values,
        tile<bool, S>? mask,
        memory_order order,
        thread_scope scope,
        TileViewOps.Op op)
        where T : unmanaged
        where S : struct, IShape
    {
        var result = new T[TileShape.Count<S>()];
        for (var i = 0; i < result.Length; i++)
        {
            if (mask is not { } lanes || lanes[i])
            {
                result[i] = Update(addresses[i], values[i], order, scope, op);
            }
        }

        return new tile<T, S>(result);
    }

    private static tile<T, S> CompareExchange<T, S>(
        in tile<ptr<T>, S> addresses,
        in tile<T, S> compare,
        in tile<T, S> values,
        tile<bool, S>? mask,
        memory_order order,
        thread_scope scope)
        where T : unmanaged
        where S : struct, IShape
    {
        var result = new T[TileShape.Count<S>()];
        for (var i = 0; i < result.Length; i++)
        {
            result[i] = mask is not { } lanes || lanes[i]
                ? atomic_compare_exchange(addresses[i], compare[i], values[i], order, scope)
                : compare[i];
        }

        return new tile<T, S>(result);
    }
}
