using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::atomic_ref</c>: performs atomic operations on an existing object.</summary>
/// <remarks>
/// Result: exact.
/// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref</c>; CUDA C++ Programming Guide, 5.4.5.2.
/// Supports 1-, 2-, 4-, 8-, and 16-byte unmanaged types; individual operations enforce the CUDA width or type set.
/// </remarks>
[CudaName("cuda::atomic_ref")]
public readonly ref struct CudaAtomicRef<T>
    where T : unmanaged
{
    private const ushort BFloat16SignBit = 0x8000;

    private readonly ref T _target;
    private readonly int _scope;

    /// <summary>Creates an atomic reference targeting the given storage with system thread scope.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref</c>.
    /// Throws <see cref="NotSupportedException"/> for types whose size is not 1, 2, 4, 8, or 16 bytes.
    /// </remarks>
    public CudaAtomicRef(ref T target)
        : this(ref target, CudaCalls.__NV_THREAD_SCOPE_SYSTEM)
    {
    }

    /// <summary>Creates an atomic reference targeting the given storage with the specified thread scope.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref</c>.
    /// Throws <see cref="ArgumentOutOfRangeException"/> for invalid scopes and <see cref="NotSupportedException"/> for
    /// types whose size is not 1, 2, 4, 8, or 16 bytes.
    /// </remarks>
    public CudaAtomicRef(ref T target, int scope)
    {
        CudaCalls.ValidateScope(scope);
        var size = Unsafe.SizeOf<T>();
        if (size != sizeof(byte)
            && size != sizeof(ushort)
            && size != sizeof(uint)
            && size != sizeof(ulong)
            && size != Unsafe.SizeOf<UInt128>())
        {
            throw new NotSupportedException(
                $"cuda::atomic_ref supports 1-, 2-, 4-, 8-, and 16-byte types, not {typeof(T)} ({size} bytes).");
        }

        _target = ref target;
        _scope = scope;
    }

    /// <summary>Atomically loads and returns the referenced value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::load</c>.
    /// </remarks>
    [CudaName("load")]
    public T load() =>
        load(CudaCalls.__NV_ATOMIC_SEQ_CST);

    /// <summary>Atomically loads and returns the referenced value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::load</c>.
    /// </remarks>
    [CudaName("load")]
    public T load(int order) =>
        CudaCalls.__nv_atomic_load_n(ref _target, order, _scope);

    /// <summary>Atomically stores desired into the referenced value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::store</c>.
    /// </remarks>
    [CudaName("store")]
    public void store(T desired) =>
        store(desired, CudaCalls.__NV_ATOMIC_SEQ_CST);

    /// <summary>Atomically stores desired into the referenced value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::store</c>.
    /// </remarks>
    [CudaName("store")]
    public void store(T desired, int order) =>
        CudaCalls.__nv_atomic_store_n(ref _target, desired, order, _scope);

    /// <summary>Atomically replaces the referenced value with desired and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::exchange</c>.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("exchange")]
    public T exchange(T desired) =>
        exchange(desired, CudaCalls.__NV_ATOMIC_SEQ_CST);

    /// <summary>Atomically replaces the referenced value with desired and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::exchange</c>.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("exchange")]
    public T exchange(T desired, int order) =>
        CudaCalls.__nv_atomic_exchange_n(ref _target, desired, order, _scope);

    /// <summary>Atomically compares the referenced value with expected and stores desired on match.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::compare_exchange_weak</c>.
    /// Comparison is bitwise; spurious failures do not occur. Throws <see cref="NotSupportedException"/> for 1-byte types.
    /// </remarks>
    [CudaName("compare_exchange_weak")]
    public bool compare_exchange_weak(ref T expected, T desired) =>
        compare_exchange_weak(ref expected, desired, CudaCalls.__NV_ATOMIC_SEQ_CST);

    /// <summary>Atomically compares the referenced value with expected and stores desired on match.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::compare_exchange_weak</c>.
    /// Comparison is bitwise; spurious failures do not occur. Throws <see cref="NotSupportedException"/> for 1-byte types.
    /// </remarks>
    [CudaName("compare_exchange_weak")]
    public bool compare_exchange_weak(ref T expected, T desired, int order) =>
        CudaCalls.__nv_atomic_compare_exchange_n(ref _target, ref expected, desired, true, order, FailureOrder(order), _scope);

    /// <summary>Atomically compares the referenced value with expected and stores desired on match.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::compare_exchange_weak</c>.
    /// Comparison is bitwise; spurious failures do not occur. Throws <see cref="NotSupportedException"/> for 1-byte types.
    /// </remarks>
    [CudaName("compare_exchange_weak")]
    public bool compare_exchange_weak(ref T expected, T desired, int success, int failure) =>
        CudaCalls.__nv_atomic_compare_exchange_n(ref _target, ref expected, desired, true, success, failure, _scope);

    /// <summary>Atomically compares the referenced value with expected and stores desired on match.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::compare_exchange_strong</c>.
    /// Comparison is bitwise. Throws <see cref="NotSupportedException"/> for 1-byte types.
    /// </remarks>
    [CudaName("compare_exchange_strong")]
    public bool compare_exchange_strong(ref T expected, T desired) =>
        compare_exchange_strong(ref expected, desired, CudaCalls.__NV_ATOMIC_SEQ_CST);

    /// <summary>Atomically compares the referenced value with expected and stores desired on match.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::compare_exchange_strong</c>.
    /// Comparison is bitwise. Throws <see cref="NotSupportedException"/> for 1-byte types.
    /// </remarks>
    [CudaName("compare_exchange_strong")]
    public bool compare_exchange_strong(ref T expected, T desired, int order) =>
        CudaCalls.__nv_atomic_compare_exchange_n(ref _target, ref expected, desired, false, order, FailureOrder(order), _scope);

    /// <summary>Atomically compares the referenced value with expected and stores desired on match.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::compare_exchange_strong</c>.
    /// Comparison is bitwise. Throws <see cref="NotSupportedException"/> for 1-byte types.
    /// </remarks>
    [CudaName("compare_exchange_strong")]
    public bool compare_exchange_strong(ref T expected, T desired, int success, int failure) =>
        CudaCalls.__nv_atomic_compare_exchange_n(ref _target, ref expected, desired, false, success, failure, _scope);

    /// <summary>Atomically adds val to the referenced value and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_add</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, <c>ulong</c>, <c>float</c>, <c>double</c>, <c>Half</c>, and <c>BFloat16</c>;
    /// throws <see cref="NotSupportedException"/> for other types. NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("fetch_add")]
    public T fetch_add(T val) =>
        fetch_add(val, CudaCalls.__NV_ATOMIC_SEQ_CST);

    /// <summary>Atomically adds val to the referenced value and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_add</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, <c>ulong</c>, <c>float</c>, <c>double</c>, <c>Half</c>, and <c>BFloat16</c>;
    /// throws <see cref="NotSupportedException"/> for other types. NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("fetch_add")]
    public T fetch_add(T val, int order)
    {
        CudaCalls.ValidateOrder(order);
        if (typeof(T) == typeof(int))
        {
            return Unsafe.BitCast<int, T>(CudaCalls.__nv_atomic_fetch_add(ref AtomicBits.As<T, int>(ref _target), Unsafe.BitCast<T, int>(val), order, _scope));
        }

        if (typeof(T) == typeof(uint))
        {
            return Unsafe.BitCast<uint, T>(CudaCalls.__nv_atomic_fetch_add(ref AtomicBits.As<T, uint>(ref _target), Unsafe.BitCast<T, uint>(val), order, _scope));
        }

        if (typeof(T) == typeof(long))
        {
            var delta = Unsafe.BitCast<T, long>(val);
            return Unsafe.BitCast<long, T>(unchecked(Interlocked.Add(ref CudaThread.Live(ref AtomicBits.As<T, long>(ref _target)), delta) - delta));
        }

        if (typeof(T) == typeof(ulong))
        {
            return Unsafe.BitCast<ulong, T>(CudaCalls.__nv_atomic_fetch_add(ref AtomicBits.As<T, ulong>(ref _target), Unsafe.BitCast<T, ulong>(val), order, _scope));
        }

        if (typeof(T) == typeof(float))
        {
            return Unsafe.BitCast<float, T>(CudaCalls.__nv_atomic_fetch_add(ref AtomicBits.As<T, float>(ref _target), Unsafe.BitCast<T, float>(val), order, _scope));
        }

        if (typeof(T) == typeof(double))
        {
            return Unsafe.BitCast<double, T>(CudaCalls.__nv_atomic_fetch_add(ref AtomicBits.As<T, double>(ref _target), Unsafe.BitCast<T, double>(val), order, _scope));
        }

        if (typeof(T) == typeof(Half))
        {
            return Unsafe.BitCast<Half, T>(CudaCalls.atomicAdd(ref AtomicBits.As<T, Half>(ref _target), Unsafe.BitCast<T, Half>(val)));
        }

        if (typeof(T) == typeof(BFloat16))
        {
            return Unsafe.BitCast<BFloat16, T>(CudaCalls.atomicAdd(ref AtomicBits.As<T, BFloat16>(ref _target), Unsafe.BitCast<T, BFloat16>(val)));
        }

        throw new NotSupportedException($"fetch_add is not supported for {typeof(T)}.");
    }

    /// <summary>Atomically subtracts val from the referenced value and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_sub</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, <c>ulong</c>, <c>float</c>, <c>double</c>, <c>Half</c>, and <c>BFloat16</c>;
    /// throws <see cref="NotSupportedException"/> for other types. NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("fetch_sub")]
    public T fetch_sub(T val) =>
        fetch_sub(val, CudaCalls.__NV_ATOMIC_SEQ_CST);

    /// <summary>Atomically subtracts val from the referenced value and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_sub</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, <c>ulong</c>, <c>float</c>, <c>double</c>, <c>Half</c>, and <c>BFloat16</c>;
    /// throws <see cref="NotSupportedException"/> for other types. NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("fetch_sub")]
    public T fetch_sub(T val, int order)
    {
        CudaCalls.ValidateOrder(order);
        if (typeof(T) == typeof(int))
        {
            return Unsafe.BitCast<int, T>(CudaCalls.__nv_atomic_fetch_sub(ref AtomicBits.As<T, int>(ref _target), Unsafe.BitCast<T, int>(val), order, _scope));
        }

        if (typeof(T) == typeof(uint))
        {
            return Unsafe.BitCast<uint, T>(CudaCalls.__nv_atomic_fetch_sub(ref AtomicBits.As<T, uint>(ref _target), Unsafe.BitCast<T, uint>(val), order, _scope));
        }

        if (typeof(T) == typeof(long))
        {
            var delta = Unsafe.BitCast<T, long>(val);
            return Unsafe.BitCast<long, T>(unchecked(Interlocked.Add(ref CudaThread.Live(ref AtomicBits.As<T, long>(ref _target)), -delta) + delta));
        }

        if (typeof(T) == typeof(ulong))
        {
            return Unsafe.BitCast<ulong, T>(CudaCalls.__nv_atomic_fetch_sub(ref AtomicBits.As<T, ulong>(ref _target), Unsafe.BitCast<T, ulong>(val), order, _scope));
        }

        if (typeof(T) == typeof(float))
        {
            return Unsafe.BitCast<float, T>(CudaCalls.__nv_atomic_fetch_sub(ref AtomicBits.As<T, float>(ref _target), Unsafe.BitCast<T, float>(val), order, _scope));
        }

        if (typeof(T) == typeof(double))
        {
            return Unsafe.BitCast<double, T>(CudaCalls.__nv_atomic_fetch_sub(ref AtomicBits.As<T, double>(ref _target), Unsafe.BitCast<T, double>(val), order, _scope));
        }

        if (typeof(T) == typeof(Half))
        {
            return Unsafe.BitCast<Half, T>(CudaCalls.atomicAdd(ref AtomicBits.As<T, Half>(ref _target), -Unsafe.BitCast<T, Half>(val)));
        }

        if (typeof(T) == typeof(BFloat16))
        {
            var negated = new BFloat16((ushort)(Unsafe.BitCast<T, BFloat16>(val).Bits ^ BFloat16SignBit));
            return Unsafe.BitCast<BFloat16, T>(CudaCalls.atomicAdd(ref AtomicBits.As<T, BFloat16>(ref _target), negated));
        }

        throw new NotSupportedException($"fetch_sub is not supported for {typeof(T)}.");
    }

    /// <summary>Atomically computes the bitwise AND with val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_and</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, and <c>ulong</c>; throws <see cref="NotSupportedException"/> otherwise.
    /// </remarks>
    [CudaName("fetch_and")]
    public T fetch_and(T val) =>
        fetch_and(val, CudaCalls.__NV_ATOMIC_SEQ_CST);

    /// <summary>Atomically computes the bitwise AND with val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_and</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, and <c>ulong</c>; throws <see cref="NotSupportedException"/> otherwise.
    /// </remarks>
    [CudaName("fetch_and")]
    public T fetch_and(T val, int order)
    {
        CudaCalls.ValidateOrder(order);
        if (typeof(T) == typeof(int))
        {
            return Unsafe.BitCast<int, T>(CudaCalls.__nv_atomic_fetch_and(ref AtomicBits.As<T, int>(ref _target), Unsafe.BitCast<T, int>(val), order, _scope));
        }

        if (typeof(T) == typeof(uint))
        {
            return Unsafe.BitCast<uint, T>(CudaCalls.__nv_atomic_fetch_and(ref AtomicBits.As<T, uint>(ref _target), Unsafe.BitCast<T, uint>(val), order, _scope));
        }

        if (typeof(T) == typeof(long))
        {
            return Unsafe.BitCast<long, T>(CudaCalls.__nv_atomic_fetch_and(ref AtomicBits.As<T, long>(ref _target), Unsafe.BitCast<T, long>(val), order, _scope));
        }

        if (typeof(T) == typeof(ulong))
        {
            return Unsafe.BitCast<ulong, T>(CudaCalls.__nv_atomic_fetch_and(ref AtomicBits.As<T, ulong>(ref _target), Unsafe.BitCast<T, ulong>(val), order, _scope));
        }

        throw new NotSupportedException($"fetch_and is not supported for {typeof(T)}.");
    }

    /// <summary>Atomically computes the bitwise OR with val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_or</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, and <c>ulong</c>; throws <see cref="NotSupportedException"/> otherwise.
    /// </remarks>
    [CudaName("fetch_or")]
    public T fetch_or(T val) =>
        fetch_or(val, CudaCalls.__NV_ATOMIC_SEQ_CST);

    /// <summary>Atomically computes the bitwise OR with val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_or</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, and <c>ulong</c>; throws <see cref="NotSupportedException"/> otherwise.
    /// </remarks>
    [CudaName("fetch_or")]
    public T fetch_or(T val, int order)
    {
        CudaCalls.ValidateOrder(order);
        if (typeof(T) == typeof(int))
        {
            return Unsafe.BitCast<int, T>(CudaCalls.__nv_atomic_fetch_or(ref AtomicBits.As<T, int>(ref _target), Unsafe.BitCast<T, int>(val), order, _scope));
        }

        if (typeof(T) == typeof(uint))
        {
            return Unsafe.BitCast<uint, T>(CudaCalls.__nv_atomic_fetch_or(ref AtomicBits.As<T, uint>(ref _target), Unsafe.BitCast<T, uint>(val), order, _scope));
        }

        if (typeof(T) == typeof(long))
        {
            return Unsafe.BitCast<long, T>(CudaCalls.__nv_atomic_fetch_or(ref AtomicBits.As<T, long>(ref _target), Unsafe.BitCast<T, long>(val), order, _scope));
        }

        if (typeof(T) == typeof(ulong))
        {
            return Unsafe.BitCast<ulong, T>(CudaCalls.__nv_atomic_fetch_or(ref AtomicBits.As<T, ulong>(ref _target), Unsafe.BitCast<T, ulong>(val), order, _scope));
        }

        throw new NotSupportedException($"fetch_or is not supported for {typeof(T)}.");
    }

    /// <summary>Atomically computes the bitwise XOR with val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_xor</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, and <c>ulong</c>; throws <see cref="NotSupportedException"/> otherwise.
    /// </remarks>
    [CudaName("fetch_xor")]
    public T fetch_xor(T val) =>
        fetch_xor(val, CudaCalls.__NV_ATOMIC_SEQ_CST);

    /// <summary>Atomically computes the bitwise XOR with val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_xor</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, and <c>ulong</c>; throws <see cref="NotSupportedException"/> otherwise.
    /// </remarks>
    [CudaName("fetch_xor")]
    public T fetch_xor(T val, int order)
    {
        CudaCalls.ValidateOrder(order);
        if (typeof(T) == typeof(int))
        {
            return Unsafe.BitCast<int, T>(CudaCalls.__nv_atomic_fetch_xor(ref AtomicBits.As<T, int>(ref _target), Unsafe.BitCast<T, int>(val), order, _scope));
        }

        if (typeof(T) == typeof(uint))
        {
            return Unsafe.BitCast<uint, T>(CudaCalls.__nv_atomic_fetch_xor(ref AtomicBits.As<T, uint>(ref _target), Unsafe.BitCast<T, uint>(val), order, _scope));
        }

        if (typeof(T) == typeof(long))
        {
            return Unsafe.BitCast<long, T>(CudaCalls.__nv_atomic_fetch_xor(ref AtomicBits.As<T, long>(ref _target), Unsafe.BitCast<T, long>(val), order, _scope));
        }

        if (typeof(T) == typeof(ulong))
        {
            return Unsafe.BitCast<ulong, T>(CudaCalls.__nv_atomic_fetch_xor(ref AtomicBits.As<T, ulong>(ref _target), Unsafe.BitCast<T, ulong>(val), order, _scope));
        }

        throw new NotSupportedException($"fetch_xor is not supported for {typeof(T)}.");
    }

    /// <summary>Atomically stores the smaller of the referenced value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_min</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, and <c>ulong</c>; throws <see cref="NotSupportedException"/> otherwise.
    /// </remarks>
    [CudaName("fetch_min")]
    public T fetch_min(T val) =>
        fetch_min(val, CudaCalls.__NV_ATOMIC_SEQ_CST);

    /// <summary>Atomically stores the smaller of the referenced value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_min</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, and <c>ulong</c>; throws <see cref="NotSupportedException"/> otherwise.
    /// </remarks>
    [CudaName("fetch_min")]
    public T fetch_min(T val, int order)
    {
        CudaCalls.ValidateOrder(order);
        if (typeof(T) == typeof(int))
        {
            return Unsafe.BitCast<int, T>(CudaCalls.__nv_atomic_fetch_min(ref AtomicBits.As<T, int>(ref _target), Unsafe.BitCast<T, int>(val), order, _scope));
        }

        if (typeof(T) == typeof(uint))
        {
            return Unsafe.BitCast<uint, T>(CudaCalls.__nv_atomic_fetch_min(ref AtomicBits.As<T, uint>(ref _target), Unsafe.BitCast<T, uint>(val), order, _scope));
        }

        if (typeof(T) == typeof(long))
        {
            return Unsafe.BitCast<long, T>(CudaCalls.__nv_atomic_fetch_min(ref AtomicBits.As<T, long>(ref _target), Unsafe.BitCast<T, long>(val), order, _scope));
        }

        if (typeof(T) == typeof(ulong))
        {
            return Unsafe.BitCast<ulong, T>(CudaCalls.__nv_atomic_fetch_min(ref AtomicBits.As<T, ulong>(ref _target), Unsafe.BitCast<T, ulong>(val), order, _scope));
        }

        throw new NotSupportedException($"fetch_min is not supported for {typeof(T)}.");
    }

    /// <summary>Atomically stores the larger of the referenced value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_max</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, and <c>ulong</c>; throws <see cref="NotSupportedException"/> otherwise.
    /// </remarks>
    [CudaName("fetch_max")]
    public T fetch_max(T val) =>
        fetch_max(val, CudaCalls.__NV_ATOMIC_SEQ_CST);

    /// <summary>Atomically stores the larger of the referenced value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: libcu++ / CUDA C++ Standard Library, <c>cuda::atomic_ref::fetch_max</c>.
    /// Supports <c>int</c>, <c>uint</c>, <c>long</c>, and <c>ulong</c>; throws <see cref="NotSupportedException"/> otherwise.
    /// </remarks>
    [CudaName("fetch_max")]
    public T fetch_max(T val, int order)
    {
        CudaCalls.ValidateOrder(order);
        if (typeof(T) == typeof(int))
        {
            return Unsafe.BitCast<int, T>(CudaCalls.__nv_atomic_fetch_max(ref AtomicBits.As<T, int>(ref _target), Unsafe.BitCast<T, int>(val), order, _scope));
        }

        if (typeof(T) == typeof(uint))
        {
            return Unsafe.BitCast<uint, T>(CudaCalls.__nv_atomic_fetch_max(ref AtomicBits.As<T, uint>(ref _target), Unsafe.BitCast<T, uint>(val), order, _scope));
        }

        if (typeof(T) == typeof(long))
        {
            return Unsafe.BitCast<long, T>(CudaCalls.__nv_atomic_fetch_max(ref AtomicBits.As<T, long>(ref _target), Unsafe.BitCast<T, long>(val), order, _scope));
        }

        if (typeof(T) == typeof(ulong))
        {
            return Unsafe.BitCast<ulong, T>(CudaCalls.__nv_atomic_fetch_max(ref AtomicBits.As<T, ulong>(ref _target), Unsafe.BitCast<T, ulong>(val), order, _scope));
        }

        throw new NotSupportedException($"fetch_max is not supported for {typeof(T)}.");
    }

    private static int FailureOrder(int order) =>
        order switch
        {
            CudaCalls.__NV_ATOMIC_ACQ_REL => CudaCalls.__NV_ATOMIC_ACQUIRE,
            CudaCalls.__NV_ATOMIC_RELEASE => CudaCalls.__NV_ATOMIC_RELAXED,
            _ => order,
        };
}
