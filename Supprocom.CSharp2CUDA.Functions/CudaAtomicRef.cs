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
    public unsafe T fetch_add(T val, int order) =>
        Fetch(
            val, order, "fetch_add",
            &CudaCalls.__nv_atomic_fetch_add, &CudaCalls.__nv_atomic_fetch_add, &Add, &CudaCalls.__nv_atomic_fetch_add,
            &CudaCalls.__nv_atomic_fetch_add, &CudaCalls.__nv_atomic_fetch_add, &Add, &Add);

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
    public unsafe T fetch_sub(T val, int order) =>
        Fetch(
            val, order, "fetch_sub",
            &CudaCalls.__nv_atomic_fetch_sub, &CudaCalls.__nv_atomic_fetch_sub, &Subtract, &CudaCalls.__nv_atomic_fetch_sub,
            &CudaCalls.__nv_atomic_fetch_sub, &CudaCalls.__nv_atomic_fetch_sub, &Subtract, &Subtract);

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
    public unsafe T fetch_and(T val, int order) =>
        Fetch(val, order, "fetch_and", &CudaCalls.__nv_atomic_fetch_and, &CudaCalls.__nv_atomic_fetch_and, &CudaCalls.__nv_atomic_fetch_and, &CudaCalls.__nv_atomic_fetch_and);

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
    public unsafe T fetch_or(T val, int order) =>
        Fetch(val, order, "fetch_or", &CudaCalls.__nv_atomic_fetch_or, &CudaCalls.__nv_atomic_fetch_or, &CudaCalls.__nv_atomic_fetch_or, &CudaCalls.__nv_atomic_fetch_or);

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
    public unsafe T fetch_xor(T val, int order) =>
        Fetch(val, order, "fetch_xor", &CudaCalls.__nv_atomic_fetch_xor, &CudaCalls.__nv_atomic_fetch_xor, &CudaCalls.__nv_atomic_fetch_xor, &CudaCalls.__nv_atomic_fetch_xor);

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
    public unsafe T fetch_min(T val, int order) =>
        Fetch(val, order, "fetch_min", &CudaCalls.__nv_atomic_fetch_min, &CudaCalls.__nv_atomic_fetch_min, &CudaCalls.__nv_atomic_fetch_min, &CudaCalls.__nv_atomic_fetch_min);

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
    public unsafe T fetch_max(T val, int order) =>
        Fetch(val, order, "fetch_max", &CudaCalls.__nv_atomic_fetch_max, &CudaCalls.__nv_atomic_fetch_max, &CudaCalls.__nv_atomic_fetch_max, &CudaCalls.__nv_atomic_fetch_max);

    // The caller passes what does the operation for each type; without one, the type isn't supported.
    private unsafe T Fetch(
        T val,
        int order,
        string name,
        delegate*<ref int, int, int, int, int> forInt,
        delegate*<ref uint, uint, int, int, uint> forUInt,
        delegate*<ref long, long, int, int, long> forLong,
        delegate*<ref ulong, ulong, int, int, ulong> forULong,
        delegate*<ref float, float, int, int, float> forFloat = null,
        delegate*<ref double, double, int, int, double> forDouble = null,
        delegate*<ref Half, Half, int, int, Half> forHalf = null,
        delegate*<ref BFloat16, BFloat16, int, int, BFloat16> forBFloat16 = null)
    {
        CudaCalls.ValidateOrder(order);
        return typeof(T) == typeof(int) ? Call(forInt, val, order)
            : typeof(T) == typeof(uint) ? Call(forUInt, val, order)
            : typeof(T) == typeof(long) ? Call(forLong, val, order)
            : typeof(T) == typeof(ulong) ? Call(forULong, val, order)
            : typeof(T) == typeof(float) && forFloat != null ? Call(forFloat, val, order)
            : typeof(T) == typeof(double) && forDouble != null ? Call(forDouble, val, order)
            : typeof(T) == typeof(Half) && forHalf != null ? Call(forHalf, val, order)
            : typeof(T) == typeof(BFloat16) && forBFloat16 != null ? Call(forBFloat16, val, order)
            : throw new NotSupportedException($"{name} is not supported for {typeof(T)}.");
    }

    private unsafe T Call<TValue>(delegate*<ref TValue, TValue, int, int, TValue> operation, T val, int order)
        where TValue : unmanaged =>
        Unsafe.BitCast<TValue, T>(operation(ref AtomicBits.As<T, TValue>(ref _target), Unsafe.BitCast<T, TValue>(val), order, _scope));

    // CUDA has no __nv_atomic_fetch_add or _sub for these types; Fetch has checked the order.
    private static long Add(ref long address, long val, int order, int scope) =>
        unchecked(Interlocked.Add(ref CudaThread.Live(ref address), val) - val);

    private static long Subtract(ref long address, long val, int order, int scope) =>
        unchecked(Interlocked.Add(ref CudaThread.Live(ref address), -val) + val);

    private static Half Add(ref Half address, Half val, int order, int scope) => CudaCalls.atomicAdd(ref address, val);

    private static Half Subtract(ref Half address, Half val, int order, int scope) => CudaCalls.atomicAdd(ref address, -val);

    private static BFloat16 Add(ref BFloat16 address, BFloat16 val, int order, int scope) =>
        CudaCalls.atomicAdd(ref address, val);

    private static BFloat16 Subtract(ref BFloat16 address, BFloat16 val, int order, int scope) =>
        CudaCalls.atomicAdd(ref address, new BFloat16((ushort)(val.Bits ^ BFloat16SignBit)));

    private static int FailureOrder(int order) =>
        order switch
        {
            CudaCalls.__NV_ATOMIC_ACQ_REL => CudaCalls.__NV_ATOMIC_ACQUIRE,
            CudaCalls.__NV_ATOMIC_RELEASE => CudaCalls.__NV_ATOMIC_RELAXED,
            _ => order,
        };
}
