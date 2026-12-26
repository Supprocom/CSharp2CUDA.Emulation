namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::binary_semaphore&lt;Scope&gt;</c>, equivalent to <c>cuda::counting_semaphore&lt;Scope, 1&gt;</c>.</summary>
/// <remarks>
/// <para>Result: exact binary-semaphore contract delegating to <see cref="CudaCountingSemaphore"/> with least max value 1.</para>
/// <para>Source: libcu++ <c>cuda::binary_semaphore</c> contract (NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>, Apache-2.0 WITH LLVM-exception; R4 #48).</para>
/// </remarks>
[CudaName("cuda::binary_semaphore")]
public sealed class CudaBinarySemaphore
{
    private readonly CudaCountingSemaphore _inner;

    /// <summary>Creates a binary semaphore with the given scope and initial state 0.</summary>
    /// <remarks>
    /// <para>Result: exact; <see cref="max"/> always returns <c>1</c>.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    public CudaBinarySemaphore([CudaTemplateArgument] cuda_thread_scope scope)
        : this(scope, desired: 0)
    {
    }

    /// <summary>Creates a binary semaphore with the given scope and initial state (0 or 1).</summary>
    /// <remarks>
    /// <para>Result: exact; <see cref="max"/> always returns <c>1</c>.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    public CudaBinarySemaphore([CudaTemplateArgument] cuda_thread_scope scope, nint desired)
    {
        _inner = new CudaCountingSemaphore(scope, desired, leastMaxValue: 1);
    }

    /// <summary>Returns the maximum counter value, which is always <c>1</c>.</summary>
    /// <remarks>
    /// <para>Result: exact (<c>1</c>).</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("max")]
    public nint max() => _inner.max();

    /// <summary>Atomically increments the counter by 1 and unblocks waiting threads.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("release")]
    public void release() => release(1);

    /// <summary>Atomically increments the counter by <paramref name="update"/> (0 or 1) and unblocks waiting threads.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("release")]
    public void release(nint update) => _inner.release(update);

    /// <summary>Acquires the semaphore, blocking while its value is 0.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("acquire")]
    public void acquire() => _inner.acquire();

    /// <summary>Attempts to acquire the semaphore without blocking.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("try_acquire")]
    public bool try_acquire() => _inner.try_acquire();

    /// <summary>Attempts to acquire the semaphore within <paramref name="rel_time"/>.</summary>
    /// <remarks>
    /// <para>Result: exact up to OS timer scheduling granularity.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("try_acquire_for")]
    public bool try_acquire_for(TimeSpan rel_time) => _inner.try_acquire_for(rel_time);

    /// <summary>Attempts to acquire the semaphore until <paramref name="abs_time"/>.</summary>
    /// <remarks>
    /// <para>Result: exact up to OS timer scheduling granularity.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("try_acquire_until")]
    public bool try_acquire_until(DateTimeOffset abs_time) => _inner.try_acquire_until(abs_time);
}
