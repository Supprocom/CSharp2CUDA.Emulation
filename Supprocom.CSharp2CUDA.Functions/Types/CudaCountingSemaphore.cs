using System.Diagnostics;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::counting_semaphore&lt;Scope, LeastMaxValue&gt;</c> counting semaphore primitive.</summary>
/// <remarks>
/// <para>
/// In CUDA C++, <c>max()</c> is <c>static constexpr</c> on the template instantiation; here it is an instance
/// method returning <c>1</c> when <c>leastMaxValue == 1</c> and <see cref="nint.MaxValue"/> otherwise.
/// Uses <see cref="Monitor"/> coordination with <see cref="CudaThread.ThrowIfStopped"/> checks during waits.
/// </para>
/// <para>Result: exact counting-semaphore contract for release, acquire, try_acquire, try_acquire_for, and try_acquire_until.</para>
/// <para>Source: libcu++ <c>cuda::counting_semaphore</c> contract (NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>, Apache-2.0 WITH LLVM-exception; R4 #48).</para>
/// </remarks>
[CudaName("cuda::counting_semaphore")]
public sealed class CudaCountingSemaphore
{
    // UGG override: UGG7001
    // Why: polling interval lets waiting threads wake periodically to observe CudaThread.ThrowIfStopped().
    private const int WaitPollMilliseconds = 5;

    // UGG override: UGG7001
    // Why: C++20/libcu++ defines binary_semaphore as counting_semaphore<1>.
    private const nint BinaryLeastMaxValue = 1;

    private readonly object _gate = new();
    private readonly cuda_thread_scope _scope;
    private readonly nint _max;
    private nint _count;

    /// <summary>Creates a counting semaphore with the given scope and initial count 0.</summary>
    /// <remarks>
    /// <para>Result: exact; <see cref="max"/> returns <see cref="nint.MaxValue"/>.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    public CudaCountingSemaphore([CudaTemplateArgument] cuda_thread_scope scope)
        : this(scope, desired: 0, nint.MaxValue)
    {
    }

    /// <summary>Creates a counting semaphore with the given scope and initial count.</summary>
    /// <remarks>
    /// <para>Result: exact; <see cref="max"/> returns <see cref="nint.MaxValue"/>.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    public CudaCountingSemaphore([CudaTemplateArgument] cuda_thread_scope scope, nint desired)
        : this(scope, desired, nint.MaxValue)
    {
    }

    /// <summary>Creates a counting semaphore with the given scope, initial count, and least maximum value.</summary>
    /// <remarks>
    /// <para>Result: exact; <see cref="max"/> returns <c>1</c> when <paramref name="leastMaxValue"/> is 1 and <see cref="nint.MaxValue"/> otherwise.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    public CudaCountingSemaphore(
        [CudaTemplateArgument] cuda_thread_scope scope,
        nint desired,
        [CudaTemplateArgument] nint leastMaxValue)
    {
        if (!Enum.IsDefined(scope))
        {
            throw new ArgumentOutOfRangeException(nameof(scope), scope, "Invalid cuda::thread_scope value.");
        }

        if (leastMaxValue < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(leastMaxValue), leastMaxValue, "leastMaxValue cannot be negative.");
        }

        _scope = scope;
        _max = leastMaxValue == BinaryLeastMaxValue ? BinaryLeastMaxValue : nint.MaxValue;
        if (desired < 0 || desired > _max)
        {
            throw new ArgumentOutOfRangeException(nameof(desired), desired, $"Initial count must be between 0 and {_max}.");
        }

        _count = desired;
    }

    /// <summary>Returns the maximum counter value supported by this semaphore.</summary>
    /// <remarks>
    /// <para>Result: exact (<c>1</c> for binary least-max, <see cref="nint.MaxValue"/> otherwise).</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("max")]
    public nint max() => _max;

    /// <summary>Atomically increments the counter by 1 and unblocks waiting threads.</summary>
    /// <remarks>
    /// <para>Result: exact; throws <see cref="InvalidOperationException"/> if exceeding <see cref="max"/>.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("release")]
    public void release() => release(1);

    /// <summary>Atomically increments the counter by <paramref name="update"/> and unblocks waiting threads.</summary>
    /// <remarks>
    /// <para>Result: exact; throws <see cref="ArgumentOutOfRangeException"/> if negative or <see cref="InvalidOperationException"/> if exceeding <see cref="max"/>.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("release")]
    public void release(nint update)
    {
        CudaThread.ThrowIfStopped();
        if (update < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(update), update, "Release update cannot be negative.");
        }

        lock (_gate)
        {
            if (update > _max - _count)
            {
                throw new InvalidOperationException(
                    $"cuda::counting_semaphore::release({update}) exceeds maximum count {_max} (current count {_count}).");
            }

            _count += update;
            Interlocked.MemoryBarrier();
            Monitor.PulseAll(_gate);
        }

        if (CudaThread.Running is { } thread)
        {
            BlockSyncState.For(thread.Block).RecordProgress();
        }
    }

    /// <summary>Decrements the counter by 1, blocking while it is 0.</summary>
    /// <remarks>
    /// <para>Result: exact; checks <see cref="CudaThread.ThrowIfStopped"/> and detects launch-wide deadlock.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("acquire")]
    public void acquire()
    {
        var thread = _scope == cuda_thread_scope.thread_scope_thread ? null : CudaThread.Running;
        var syncState = thread is null ? null : BlockSyncState.For(thread.Block);

        lock (_gate)
        {
            try
            {
                while (_count == 0)
                {
                    CudaThread.ThrowIfStopped();
                    if (thread is not null && syncState is not null)
                    {
                        syncState.RegisterExternalWait(thread, "cuda::counting_semaphore::acquire");
                    }

                    _ = Monitor.Wait(_gate, WaitPollMilliseconds);
                }

                _count--;
                Interlocked.MemoryBarrier();
            }
            finally
            {
                if (thread is not null && syncState is not null)
                {
                    syncState.UnregisterExternalWait(thread);
                }
            }
        }
    }

    /// <summary>Attempts to decrement the counter by 1 without blocking.</summary>
    /// <remarks>
    /// <para>Result: exact; returns <see langword="true"/> if decremented, <see langword="false"/> if the counter was 0.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("try_acquire")]
    public bool try_acquire()
    {
        CudaThread.ThrowIfStopped();
        lock (_gate)
        {
            if (_count == 0)
            {
                return false;
            }

            _count--;
            Interlocked.MemoryBarrier();
            return true;
        }
    }

    /// <summary>Attempts to decrement the counter by 1, waiting at most <paramref name="rel_time"/>.</summary>
    /// <remarks>
    /// <para>Result: exact up to OS timer scheduling granularity; checks <see cref="CudaThread.ThrowIfStopped"/> while waiting.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("try_acquire_for")]
    public bool try_acquire_for(TimeSpan rel_time)
    {
        if (rel_time <= TimeSpan.Zero)
        {
            return try_acquire();
        }

        var deadline = ComputeDeadline(rel_time);
        lock (_gate)
        {
            while (_count == 0)
            {
                CudaThread.ThrowIfStopped();
                var remainingTicks = deadline - Stopwatch.GetTimestamp();
                if (remainingTicks <= 0)
                {
                    return false;
                }

                var computedMs = remainingTicks * 1000L / Stopwatch.Frequency;
                var remainingMs = computedMs > WaitPollMilliseconds ? WaitPollMilliseconds : (int)computedMs;
                _ = Monitor.Wait(_gate, remainingMs);
            }

            _count--;
            Interlocked.MemoryBarrier();
            return true;
        }
    }

    /// <summary>Attempts to decrement the counter by 1, waiting until <paramref name="abs_time"/>.</summary>
    /// <remarks>
    /// <para>Result: exact up to OS timer scheduling granularity; checks <see cref="CudaThread.ThrowIfStopped"/> while waiting.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #48).</para>
    /// </remarks>
    [CudaName("try_acquire_until")]
    public bool try_acquire_until(DateTimeOffset abs_time) =>
        try_acquire_for(abs_time - DateTimeOffset.UtcNow);

    private static long ComputeDeadline(TimeSpan duration)
    {
        var maxSeconds = (double)(long.MaxValue - Stopwatch.GetTimestamp()) / Stopwatch.Frequency;
        if (duration.TotalSeconds >= maxSeconds)
        {
            return long.MaxValue;
        }

        var ticks = (long)((Int128)duration.Ticks * Stopwatch.Frequency / TimeSpan.TicksPerSecond);
        return Stopwatch.GetTimestamp() + ticks;
    }
}
