namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::counting_semaphore&lt;Scope, LeastMaxValue&gt;</c> counting semaphore primitive.</summary>
/// <remarks>
/// <para>
/// In CUDA C++, <c>max()</c> is <c>static constexpr</c> on the template instantiation; here it is an instance
/// method returning <c>1</c> when <c>leastMaxValue == 1</c> and <see cref="nint.MaxValue"/> otherwise.
/// </para>
/// <para>Result: exact counting-semaphore contract for release, acquire, try_acquire, try_acquire_for, and try_acquire_until.</para>
/// <para>Source: libcu++ <c>cuda::counting_semaphore</c> contract (NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>, Apache-2.0 WITH LLVM-exception).</para>
/// </remarks>
[CudaName("cuda::counting_semaphore")]
public sealed class CudaCountingSemaphore
{
    // UGG override: UGG7001
    // Why: C++20/libcu++ defines binary_semaphore as counting_semaphore<1>.
    private const nint BinaryLeastMaxValue = 1;

    private readonly object _gate = new();
    private readonly List<ClusterRuntime> _waiting = [];
    private readonly nint _max;
    private readonly bool _releasedInsideOnly;
    private nint _count;

    /// <summary>Creates a counting semaphore with the given scope and initial count 0.</summary>
    /// <remarks>
    /// <para>Result: exact; <see cref="max"/> returns <see cref="nint.MaxValue"/>.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>.</para>
    /// </remarks>
    public CudaCountingSemaphore([CudaTemplateArgument] cuda_thread_scope scope)
        : this(scope, desired: 0, nint.MaxValue)
    {
    }

    /// <summary>Creates a counting semaphore with the given scope and initial count.</summary>
    /// <remarks>
    /// <para>Result: exact; <see cref="max"/> returns <see cref="nint.MaxValue"/>.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>.</para>
    /// </remarks>
    public CudaCountingSemaphore([CudaTemplateArgument] cuda_thread_scope scope, nint desired)
        : this(scope, desired, nint.MaxValue)
    {
    }

    /// <summary>Creates a counting semaphore with the given scope, initial count, and least maximum value.</summary>
    /// <remarks>
    /// <para>Result: exact; <see cref="max"/> returns <c>1</c> when <paramref name="leastMaxValue"/> is 1 and <see cref="nint.MaxValue"/> otherwise.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>.</para>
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

        _max = leastMaxValue == BinaryLeastMaxValue ? BinaryLeastMaxValue : nint.MaxValue;
        if (desired < 0 || desired > _max)
        {
            throw new ArgumentOutOfRangeException(nameof(desired), desired, $"Initial count must be between 0 and {_max}.");
        }

        _count = desired;

        // The host or another launch may release a semaphore of a wider scope.
        _releasedInsideOnly = scope is cuda_thread_scope.thread_scope_block or cuda_thread_scope.thread_scope_thread;
    }

    /// <summary>Returns the maximum counter value supported by this semaphore.</summary>
    /// <remarks>
    /// <para>Result: exact (<c>1</c> for binary least-max, <see cref="nint.MaxValue"/> otherwise).</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>.</para>
    /// </remarks>
    [CudaName("max")]
    public nint max() => _max;

    /// <summary>Atomically increments the counter by 1 and unblocks waiting threads.</summary>
    /// <remarks>
    /// <para>Result: exact; throws <see cref="InvalidOperationException"/> if exceeding <see cref="max"/>.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>.</para>
    /// </remarks>
    [CudaName("release")]
    public void release() => release(1);

    /// <summary>Atomically increments the counter by <paramref name="update"/> and unblocks waiting threads.</summary>
    /// <remarks>
    /// <para>Result: exact; throws <see cref="ArgumentOutOfRangeException"/> if negative or <see cref="InvalidOperationException"/> if exceeding <see cref="max"/>.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>.</para>
    /// </remarks>
    [CudaName("release")]
    public void release(nint update)
    {
        CudaThread.ThrowIfStopped();
        if (update < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(update), update, "Release update cannot be negative.");
        }

        ClusterRuntime[] launches;
        lock (_gate)
        {
            if (update > _max - _count)
            {
                throw new InvalidOperationException(
                    $"cuda::counting_semaphore::release({update}) exceeds maximum count {_max} (current count {_count}).");
            }

            _count += update;
            Monitor.PulseAll(_gate);
            launches = [.. _waiting.Distinct()];
        }

        foreach (var launch in launches)
        {
            lock (launch.Gate)
            {
                launch.Progress();
            }
        }
    }

    /// <summary>Decrements the counter by 1, blocking while it is 0.</summary>
    /// <remarks>
    /// <para>
    /// Result: exact. With block or thread scope, a launch whose threads can all never go on stops with an error.
    /// With device or system scope the host or another launch may still release the semaphore, so the thread waits.
    /// </para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>.</para>
    /// </remarks>
    [CudaName("acquire")]
    public void acquire() => _ = Take(Timeout.Infinite);

    /// <summary>Attempts to decrement the counter by 1 without blocking.</summary>
    /// <remarks>
    /// <para>Result: exact; returns <see langword="true"/> if decremented, <see langword="false"/> if the counter was 0.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>.</para>
    /// </remarks>
    [CudaName("try_acquire")]
    public bool try_acquire()
    {
        CudaThread.ThrowIfStopped();
        if (TryTake())
        {
            return true;
        }

        CountMiss();
        return false;
    }

    /// <summary>Attempts to decrement the counter by 1, waiting at most <paramref name="rel_time"/>.</summary>
    /// <remarks>
    /// <para>Result: exact up to OS timer scheduling granularity; checks <see cref="CudaThread.ThrowIfStopped"/> while waiting.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>.</para>
    /// </remarks>
    [CudaName("try_acquire_for")]
    public bool try_acquire_for(TimeSpan rel_time) =>
        Take(ClusterRuntime.ToMilliseconds(rel_time));

    /// <summary>Attempts to decrement the counter by 1, waiting until <paramref name="abs_time"/>.</summary>
    /// <remarks>
    /// <para>Result: exact up to OS timer scheduling granularity; checks <see cref="CudaThread.ThrowIfStopped"/> while waiting.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>.</para>
    /// </remarks>
    [CudaName("try_acquire_until")]
    public bool try_acquire_until(DateTimeOffset abs_time) =>
        try_acquire_for(abs_time - DateTimeOffset.UtcNow);

    private bool TryTake()
    {
        lock (_gate)
        {
            if (_count == 0)
            {
                return false;
            }

            _count--;
            return true;
        }
    }

    // A loop on try_acquire may give up by itself after any number of tries, so the launch is never stopped for it.
    // The caller doesn't hold _gate, because the launch takes its own lock.
    private static void CountMiss()
    {
        if (CudaThread.Running is { } thread)
        {
            thread.Block.Runtime.CountMiss(thread, "cuda::counting_semaphore::try_acquire", EndsBy.Outside);
        }
    }

    private bool Take(int milliseconds)
    {
        CudaThread.ThrowIfStopped();
        if (TryTake())
        {
            return true;
        }

        if (milliseconds == 0)
        {
            CountMiss();
            return false;
        }

        if (CudaThread.Running is not { } thread)
        {
            return TakeOutsideALaunch(milliseconds);
        }

        // Once the launch is in the list, a release wakes it. TryTake runs again under its lock, so that a release
        // before that isn't missed either.
        var launch = thread.Block.Runtime;
        lock (_gate)
        {
            _waiting.Add(launch);
        }

        bool taken;
        try
        {
            var endsBy = milliseconds != Timeout.Infinite ? EndsBy.Miss
                : _releasedInsideOnly ? EndsBy.Launch
                : EndsBy.Outside;
            taken = launch.Wait(thread, "cuda::counting_semaphore::acquire", TryTake, endsBy, milliseconds);
        }
        finally
        {
            lock (_gate)
            {
                _ = _waiting.Remove(launch);
            }
        }

        if (!taken)
        {
            CountMiss();
        }

        return taken;
    }

    private bool TakeOutsideALaunch(int milliseconds)
    {
        var end = Environment.TickCount64 + milliseconds;
        lock (_gate)
        {
            while (_count == 0)
            {
                if (milliseconds == Timeout.Infinite)
                {
                    _ = Monitor.Wait(_gate);
                    continue;
                }

                var left = end - Environment.TickCount64;
                if (left <= 0)
                {
                    return false;
                }

                _ = Monitor.Wait(_gate, (int)left);
            }

            _count--;
            return true;
        }
    }
}
