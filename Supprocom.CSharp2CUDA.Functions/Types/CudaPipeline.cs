namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::pipeline</c>: thread-scope or group-scope multi-stage asynchronous copy pipeline.</summary>
/// <remarks>
/// <para>
/// Initial stage barrier parities follow <c>consumed = true</c> and <c>produced = false</c> so the first
/// <c>Stages</c> producer acquires proceed without blocking. Calling <see cref="quit"/> decrements the
/// shared reference count (coalesced per warp in CUDA) and destroys stage barriers only on the last caller
/// returning <see langword="true"/>; it does NOT call <c>arrive_and_drop()</c> on stage barriers.
/// For <c>thread_scope_thread</c>, <see cref="quit"/> always returns <see langword="true"/> and timed waits ignore timeout.
/// </para>
/// <para>Result: exact stage ordering, parity, commit/release checking, and deadlock detection.</para>
/// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline</c> (NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>, R4 #35).</para>
/// </remarks>
[CudaName("cuda::pipeline")]
public struct CudaPipeline : IEquatable<CudaPipeline>
{
    private readonly int _runtimeId;
    private readonly pipeline_role _role;
    private readonly bool _isUnified;
    private long _head;
    private long _tail;
    private long _committed;
    private int _acquiredCount;
    private int _waitedCount;
    private bool _hasQuit;

    internal CudaPipeline(int runtimeId, pipeline_role role, bool isUnified)
    {
        _runtimeId = runtimeId;
        _role = role;
        _isUnified = isUnified;
    }

    private readonly bool IsThreadScope => _runtimeId == 0;

    /// <summary>Acquires the next producer stage, blocking while all stages are in use.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline::producer_acquire</c> (R4 #35).</para>
    /// </remarks>
    [CudaName("producer_acquire")]
    public void producer_acquire()
    {
        EnsureActiveProducer();
        if (!IsThreadScope)
        {
            var sync = BlockSyncState.For(CudaThread.Current.Block);
            var runtime = sync.GetPipelineRuntime(_runtimeId);
            var head = _head;
            sync.WaitCondition("cuda::pipeline::producer_acquire", () => runtime.CanProducerAcquire(head));
        }

        _acquiredCount++;
    }

    /// <summary>Commits the currently acquired producer stage and its preceding asynchronous copies.</summary>
    /// <remarks>
    /// <para>Result: exact; throws <see cref="InvalidOperationException"/> if called without a matching acquire.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline::producer_commit</c>.</para>
    /// </remarks>
    [CudaName("producer_commit")]
    public void producer_commit()
    {
        EnsureActiveProducer();
        if (_acquiredCount == 0)
        {
            throw new InvalidOperationException("cuda::pipeline::producer_commit called without a preceding producer_acquire.");
        }

        Interlocked.MemoryBarrier();
        if (!IsThreadScope)
        {
            var sync = BlockSyncState.For(CudaThread.Current.Block);
            var runtime = sync.GetPipelineRuntime(_runtimeId);
            var head = _head;
            sync.ExecuteUnderGate(() => runtime.ProducerCommit(head));
            sync.RecordProgress();
        }

        _acquiredCount--;
        _head++;
        _committed++;
    }

    /// <summary>Blocks until the oldest unconsumed stage has been committed.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline::consumer_wait</c> (R4 #35).</para>
    /// </remarks>
    [CudaName("consumer_wait")]
    public void consumer_wait()
    {
        EnsureActiveConsumer();
        if (IsThreadScope)
        {
            if (_committed <= _tail)
            {
                throw new InvalidOperationException("cuda::pipeline::consumer_wait called with no committed stage available.");
            }
        }
        else
        {
            var sync = BlockSyncState.For(CudaThread.Current.Block);
            var runtime = sync.GetPipelineRuntime(_runtimeId);
            var tail = _tail;
            sync.WaitCondition("cuda::pipeline::consumer_wait", () => runtime.CanConsumerWait(tail));
        }

        Interlocked.MemoryBarrier();
        _waitedCount++;
    }

    /// <summary>Attempts to wait for the oldest unconsumed stage without blocking.</summary>
    /// <remarks>
    /// <para>Result: exact; returns <see langword="true"/> if ready, <see langword="false"/> otherwise.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline::consumer_try_wait</c> (R4 #35).</para>
    /// </remarks>
    [CudaName("consumer_try_wait")]
    public bool consumer_try_wait()
    {
        EnsureActiveConsumer();
        if (IsThreadScope)
        {
            if (_committed <= _tail)
            {
                return false;
            }

            _waitedCount++;
            return true;
        }

        var sync = BlockSyncState.For(CudaThread.Current.Block);
        var runtime = sync.GetPipelineRuntime(_runtimeId);
        var tail = _tail;
        if (!sync.ExecuteUnderGate(() => runtime.CanConsumerWait(tail)))
        {
            return false;
        }

        Interlocked.MemoryBarrier();
        _waitedCount++;
        return true;
    }

    /// <summary>Waits for the oldest unconsumed stage up to <paramref name="rel_time"/>; ignores timeout at thread scope.</summary>
    /// <remarks>
    /// <para>Result: exact up to timer granularity; at <c>thread_scope_thread</c>, timeout is ignored per R4 #35.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline::consumer_try_wait_for</c> (R4 #35).</para>
    /// </remarks>
    [CudaName("consumer_try_wait_for")]
    public bool consumer_try_wait_for(TimeSpan rel_time)
    {
        if (IsThreadScope)
        {
            consumer_wait();
            return true;
        }

        if (rel_time <= TimeSpan.Zero)
        {
            return consumer_try_wait();
        }

        var deadline = DateTimeOffset.UtcNow + rel_time;
        return consumer_try_wait_until(deadline);
    }

    /// <summary>Waits for the oldest unconsumed stage until <paramref name="abs_time"/>; ignores timeout at thread scope.</summary>
    /// <remarks>
    /// <para>Result: exact up to timer granularity; at <c>thread_scope_thread</c>, timeout is ignored per R4 #35.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline::consumer_try_wait_until</c> (R4 #35).</para>
    /// </remarks>
    [CudaName("consumer_try_wait_until")]
    public bool consumer_try_wait_until(DateTimeOffset abs_time)
    {
        if (IsThreadScope)
        {
            consumer_wait();
            return true;
        }

        while (true)
        {
            if (consumer_try_wait())
            {
                return true;
            }

            if (DateTimeOffset.UtcNow >= abs_time)
            {
                return false;
            }

            CudaThread.ThrowIfStopped();
            Thread.Yield();
        }
    }

    /// <summary>Releases the oldest waited consumer stage so producers may reuse it.</summary>
    /// <remarks>
    /// <para>Result: exact; throws <see cref="InvalidOperationException"/> if called without a preceding wait.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline::consumer_release</c>.</para>
    /// </remarks>
    [CudaName("consumer_release")]
    public void consumer_release()
    {
        EnsureActiveConsumer();
        if (_waitedCount == 0)
        {
            throw new InvalidOperationException("cuda::pipeline::consumer_release called without a preceding consumer_wait.");
        }

        Interlocked.MemoryBarrier();
        if (!IsThreadScope)
        {
            var sync = BlockSyncState.For(CudaThread.Current.Block);
            var runtime = sync.GetPipelineRuntime(_runtimeId);
            var tail = _tail;
            sync.ExecuteUnderGate(() => runtime.ConsumerRelease(tail));
            sync.RecordProgress();
        }

        _waitedCount--;
        _tail++;
    }

    /// <summary>
    /// Detaches the calling thread from the pipeline, returning <see langword="true"/> only when this caller
    /// destroyed the shared stage barriers (always <see langword="true"/> for <c>thread_scope_thread</c>).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Decrements the shared state reference count (warp-coalesced in CUDA) and destroys stage barriers only on
    /// the last caller. It does NOT call <c>arrive_and_drop()</c> on the stage barriers.
    /// </para>
    /// <para>Result: exact reference-count destruction semantics per R4 #35.</para>
    /// <para>Source: NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c> (R4 #35).</para>
    /// </remarks>
    [CudaName("quit")]
    public bool quit()
    {
        if (_hasQuit)
        {
            throw new InvalidOperationException("cuda::pipeline::quit cannot be called more than once on the same pipeline handle.");
        }

        _hasQuit = true;
        if (IsThreadScope)
        {
            return true;
        }

        var sync = BlockSyncState.For(CudaThread.Current.Block);
        var runtime = sync.GetPipelineRuntime(_runtimeId);
        return sync.ExecuteUnderGate(runtime.Quit);
    }

    internal void WaitPrior(int keepInFlight)
    {
        if (keepInFlight < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(keepInFlight), keepInFlight, "Prior stage count cannot be negative.");
        }

        EnsureActiveConsumer();
        if (IsThreadScope)
        {
            var pendingStages = _committed - _tail;
            Interlocked.MemoryBarrier();
            _waitedCount += pendingStages > keepInFlight ? 1 : 0;
            return;
        }

        var sync = BlockSyncState.For(CudaThread.Current.Block);
        var runtime = sync.GetPipelineRuntime(_runtimeId);
        var tail = _tail;
        sync.WaitCondition(
            "cuda::pipeline_consumer_wait_prior",
            () => runtime.CanConsumerWaitPrior(tail, keepInFlight));

        Interlocked.MemoryBarrier();
        _waitedCount++;
    }

    /// <summary>Compares two pipeline handles for state equality.</summary>
    public static bool operator ==(CudaPipeline left, CudaPipeline right) => left.Equals(right);

    /// <summary>Compares two pipeline handles for state inequality.</summary>
    public static bool operator !=(CudaPipeline left, CudaPipeline right) => !left.Equals(right);

    /// <summary>Compares this pipeline handle with another for state equality.</summary>
    public bool Equals(CudaPipeline other) =>
        _runtimeId == other._runtimeId
        && _role == other._role
        && _isUnified == other._isUnified
        && _head == other._head
        && _tail == other._tail
        && _committed == other._committed
        && _acquiredCount == other._acquiredCount
        && _waitedCount == other._waitedCount
        && _hasQuit == other._hasQuit;

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is CudaPipeline other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode()
    {
        var hash = default(HashCode);
        hash.Add(_runtimeId);
        hash.Add(_role);
        hash.Add(_isUnified);
        hash.Add(_head);
        hash.Add(_tail);
        hash.Add(_committed);
        hash.Add(_acquiredCount);
        hash.Add(_waitedCount);
        hash.Add(_hasQuit);
        return hash.ToHashCode();
    }

    private readonly void EnsureActiveProducer()
    {
        if (_hasQuit)
        {
            throw new InvalidOperationException("Cannot call producer operations after quit().");
        }

        if (!_isUnified && !IsThreadScope && _role != pipeline_role.producer)
        {
            throw new InvalidOperationException("Cannot call producer operations on a consumer-role pipeline.");
        }
    }

    private readonly void EnsureActiveConsumer()
    {
        if (_hasQuit)
        {
            throw new InvalidOperationException("Cannot call consumer operations after quit().");
        }

        if (!_isUnified && !IsThreadScope && _role != pipeline_role.consumer)
        {
            throw new InvalidOperationException("Cannot call consumer operations on a producer-role pipeline.");
        }
    }
}
