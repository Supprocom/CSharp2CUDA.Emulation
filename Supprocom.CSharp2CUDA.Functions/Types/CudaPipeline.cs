namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::pipeline</c>: thread-scope or group-scope multi-stage asynchronous copy pipeline.</summary>
/// <remarks>
/// <para>
/// Initial stage barrier parities follow <c>consumed = true</c> and <c>produced = false</c> so the first
/// <c>Stages</c> producer acquires proceed without blocking. Calling <see cref="quit"/> drops the thread from the
/// stage barriers of its side, so the others go on without it. It also decrements the shared reference count
/// (coalesced per warp in CUDA) and destroys stage barriers only on the last caller returning <see langword="true"/>.
/// For <c>thread_scope_thread</c>, <see cref="quit"/> always returns <see langword="true"/> and timed waits ignore timeout.
/// </para>
/// <para>Result: exact stage ordering, parity, commit/release checking, and deadlock detection.</para>
/// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline</c> (NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>).</para>
/// </remarks>
[CudaName("cuda::pipeline")]
public struct CudaPipeline
{
    private readonly int _runtimeId;
    private readonly pipeline_role _role;
    private readonly bool _isUnified;
    private long _head;
    private long _tail;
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
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline::producer_acquire</c>.</para>
    /// </remarks>
    [CudaName("producer_acquire")]
    public void producer_acquire()
    {
        EnsureActiveProducer();
        if (!IsThreadScope)
        {
            PipelineSharedRuntime.Get(_runtimeId).WaitForProducer(_head);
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
            PipelineSharedRuntime.Get(_runtimeId).ProducerCommit(_head);
        }

        _acquiredCount--;
        _head++;
    }

    /// <summary>Blocks until the oldest unconsumed stage has been committed.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline::consumer_wait</c>.</para>
    /// </remarks>
    [CudaName("consumer_wait")]
    public void consumer_wait()
    {
        EnsureActiveConsumer();
        if (IsThreadScope)
        {
            if (_head <= _tail)
            {
                throw new InvalidOperationException("cuda::pipeline::consumer_wait called with no committed stage available.");
            }
        }
        else
        {
            PipelineSharedRuntime.Get(_runtimeId).WaitForConsumer(_tail);
        }

        Interlocked.MemoryBarrier();
        _waitedCount++;
    }

    /// <summary>Waits for the oldest unconsumed stage up to <paramref name="rel_time"/>; ignores timeout at thread scope.</summary>
    /// <remarks>
    /// <para>Result: exact up to timer granularity; at <c>thread_scope_thread</c>, timeout is ignored.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline::consumer_wait_for</c>.</para>
    /// </remarks>
    [CudaName("consumer_wait_for")]
    public bool consumer_wait_for(TimeSpan rel_time)
    {
        if (IsThreadScope)
        {
            consumer_wait();
            return true;
        }

        EnsureActiveConsumer();
        if (!PipelineSharedRuntime.Get(_runtimeId).TryWaitForConsumer(_tail, rel_time))
        {
            return false;
        }

        _waitedCount++;
        return true;
    }

    /// <summary>Waits for the oldest unconsumed stage until <paramref name="abs_time"/>; ignores timeout at thread scope.</summary>
    /// <remarks>
    /// <para>Result: exact up to timer granularity; at <c>thread_scope_thread</c>, timeout is ignored.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline::consumer_wait_until</c>.</para>
    /// </remarks>
    [CudaName("consumer_wait_until")]
    public bool consumer_wait_until(DateTimeOffset abs_time) => consumer_wait_for(abs_time - DateTimeOffset.UtcNow);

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
        _waitedCount--;
        if (IsThreadScope)
        {
            // After pipeline_consumer_wait_prior with more stages than are committed, there may be none to release.
            if (_tail < _head)
            {
                _tail++;
            }

            return;
        }

        PipelineSharedRuntime.Get(_runtimeId).ConsumerRelease(_tail);
        _tail++;
    }

    /// <summary>
    /// Detaches the calling thread from the pipeline, returning <see langword="true"/> only when this caller
    /// destroyed the shared stage barriers (always <see langword="true"/> for <c>thread_scope_thread</c>).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Drops the calling thread from the stage barriers of its side, as <c>arrive_and_drop()</c> does, so the
    /// remaining participants proceed without it. Then decrements the shared state reference count (warp-coalesced
    /// in CUDA) and destroys stage barriers only on the last caller.
    /// </para>
    /// <para>
    /// A device may differ: the guide says that the remaining threads proceed normally, but <c>quit()</c> in NVIDIA/cccl
    /// <c>c84e972</c> only decrements the count. There, threads that go on using the stages can wait for ever.
    /// </para>
    /// <para>Result: exact reference-count destruction semantics.</para>
    /// <para>
    /// Source: CUDA Programming Guide, 4.12.5, "Early Exit"; the reference count from NVIDIA/cccl
    /// <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>.
    /// </para>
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

        return PipelineSharedRuntime.Get(_runtimeId).Quit(_role, _isUnified, _head, _tail);
    }

    internal void WaitPrior(int prior)
    {
        if (prior < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(prior), prior, "Prior stage count cannot be negative.");
        }

        EnsureActiveConsumer();
        if (!IsThreadScope)
        {
            throw new InvalidOperationException("cuda::pipeline_consumer_wait_prior takes only a pipeline of thread_scope_thread.");
        }

        Interlocked.MemoryBarrier();
        _tail = Math.Max(_tail, _head - 1 - prior);
        _waitedCount++;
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
