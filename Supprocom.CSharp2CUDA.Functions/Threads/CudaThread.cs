namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>What one CUDA thread of a running launch knows about itself.</summary>
internal sealed class CudaThread(ThreadBlock block, int index, uint3 threadIdx, int globalId)
{
    [ThreadStatic]
    private static CudaThread? _current;

    private readonly object _wake = new();
    private int _signals;

    /// <summary>Gets or sets the CUDA thread that the calling thread runs, if it runs one.</summary>
    public static CudaThread? Running
    {
        get => _current;
        set => _current = value;
    }

    /// <summary>Gets the running CUDA thread. CUDA's built-in variables and calls need one.</summary>
    public static CudaThread Current =>
        _current ?? throw new InvalidOperationException(
            "CUDA's built-in variables, barriers, warp calls and shared memory exist only inside CudaCalls.launch.");

    /// <summary>
    /// Ends the calling thread if it runs in a launch that has stopped, so that a thread that spins on a call
    /// ends too. It does nothing outside a launch.
    /// </summary>
    public static void ThrowIfStopped() => _current?.Block.ThrowIfStopped();

    /// <summary>The location again, after <see cref="ThrowIfStopped"/>.</summary>
    public static ref T Live<T>(ref T location)
    {
        ThrowIfStopped();
        return ref location;
    }

    public ThreadBlock Block { get; } = block;

    /// <summary>Gets the zero-based linear index of this thread within its block.</summary>
    public int Index { get; } = index;

    /// <summary>Gets the zero-based unique index of this thread within the launch runtime.</summary>
    public int GlobalId { get; } = globalId;

    /// <summary>Gets threadIdx as CUDA gives it.</summary>
    public uint3 ThreadIdx { get; } = threadIdx;

    public int Warp { get; } = index / ThreadBlock.WarpSize;

    public int Lane { get; } = index % ThreadBlock.WarpSize;

    /// <summary>Gets or sets whether this thread is still live in the current wave. Guarded by the runtime lock.</summary>
    public bool IsLive { get; set; }

    /// <summary>Gets or sets what the thread waits for. Guarded by the runtime lock.</summary>
    public Meeting? WaitsFor { get; set; }

    /// <summary>Gets or sets the count of <c>thread_block.barrier_arrive</c> calls in the current block wave.</summary>
    public long BlockArriveCount { get; set; }

    /// <summary>Gets or sets whether an unconsumed <c>thread_block</c> arrival token is pending.</summary>
    public bool HasPendingBlockArrive { get; set; }

    /// <summary>Gets or sets the count of <c>cluster_group.barrier_arrive</c> calls in the current cluster wave.</summary>
    public long ClusterArriveCount { get; set; }

    /// <summary>Gets or sets whether an unconsumed <c>cluster_group</c> arrival token is pending.</summary>
    public bool HasPendingClusterArrive { get; set; }

    /// <summary>Gets or sets the count of <c>grid_group.barrier_arrive</c> calls in the current cooperative launch.</summary>
    public long GridArriveCount { get; set; }

    /// <summary>Gets or sets whether an unconsumed <c>grid_group</c> arrival token is pending.</summary>
    public bool HasPendingGridArrive { get; set; }

    /// <summary>Gets or sets the last round in which <see cref="ClusterRuntime.CountMiss"/> counted this thread.</summary>
    public long MissRound { get; set; }

    /// <summary>Ends the thread's wait: it waits for nothing, and its lane no longer counts as waiting.</summary>
    public void Leave()
    {
        WaitsFor = null;
        Block.ClearWaitingLane(this);
    }

    /// <summary>Resets thread state when starting a new block or cluster wave.</summary>
    public void ResetForWave()
    {
        IsLive = true;
        WaitsFor = null;
        BlockArriveCount = 0;
        HasPendingBlockArrive = false;
        ClusterArriveCount = 0;
        HasPendingClusterArrive = false;
        GridArriveCount = 0;
        HasPendingGridArrive = false;
    }

    /// <summary>Blocks until <see cref="Signal"/> has been called. The caller doesn't hold the runtime lock.</summary>
    public void Wait() => _ = Wait(Timeout.Infinite);

    /// <summary>Blocks until <see cref="Signal"/> has been called, and returns whether that was in time.</summary>
    public bool Wait(int milliseconds)
    {
        lock (_wake)
        {
            if (_signals == 0)
            {
                _ = Monitor.Wait(_wake, milliseconds);
            }

            if (_signals == 0)
            {
                return false;
            }

            _signals--;
            return true;
        }
    }

    public void Signal()
    {
        lock (_wake)
        {
            _signals++;
            Monitor.Pulse(_wake);
        }
    }
}
