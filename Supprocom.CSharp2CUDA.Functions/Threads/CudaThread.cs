namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>What one CUDA thread of a running launch knows about itself.</summary>
internal sealed class CudaThread(ThreadBlock block, int index, uint3 threadIdx) : IDisposable
{
    [ThreadStatic]
    private static CudaThread? _current;

    private readonly SemaphoreSlim _signal = new(0);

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

    /// <summary>Gets threadIdx as CUDA gives it.</summary>
    public uint3 ThreadIdx { get; } = threadIdx;

    public int Warp { get; } = index / ThreadBlock.WarpSize;

    public int Lane { get; } = index % ThreadBlock.WarpSize;

    /// <summary>Gets or sets what the thread waits for. Only <see cref="Block"/> reads and writes it, under its lock.</summary>
    public Meeting? WaitsFor { get; set; }

    /// <summary>Blocks until <see cref="Signal"/> has been called.</summary>
    public void Wait() => _signal.Wait();

    public void Signal() => _signal.Release();

    public void Dispose() => _signal.Dispose();
}
