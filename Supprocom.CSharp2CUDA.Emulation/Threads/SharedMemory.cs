namespace Supprocom.CSharp2CUDA.Emulation;

/// <summary>Tells shared memory from other memory, for the calls that behave differently in it.</summary>
internal static class SharedMemory
{
    /// <summary>
    /// Whether the location is in the shared memory of the launch that runs the calling thread; false outside a
    /// launch.
    /// </summary>
    public static bool Contains<T>(ref readonly T location) =>
        CudaThread.Running is { } thread && thread.Block.Shared.Contains(in location);

    /// <summary>
    /// Whether the address is in the shared memory of the launch that runs the calling thread; false outside a
    /// launch.
    /// </summary>
    public static unsafe bool Contains(void* pointer) =>
        CudaThread.Running is { } thread && thread.Block.Shared.Contains((nint)pointer);
}
