namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Tells shared memory from other memory, for the calls that behave differently in it.</summary>
internal static class SharedMemory
{
    /// <summary>
    /// Whether the location is in the shared memory of the calling thread's cluster; false outside a launch.
    /// </summary>
    public static bool Contains<T>(ref readonly T location)
    {
        if (CudaThread.Running is not { } thread)
        {
            return false;
        }

        foreach (var block in thread.Block.ClusterBlocks)
        {
            if (block.Shared.Contains(in location))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Whether the address is in the shared memory of the calling thread's cluster; false outside a launch.
    /// </summary>
    public static unsafe bool Contains(void* pointer)
    {
        if (CudaThread.Running is not { } thread)
        {
            return false;
        }

        var address = (nint)pointer;
        foreach (var block in thread.Block.ClusterBlocks)
        {
            if (block.Shared.Contains(address))
            {
                return true;
            }
        }

        return false;
    }
}
