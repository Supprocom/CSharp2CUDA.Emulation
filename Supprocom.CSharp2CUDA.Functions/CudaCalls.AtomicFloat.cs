namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Adds val to what is at address, in one atomic step, and returns what was there before.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd and "Atomic Functions Denormals Behavior"; PTX ISA, atom.
    /// The sum is rounded to nearest, ties to even. Whatever -ftz says, on global memory a denormal input or sum
    /// counts as a zero with its sign, and on shared memory denormals are kept.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static float atomicAdd(ref float address, float val)
    {
        CudaThread.ThrowIfStopped();
        var shared = SharedMemory.Contains(ref address);
        var old = Volatile.Read(ref address);
        while (true)
        {
            var sum = shared ? old + val : CudaFloatFtz.__fadd_rn(old, val);

            // CompareExchange compares the bits, so a NaN at address matches itself.
            var found = Interlocked.CompareExchange(ref address, sum, old);
            if (BitConverter.SingleToInt32Bits(found) == BitConverter.SingleToInt32Bits(old))
            {
                return old;
            }

            old = found;
        }
    }

    /// <summary>The same as atomicAdd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd and "Atomic Functions Denormals Behavior"; PTX ISA, atom.
    /// </remarks>
    [CudaName("atomicAdd_block")]
    public static float atomicAdd_block(ref float address, float val) => atomicAdd(ref address, val);

    /// <summary>The same as atomicAdd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd and "Atomic Functions Denormals Behavior"; PTX ISA, atom.
    /// </remarks>
    [CudaName("atomicAdd_system")]
    public static float atomicAdd_system(ref float address, float val) => atomicAdd(ref address, val);

    /// <summary>Adds val to what is at address, in one atomic step, and returns what was there before.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd; PTX ISA, atom. The sum is rounded to nearest, ties to even.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static double atomicAdd(ref double address, double val)
    {
        CudaThread.ThrowIfStopped();
        var old = Volatile.Read(ref address);
        while (true)
        {
            var found = Interlocked.CompareExchange(ref address, old + val, old);
            if (BitConverter.DoubleToInt64Bits(found) == BitConverter.DoubleToInt64Bits(old))
            {
                return old;
            }

            old = found;
        }
    }

    /// <summary>The same as atomicAdd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd; PTX ISA, atom. The sum is rounded to nearest, ties to even.
    /// </remarks>
    [CudaName("atomicAdd_block")]
    public static double atomicAdd_block(ref double address, double val) => atomicAdd(ref address, val);

    /// <summary>The same as atomicAdd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd; PTX ISA, atom. The sum is rounded to nearest, ties to even.
    /// </remarks>
    [CudaName("atomicAdd_system")]
    public static double atomicAdd_system(ref double address, double val) => atomicAdd(ref address, val);
}
