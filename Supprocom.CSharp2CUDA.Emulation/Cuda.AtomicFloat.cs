namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class Cuda
{
    /// <summary>Adds val to what is at address, in one atomic step, and returns what was there before.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd; PTX ISA, atom. The sum is rounded to nearest, ties to even.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static double atomicAdd(ref double address, double val)
    {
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
}
