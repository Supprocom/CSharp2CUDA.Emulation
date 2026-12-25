using System.Numerics;

namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class Cuda
{
    /// <summary>Atomically adds val to the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static int atomicAdd(ref int address, int val) =>
        Interlocked.Add(ref address, val) - val;

    /// <summary>Atomically adds val to the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static uint atomicAdd(ref uint address, uint val) =>
        Interlocked.Add(ref address, val) - val;

    /// <summary>Atomically adds val to the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static ulong atomicAdd(ref ulong address, ulong val) =>
        Interlocked.Add(ref address, val) - val;

    /// <summary>Atomically subtracts val from the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicSub")]
    public static int atomicSub(ref int address, int val) =>
        Interlocked.Add(ref address, -val) + val;

    /// <summary>Atomically subtracts val from the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicSub")]
    public static uint atomicSub(ref uint address, uint val) =>
        Interlocked.Add(ref address, 0U - val) + val;

    /// <summary>Atomically stores val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch")]
    public static int atomicExch(ref int address, int val) =>
        Interlocked.Exchange(ref address, val);

    /// <summary>Atomically stores val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch")]
    public static uint atomicExch(ref uint address, uint val) =>
        Interlocked.Exchange(ref address, val);

    /// <summary>Atomically stores val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch")]
    public static ulong atomicExch(ref ulong address, ulong val) =>
        Interlocked.Exchange(ref address, val);

    /// <summary>Atomically stores val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch")]
    public static float atomicExch(ref float address, float val) =>
        Interlocked.Exchange(ref address, val);

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin")]
    public static int atomicMin(ref int address, int val) =>
        Update(ref address, val, static (old, val) => Math.Min(old, val));

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin")]
    public static uint atomicMin(ref uint address, uint val) =>
        Update(ref address, val, static (old, val) => Math.Min(old, val));

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin")]
    public static ulong atomicMin(ref ulong address, ulong val) =>
        Update(ref address, val, static (old, val) => Math.Min(old, val));

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin")]
    public static long atomicMin(ref long address, long val) =>
        Update(ref address, val, static (old, val) => Math.Min(old, val));

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax")]
    public static int atomicMax(ref int address, int val) =>
        Update(ref address, val, static (old, val) => Math.Max(old, val));

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax")]
    public static uint atomicMax(ref uint address, uint val) =>
        Update(ref address, val, static (old, val) => Math.Max(old, val));

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax")]
    public static ulong atomicMax(ref ulong address, ulong val) =>
        Update(ref address, val, static (old, val) => Math.Max(old, val));

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax")]
    public static long atomicMax(ref long address, long val) =>
        Update(ref address, val, static (old, val) => Math.Max(old, val));

    /// <summary>Atomically stores 0 if the value is at least val, else the value plus 1, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicInc")]
    public static uint atomicInc(ref uint address, uint val) =>
        Update(ref address, val, static (old, val) => old >= val ? 0 : old + 1);

    /// <summary>Atomically stores val if the value is 0 or above val, else the value minus 1, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicDec")]
    public static uint atomicDec(ref uint address, uint val) =>
        Update(ref address, val, static (old, val) => old == 0 || old > val ? val : old - 1);

    /// <summary>Atomically stores val if the value equals compare, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS")]
    public static int atomicCAS(ref int address, int compare, int val) =>
        Interlocked.CompareExchange(ref address, val, compare);

    /// <summary>Atomically stores val if the value equals compare, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS")]
    public static uint atomicCAS(ref uint address, uint compare, uint val) =>
        Interlocked.CompareExchange(ref address, val, compare);

    /// <summary>Atomically stores val if the value equals compare, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS")]
    public static ulong atomicCAS(ref ulong address, ulong compare, ulong val) =>
        Interlocked.CompareExchange(ref address, val, compare);

    /// <summary>Atomically stores val if the value equals compare, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS")]
    public static ushort atomicCAS(ref ushort address, ushort compare, ushort val) =>
        Interlocked.CompareExchange(ref address, val, compare);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAnd")]
    public static int atomicAnd(ref int address, int val) =>
        Interlocked.And(ref address, val);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicOr")]
    public static int atomicOr(ref int address, int val) =>
        Interlocked.Or(ref address, val);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicXor")]
    public static int atomicXor(ref int address, int val) =>
        Update(ref address, val, static (old, val) => old ^ val);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAnd")]
    public static uint atomicAnd(ref uint address, uint val) =>
        Interlocked.And(ref address, val);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicOr")]
    public static uint atomicOr(ref uint address, uint val) =>
        Interlocked.Or(ref address, val);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicXor")]
    public static uint atomicXor(ref uint address, uint val) =>
        Update(ref address, val, static (old, val) => old ^ val);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAnd")]
    public static ulong atomicAnd(ref ulong address, ulong val) =>
        Interlocked.And(ref address, val);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicOr")]
    public static ulong atomicOr(ref ulong address, ulong val) =>
        Interlocked.Or(ref address, val);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicXor")]
    public static ulong atomicXor(ref ulong address, ulong val) =>
        Update(ref address, val, static (old, val) => old ^ val);

    // For the operations Interlocked has no call for: compute from what was read, and store only if it is still there.
    private static T Update<T>(ref T address, T val, Func<T, T, T> next)
        where T : IBinaryInteger<T>
    {
        var old = address;
        while (true)
        {
            var found = Interlocked.CompareExchange(ref address, next(old, val), old);
            if (found == old)
            {
                return old;
            }

            old = found;
        }
    }
}
