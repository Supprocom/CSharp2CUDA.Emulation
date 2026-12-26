using System.Numerics;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Atomically adds val to the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static int atomicAdd(ref int address, int val) =>
        Interlocked.Add(ref CudaThread.Live(ref address), val) - val;

    /// <summary>Atomically adds val to the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static uint atomicAdd(ref uint address, uint val) =>
        Interlocked.Add(ref CudaThread.Live(ref address), val) - val;

    /// <summary>Atomically adds val to the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static ulong atomicAdd(ref ulong address, ulong val) =>
        Interlocked.Add(ref CudaThread.Live(ref address), val) - val;

    /// <summary>Atomically subtracts val from the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicSub")]
    public static int atomicSub(ref int address, int val) =>
        Interlocked.Add(ref CudaThread.Live(ref address), -val) + val;

    /// <summary>Atomically subtracts val from the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicSub")]
    public static uint atomicSub(ref uint address, uint val) =>
        Interlocked.Add(ref CudaThread.Live(ref address), 0U - val) + val;

    /// <summary>Atomically stores val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch")]
    public static int atomicExch(ref int address, int val) =>
        Interlocked.Exchange(ref CudaThread.Live(ref address), val);

    /// <summary>Atomically stores val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch")]
    public static uint atomicExch(ref uint address, uint val) =>
        Interlocked.Exchange(ref CudaThread.Live(ref address), val);

    /// <summary>Atomically stores val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch")]
    public static ulong atomicExch(ref ulong address, ulong val) =>
        Interlocked.Exchange(ref CudaThread.Live(ref address), val);

    /// <summary>Atomically stores val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch")]
    public static float atomicExch(ref float address, float val) =>
        Interlocked.Exchange(ref CudaThread.Live(ref address), val);

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin")]
    public static int atomicMin(ref int address, int val) =>
        Update(ref CudaThread.Live(ref address), val, static (old, val) => Math.Min(old, val));

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin")]
    public static uint atomicMin(ref uint address, uint val) =>
        Update(ref CudaThread.Live(ref address), val, static (old, val) => Math.Min(old, val));

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin")]
    public static ulong atomicMin(ref ulong address, ulong val) =>
        Update(ref CudaThread.Live(ref address), val, static (old, val) => Math.Min(old, val));

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin")]
    public static long atomicMin(ref long address, long val) =>
        Update(ref CudaThread.Live(ref address), val, static (old, val) => Math.Min(old, val));

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax")]
    public static int atomicMax(ref int address, int val) =>
        Update(ref CudaThread.Live(ref address), val, static (old, val) => Math.Max(old, val));

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax")]
    public static uint atomicMax(ref uint address, uint val) =>
        Update(ref CudaThread.Live(ref address), val, static (old, val) => Math.Max(old, val));

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax")]
    public static ulong atomicMax(ref ulong address, ulong val) =>
        Update(ref CudaThread.Live(ref address), val, static (old, val) => Math.Max(old, val));

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax")]
    public static long atomicMax(ref long address, long val) =>
        Update(ref CudaThread.Live(ref address), val, static (old, val) => Math.Max(old, val));

    /// <summary>Atomically stores 0 if the value is at least val, else the value plus 1, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicInc")]
    public static uint atomicInc(ref uint address, uint val) =>
        Update(ref CudaThread.Live(ref address), val, static (old, val) => old >= val ? 0 : old + 1);

    /// <summary>Atomically stores val if the value is 0 or above val, else the value minus 1, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicDec")]
    public static uint atomicDec(ref uint address, uint val) =>
        Update(ref CudaThread.Live(ref address), val, static (old, val) => old == 0 || old > val ? val : old - 1);

    /// <summary>Atomically stores val if the value equals compare, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS")]
    public static int atomicCAS(ref int address, int compare, int val) =>
        Interlocked.CompareExchange(ref CudaThread.Live(ref address), val, compare);

    /// <summary>Atomically stores val if the value equals compare, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS")]
    public static uint atomicCAS(ref uint address, uint compare, uint val) =>
        Interlocked.CompareExchange(ref CudaThread.Live(ref address), val, compare);

    /// <summary>Atomically stores val if the value equals compare, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS")]
    public static ulong atomicCAS(ref ulong address, ulong compare, ulong val) =>
        Interlocked.CompareExchange(ref CudaThread.Live(ref address), val, compare);

    /// <summary>Atomically stores val if the value equals compare, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS")]
    public static ushort atomicCAS(ref ushort address, ushort compare, ushort val) =>
        Interlocked.CompareExchange(ref CudaThread.Live(ref address), val, compare);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAnd")]
    public static int atomicAnd(ref int address, int val) =>
        Interlocked.And(ref CudaThread.Live(ref address), val);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicOr")]
    public static int atomicOr(ref int address, int val) =>
        Interlocked.Or(ref CudaThread.Live(ref address), val);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicXor")]
    public static int atomicXor(ref int address, int val) =>
        Update(ref CudaThread.Live(ref address), val, static (old, val) => old ^ val);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAnd")]
    public static uint atomicAnd(ref uint address, uint val) =>
        Interlocked.And(ref CudaThread.Live(ref address), val);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicOr")]
    public static uint atomicOr(ref uint address, uint val) =>
        Interlocked.Or(ref CudaThread.Live(ref address), val);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicXor")]
    public static uint atomicXor(ref uint address, uint val) =>
        Update(ref CudaThread.Live(ref address), val, static (old, val) => old ^ val);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAnd")]
    public static ulong atomicAnd(ref ulong address, ulong val) =>
        Interlocked.And(ref CudaThread.Live(ref address), val);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicOr")]
    public static ulong atomicOr(ref ulong address, ulong val) =>
        Interlocked.Or(ref CudaThread.Live(ref address), val);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicXor")]
    public static ulong atomicXor(ref ulong address, ulong val) =>
        Update(ref CudaThread.Live(ref address), val, static (old, val) => old ^ val);

    /// <summary>The same as atomicAdd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAdd_block")]
    public static int atomicAdd_block(ref int address, int val) =>
        atomicAdd(ref address, val);

    /// <summary>The same as atomicAdd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAdd_system")]
    public static int atomicAdd_system(ref int address, int val) =>
        atomicAdd(ref address, val);

    /// <summary>The same as atomicAdd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAdd_block")]
    public static uint atomicAdd_block(ref uint address, uint val) =>
        atomicAdd(ref address, val);

    /// <summary>The same as atomicAdd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAdd_system")]
    public static uint atomicAdd_system(ref uint address, uint val) =>
        atomicAdd(ref address, val);

    /// <summary>The same as atomicAdd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAdd_block")]
    public static ulong atomicAdd_block(ref ulong address, ulong val) =>
        atomicAdd(ref address, val);

    /// <summary>The same as atomicAdd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAdd_system")]
    public static ulong atomicAdd_system(ref ulong address, ulong val) =>
        atomicAdd(ref address, val);

    /// <summary>The same as atomicSub: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicSub_block")]
    public static int atomicSub_block(ref int address, int val) =>
        atomicSub(ref address, val);

    /// <summary>The same as atomicSub: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicSub_system")]
    public static int atomicSub_system(ref int address, int val) =>
        atomicSub(ref address, val);

    /// <summary>The same as atomicSub: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicSub_block")]
    public static uint atomicSub_block(ref uint address, uint val) =>
        atomicSub(ref address, val);

    /// <summary>The same as atomicSub: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicSub_system")]
    public static uint atomicSub_system(ref uint address, uint val) =>
        atomicSub(ref address, val);

    /// <summary>The same as atomicExch: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch_block")]
    public static int atomicExch_block(ref int address, int val) =>
        atomicExch(ref address, val);

    /// <summary>The same as atomicExch: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch_system")]
    public static int atomicExch_system(ref int address, int val) =>
        atomicExch(ref address, val);

    /// <summary>The same as atomicExch: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch_block")]
    public static uint atomicExch_block(ref uint address, uint val) =>
        atomicExch(ref address, val);

    /// <summary>The same as atomicExch: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch_system")]
    public static uint atomicExch_system(ref uint address, uint val) =>
        atomicExch(ref address, val);

    /// <summary>The same as atomicExch: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch_block")]
    public static ulong atomicExch_block(ref ulong address, ulong val) =>
        atomicExch(ref address, val);

    /// <summary>The same as atomicExch: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch_system")]
    public static ulong atomicExch_system(ref ulong address, ulong val) =>
        atomicExch(ref address, val);

    /// <summary>The same as atomicExch: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch_block")]
    public static float atomicExch_block(ref float address, float val) =>
        atomicExch(ref address, val);

    /// <summary>The same as atomicExch: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicExch_system")]
    public static float atomicExch_system(ref float address, float val) =>
        atomicExch(ref address, val);

    /// <summary>The same as atomicMin: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin_block")]
    public static int atomicMin_block(ref int address, int val) =>
        atomicMin(ref address, val);

    /// <summary>The same as atomicMin: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin_system")]
    public static int atomicMin_system(ref int address, int val) =>
        atomicMin(ref address, val);

    /// <summary>The same as atomicMin: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin_block")]
    public static uint atomicMin_block(ref uint address, uint val) =>
        atomicMin(ref address, val);

    /// <summary>The same as atomicMin: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin_system")]
    public static uint atomicMin_system(ref uint address, uint val) =>
        atomicMin(ref address, val);

    /// <summary>The same as atomicMin: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin_block")]
    public static ulong atomicMin_block(ref ulong address, ulong val) =>
        atomicMin(ref address, val);

    /// <summary>The same as atomicMin: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin_system")]
    public static ulong atomicMin_system(ref ulong address, ulong val) =>
        atomicMin(ref address, val);

    /// <summary>The same as atomicMin: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin_block")]
    public static long atomicMin_block(ref long address, long val) =>
        atomicMin(ref address, val);

    /// <summary>The same as atomicMin: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMin_system")]
    public static long atomicMin_system(ref long address, long val) =>
        atomicMin(ref address, val);

    /// <summary>The same as atomicMax: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax_block")]
    public static int atomicMax_block(ref int address, int val) =>
        atomicMax(ref address, val);

    /// <summary>The same as atomicMax: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax_system")]
    public static int atomicMax_system(ref int address, int val) =>
        atomicMax(ref address, val);

    /// <summary>The same as atomicMax: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax_block")]
    public static uint atomicMax_block(ref uint address, uint val) =>
        atomicMax(ref address, val);

    /// <summary>The same as atomicMax: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax_system")]
    public static uint atomicMax_system(ref uint address, uint val) =>
        atomicMax(ref address, val);

    /// <summary>The same as atomicMax: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax_block")]
    public static ulong atomicMax_block(ref ulong address, ulong val) =>
        atomicMax(ref address, val);

    /// <summary>The same as atomicMax: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax_system")]
    public static ulong atomicMax_system(ref ulong address, ulong val) =>
        atomicMax(ref address, val);

    /// <summary>The same as atomicMax: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax_block")]
    public static long atomicMax_block(ref long address, long val) =>
        atomicMax(ref address, val);

    /// <summary>The same as atomicMax: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicMax_system")]
    public static long atomicMax_system(ref long address, long val) =>
        atomicMax(ref address, val);

    /// <summary>The same as atomicInc: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicInc_block")]
    public static uint atomicInc_block(ref uint address, uint val) =>
        atomicInc(ref address, val);

    /// <summary>The same as atomicInc: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicInc_system")]
    public static uint atomicInc_system(ref uint address, uint val) =>
        atomicInc(ref address, val);

    /// <summary>The same as atomicDec: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicDec_block")]
    public static uint atomicDec_block(ref uint address, uint val) =>
        atomicDec(ref address, val);

    /// <summary>The same as atomicDec: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicDec_system")]
    public static uint atomicDec_system(ref uint address, uint val) =>
        atomicDec(ref address, val);

    /// <summary>The same as atomicCAS: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS_block")]
    public static int atomicCAS_block(ref int address, int compare, int val) =>
        atomicCAS(ref address, compare, val);

    /// <summary>The same as atomicCAS: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS_system")]
    public static int atomicCAS_system(ref int address, int compare, int val) =>
        atomicCAS(ref address, compare, val);

    /// <summary>The same as atomicCAS: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS_block")]
    public static uint atomicCAS_block(ref uint address, uint compare, uint val) =>
        atomicCAS(ref address, compare, val);

    /// <summary>The same as atomicCAS: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS_system")]
    public static uint atomicCAS_system(ref uint address, uint compare, uint val) =>
        atomicCAS(ref address, compare, val);

    /// <summary>The same as atomicCAS: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS_block")]
    public static ulong atomicCAS_block(ref ulong address, ulong compare, ulong val) =>
        atomicCAS(ref address, compare, val);

    /// <summary>The same as atomicCAS: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS_system")]
    public static ulong atomicCAS_system(ref ulong address, ulong compare, ulong val) =>
        atomicCAS(ref address, compare, val);

    /// <summary>The same as atomicCAS: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS_block")]
    public static ushort atomicCAS_block(ref ushort address, ushort compare, ushort val) =>
        atomicCAS(ref address, compare, val);

    /// <summary>The same as atomicCAS: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicCAS_system")]
    public static ushort atomicCAS_system(ref ushort address, ushort compare, ushort val) =>
        atomicCAS(ref address, compare, val);

    /// <summary>The same as atomicAnd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAnd_block")]
    public static int atomicAnd_block(ref int address, int val) =>
        atomicAnd(ref address, val);

    /// <summary>The same as atomicAnd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAnd_system")]
    public static int atomicAnd_system(ref int address, int val) =>
        atomicAnd(ref address, val);

    /// <summary>The same as atomicOr: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicOr_block")]
    public static int atomicOr_block(ref int address, int val) =>
        atomicOr(ref address, val);

    /// <summary>The same as atomicOr: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicOr_system")]
    public static int atomicOr_system(ref int address, int val) =>
        atomicOr(ref address, val);

    /// <summary>The same as atomicXor: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicXor_block")]
    public static int atomicXor_block(ref int address, int val) =>
        atomicXor(ref address, val);

    /// <summary>The same as atomicXor: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicXor_system")]
    public static int atomicXor_system(ref int address, int val) =>
        atomicXor(ref address, val);

    /// <summary>The same as atomicAnd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAnd_block")]
    public static uint atomicAnd_block(ref uint address, uint val) =>
        atomicAnd(ref address, val);

    /// <summary>The same as atomicAnd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAnd_system")]
    public static uint atomicAnd_system(ref uint address, uint val) =>
        atomicAnd(ref address, val);

    /// <summary>The same as atomicOr: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicOr_block")]
    public static uint atomicOr_block(ref uint address, uint val) =>
        atomicOr(ref address, val);

    /// <summary>The same as atomicOr: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicOr_system")]
    public static uint atomicOr_system(ref uint address, uint val) =>
        atomicOr(ref address, val);

    /// <summary>The same as atomicXor: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicXor_block")]
    public static uint atomicXor_block(ref uint address, uint val) =>
        atomicXor(ref address, val);

    /// <summary>The same as atomicXor: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicXor_system")]
    public static uint atomicXor_system(ref uint address, uint val) =>
        atomicXor(ref address, val);

    /// <summary>The same as atomicAnd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAnd_block")]
    public static ulong atomicAnd_block(ref ulong address, ulong val) =>
        atomicAnd(ref address, val);

    /// <summary>The same as atomicAnd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicAnd_system")]
    public static ulong atomicAnd_system(ref ulong address, ulong val) =>
        atomicAnd(ref address, val);

    /// <summary>The same as atomicOr: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicOr_block")]
    public static ulong atomicOr_block(ref ulong address, ulong val) =>
        atomicOr(ref address, val);

    /// <summary>The same as atomicOr: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicOr_system")]
    public static ulong atomicOr_system(ref ulong address, ulong val) =>
        atomicOr(ref address, val);

    /// <summary>The same as atomicXor: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicXor_block")]
    public static ulong atomicXor_block(ref ulong address, ulong val) =>
        atomicXor(ref address, val);

    /// <summary>The same as atomicXor: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions.
    /// </remarks>
    [CudaName("atomicXor_system")]
    public static ulong atomicXor_system(ref ulong address, ulong val) =>
        atomicXor(ref address, val);

    /// <summary>Atomically stores val in a 128-bit location and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions (128-bit atomics, CUDA 12.3+, compute capability 9.x and higher).
    /// Throws <see cref="ArgumentException"/> when <typeparamref name="T"/> is not 16 bytes wide.
    /// There is no <c>_system</c> overload for 128-bit <c>atomicExch</c> in CUDA.
    /// </remarks>
    [CudaName("atomicExch")]
    public static T atomicExch<T>(ref T address, T val)
        where T : unmanaged
    {
        if (Unsafe.SizeOf<T>() != Unsafe.SizeOf<UInt128>())
        {
            throw new ArgumentException(
                $"128-bit atomic requires a {Unsafe.SizeOf<UInt128>()}-byte type, not {typeof(T)} ({Unsafe.SizeOf<T>()} bytes).",
                nameof(address));
        }

        return Atomic128.Exchange(ref address, val);
    }

    /// <summary>The same as 128-bit atomicExch: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions (128-bit atomics, CUDA 12.3+, compute capability 9.x and higher).
    /// Throws <see cref="ArgumentException"/> when <typeparamref name="T"/> is not 16 bytes wide.
    /// There is no <c>_system</c> overload for 128-bit <c>atomicExch</c> in CUDA.
    /// </remarks>
    [CudaName("atomicExch_block")]
    public static T atomicExch_block<T>(ref T address, T val)
        where T : unmanaged =>
        atomicExch(ref address, val);

    /// <summary>Atomically stores val in a 128-bit location if its bits equal compare, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions (128-bit atomics, CUDA 12.3+, compute capability 9.x and higher).
    /// Throws <see cref="ArgumentException"/> when <typeparamref name="T"/> is not 16 bytes wide.
    /// Comparison is bitwise, so identical bit patterns match including NaN payloads.
    /// There is no <c>_system</c> overload for 128-bit <c>atomicCAS</c> in CUDA.
    /// </remarks>
    [CudaName("atomicCAS")]
    public static T atomicCAS<T>(ref T address, T compare, T val)
        where T : unmanaged
    {
        if (Unsafe.SizeOf<T>() != Unsafe.SizeOf<UInt128>())
        {
            throw new ArgumentException(
                $"128-bit atomic requires a {Unsafe.SizeOf<UInt128>()}-byte type, not {typeof(T)} ({Unsafe.SizeOf<T>()} bytes).",
                nameof(address));
        }

        return Atomic128.CompareExchange(ref address, compare, val);
    }

    /// <summary>The same as 128-bit atomicCAS: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, Legacy Atomic Functions (128-bit atomics, CUDA 12.3+, compute capability 9.x and higher).
    /// Throws <see cref="ArgumentException"/> when <typeparamref name="T"/> is not 16 bytes wide.
    /// Comparison is bitwise, so identical bit patterns match including NaN payloads.
    /// There is no <c>_system</c> overload for 128-bit <c>atomicCAS</c> in CUDA.
    /// </remarks>
    [CudaName("atomicCAS_block")]
    public static T atomicCAS_block<T>(ref T address, T compare, T val)
        where T : unmanaged =>
        atomicCAS(ref address, compare, val);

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
