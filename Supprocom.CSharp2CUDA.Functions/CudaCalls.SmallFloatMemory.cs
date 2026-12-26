namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    private const int PairHighShift = sizeof(ushort) * 8;

    /// <summary>Loads a half value from memory through the read-only data cache, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static Half __ldg(ref Half address) => CudaThread.Live(ref address);

    /// <summary>Loads a Half2 value from memory through the read-only data cache, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static Half2 __ldg(ref Half2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a bfloat16 value from memory through the read-only data cache, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static BFloat16 __ldg(ref BFloat16 address) => CudaThread.Live(ref address);

    /// <summary>Loads a BFloat16x2 value from memory through the read-only data cache, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static BFloat16x2 __ldg(ref BFloat16x2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a half value from memory with the cache-global hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static Half __ldcg(ref Half address) => CudaThread.Live(ref address);

    /// <summary>Loads a Half2 value from memory with the cache-global hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static Half2 __ldcg(ref Half2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a bfloat16 value from memory with the cache-global hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static BFloat16 __ldcg(ref BFloat16 address) => CudaThread.Live(ref address);

    /// <summary>Loads a BFloat16x2 value from memory with the cache-global hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static BFloat16x2 __ldcg(ref BFloat16x2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a half value from memory with the cache-at-all-levels hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static Half __ldca(ref Half address) => CudaThread.Live(ref address);

    /// <summary>Loads a Half2 value from memory with the cache-at-all-levels hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static Half2 __ldca(ref Half2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a bfloat16 value from memory with the cache-at-all-levels hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static BFloat16 __ldca(ref BFloat16 address) => CudaThread.Live(ref address);

    /// <summary>Loads a BFloat16x2 value from memory with the cache-at-all-levels hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static BFloat16x2 __ldca(ref BFloat16x2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a half value from memory with the cache-streaming hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static Half __ldcs(ref Half address) => CudaThread.Live(ref address);

    /// <summary>Loads a Half2 value from memory with the cache-streaming hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static Half2 __ldcs(ref Half2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a bfloat16 value from memory with the cache-streaming hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static BFloat16 __ldcs(ref BFloat16 address) => CudaThread.Live(ref address);

    /// <summary>Loads a BFloat16x2 value from memory with the cache-streaming hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static BFloat16x2 __ldcs(ref BFloat16x2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a half value from memory with the last-use hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static Half __ldlu(ref Half address) => CudaThread.Live(ref address);

    /// <summary>Loads a Half2 value from memory with the last-use hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static Half2 __ldlu(ref Half2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a bfloat16 value from memory with the last-use hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static BFloat16 __ldlu(ref BFloat16 address) => CudaThread.Live(ref address);

    /// <summary>Loads a BFloat16x2 value from memory with the last-use hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static BFloat16x2 __ldlu(ref BFloat16x2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a half value from memory as volatile, ignoring cached values and preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile read via Volatile.Read with acquire ordering on the underlying 16-bit storage and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static Half __ldcv(ref Half address) =>
        BitConverter.UInt16BitsToHalf(Volatile.Read(ref AtomicBits.As<Half, ushort>(ref CudaThread.Live(ref address))));

    /// <summary>Loads a Half2 value from memory as volatile, ignoring cached values and preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static Half2 __ldcv(ref Half2 address) => LoadVolatile(ref address);

    /// <summary>Loads a bfloat16 value from memory as volatile, ignoring cached values and preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile read via Volatile.Read with acquire ordering on the underlying 16-bit storage and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static BFloat16 __ldcv(ref BFloat16 address) =>
        new(Volatile.Read(ref AtomicBits.As<BFloat16, ushort>(ref CudaThread.Live(ref address))));

    /// <summary>Loads a BFloat16x2 value from memory as volatile, ignoring cached values and preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static BFloat16x2 __ldcv(ref BFloat16x2 address) => LoadVolatile(ref address);

    /// <summary>Stores a half value to memory with the cache-write-back hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref Half address, Half value) => address = value;

    /// <summary>Stores a Half2 value to memory with the cache-write-back hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref Half2 address, Half2 value) => address = value;

    /// <summary>Stores a bfloat16 value to memory with the cache-write-back hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref BFloat16 address, BFloat16 value) => address = value;

    /// <summary>Stores a BFloat16x2 value to memory with the cache-write-back hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref BFloat16x2 address, BFloat16x2 value) => address = value;

    /// <summary>Stores a half value to memory with the cache-global hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref Half address, Half value) => address = value;

    /// <summary>Stores a Half2 value to memory with the cache-global hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref Half2 address, Half2 value) => address = value;

    /// <summary>Stores a bfloat16 value to memory with the cache-global hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref BFloat16 address, BFloat16 value) => address = value;

    /// <summary>Stores a BFloat16x2 value to memory with the cache-global hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref BFloat16x2 address, BFloat16x2 value) => address = value;

    /// <summary>Stores a half value to memory with the cache-streaming hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref Half address, Half value) => address = value;

    /// <summary>Stores a Half2 value to memory with the cache-streaming hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref Half2 address, Half2 value) => address = value;

    /// <summary>Stores a bfloat16 value to memory with the cache-streaming hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref BFloat16 address, BFloat16 value) => address = value;

    /// <summary>Stores a BFloat16x2 value to memory with the cache-streaming hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref BFloat16x2 address, BFloat16x2 value) => address = value;

    /// <summary>Stores a half value to memory with the cache-write-through hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile write via Volatile.Write with release ordering on the underlying 16-bit storage.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref Half address, Half value) =>
        Volatile.Write(ref AtomicBits.As<Half, ushort>(ref address), BitConverter.HalfToUInt16Bits(value));

    /// <summary>Stores a Half2 value to memory with the cache-write-through hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes between full memory barriers (Interlocked.MemoryBarrier).</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref Half2 address, Half2 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a bfloat16 value to memory with the cache-write-through hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile write via Volatile.Write with release ordering on the underlying 16-bit storage.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref BFloat16 address, BFloat16 value) =>
        Volatile.Write(ref AtomicBits.As<BFloat16, ushort>(ref address), value.Bits);

    /// <summary>Stores a BFloat16x2 value to memory with the cache-write-through hint, preserving all bits.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes between full memory barriers (Interlocked.MemoryBarrier).</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref BFloat16x2 address, BFloat16x2 value) => StoreVolatile(ref address, value);

    /// <summary>The half value of lane srcLane % 32, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static Half __shfl_sync(uint mask, Half value, int srcLane) =>
        ShuffleHalf(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The half value of lane srcLane % width of the caller's group of width lanes, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static Half __shfl_sync(uint mask, Half value, int srcLane, int width) =>
        ShuffleHalf(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The half value of the lane delta below the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static Half __shfl_up_sync(uint mask, Half value, uint delta) =>
        ShuffleHalf(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The half value of the lane delta below the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static Half __shfl_up_sync(uint mask, Half value, uint delta, int width) =>
        ShuffleHalf(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The half value of the lane delta above the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static Half __shfl_down_sync(uint mask, Half value, uint delta) =>
        ShuffleHalf(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The half value of the lane delta above the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static Half __shfl_down_sync(uint mask, Half value, uint delta, int width) =>
        ShuffleHalf(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The half value of the lane whose number is the caller's XOR laneMask, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static Half __shfl_xor_sync(uint mask, Half value, int laneMask) =>
        ShuffleHalf(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The half value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static Half __shfl_xor_sync(uint mask, Half value, int laneMask, int width) =>
        ShuffleHalf(Shfl.Xor, mask, value, laneMask, width);

    /// <summary>The Half2 value of lane srcLane % 32, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static Half2 __shfl_sync(uint mask, Half2 value, int srcLane) =>
        ShuffleHalf2(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The Half2 value of lane srcLane % width of the caller's group of width lanes, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static Half2 __shfl_sync(uint mask, Half2 value, int srcLane, int width) =>
        ShuffleHalf2(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The Half2 value of the lane delta below the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static Half2 __shfl_up_sync(uint mask, Half2 value, uint delta) =>
        ShuffleHalf2(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The Half2 value of the lane delta below the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static Half2 __shfl_up_sync(uint mask, Half2 value, uint delta, int width) =>
        ShuffleHalf2(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The Half2 value of the lane delta above the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static Half2 __shfl_down_sync(uint mask, Half2 value, uint delta) =>
        ShuffleHalf2(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The Half2 value of the lane delta above the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static Half2 __shfl_down_sync(uint mask, Half2 value, uint delta, int width) =>
        ShuffleHalf2(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The Half2 value of the lane whose number is the caller's XOR laneMask, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static Half2 __shfl_xor_sync(uint mask, Half2 value, int laneMask) =>
        ShuffleHalf2(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The Half2 value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static Half2 __shfl_xor_sync(uint mask, Half2 value, int laneMask, int width) =>
        ShuffleHalf2(Shfl.Xor, mask, value, laneMask, width);

    /// <summary>The bfloat16 value of lane srcLane % 32, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static BFloat16 __shfl_sync(uint mask, BFloat16 value, int srcLane) =>
        ShuffleBFloat16(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The bfloat16 value of lane srcLane % width of the caller's group of width lanes, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static BFloat16 __shfl_sync(uint mask, BFloat16 value, int srcLane, int width) =>
        ShuffleBFloat16(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The bfloat16 value of the lane delta below the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static BFloat16 __shfl_up_sync(uint mask, BFloat16 value, uint delta) =>
        ShuffleBFloat16(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The bfloat16 value of the lane delta below the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static BFloat16 __shfl_up_sync(uint mask, BFloat16 value, uint delta, int width) =>
        ShuffleBFloat16(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The bfloat16 value of the lane delta above the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static BFloat16 __shfl_down_sync(uint mask, BFloat16 value, uint delta) =>
        ShuffleBFloat16(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The bfloat16 value of the lane delta above the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static BFloat16 __shfl_down_sync(uint mask, BFloat16 value, uint delta, int width) =>
        ShuffleBFloat16(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The bfloat16 value of the lane whose number is the caller's XOR laneMask, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static BFloat16 __shfl_xor_sync(uint mask, BFloat16 value, int laneMask) =>
        ShuffleBFloat16(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The bfloat16 value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static BFloat16 __shfl_xor_sync(uint mask, BFloat16 value, int laneMask, int width) =>
        ShuffleBFloat16(Shfl.Xor, mask, value, laneMask, width);

    /// <summary>The BFloat16x2 value of lane srcLane % 32, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static BFloat16x2 __shfl_sync(uint mask, BFloat16x2 value, int srcLane) =>
        ShuffleBFloat16x2(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The BFloat16x2 value of lane srcLane % width of the caller's group of width lanes, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static BFloat16x2 __shfl_sync(uint mask, BFloat16x2 value, int srcLane, int width) =>
        ShuffleBFloat16x2(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The BFloat16x2 value of the lane delta below the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static BFloat16x2 __shfl_up_sync(uint mask, BFloat16x2 value, uint delta) =>
        ShuffleBFloat16x2(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The BFloat16x2 value of the lane delta below the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static BFloat16x2 __shfl_up_sync(uint mask, BFloat16x2 value, uint delta, int width) =>
        ShuffleBFloat16x2(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The BFloat16x2 value of the lane delta above the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static BFloat16x2 __shfl_down_sync(uint mask, BFloat16x2 value, uint delta) =>
        ShuffleBFloat16x2(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The BFloat16x2 value of the lane delta above the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static BFloat16x2 __shfl_down_sync(uint mask, BFloat16x2 value, uint delta, int width) =>
        ShuffleBFloat16x2(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The BFloat16x2 value of the lane whose number is the caller's XOR laneMask, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static BFloat16x2 __shfl_xor_sync(uint mask, BFloat16x2 value, int laneMask) =>
        ShuffleBFloat16x2(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The BFloat16x2 value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static BFloat16x2 __shfl_xor_sync(uint mask, BFloat16x2 value, int laneMask, int width) =>
        ShuffleBFloat16x2(Shfl.Xor, mask, value, laneMask, width);

    private static Half ShuffleHalf(Shfl mode, uint mask, Half value, int operand, int width) =>
        BitConverter.UInt16BitsToHalf(Shuffle(mode, mask, BitConverter.HalfToUInt16Bits(value), operand, width, nameof(Half)));

    private static Half2 ShuffleHalf2(Shfl mode, uint mask, Half2 value, int operand, int width)
    {
        var packed = BitConverter.HalfToUInt16Bits(value.x) | ((uint)BitConverter.HalfToUInt16Bits(value.y) << PairHighShift);
        var shuffled = Shuffle(mode, mask, packed, operand, width, nameof(Half2));
        return new Half2(
            BitConverter.UInt16BitsToHalf((ushort)shuffled),
            BitConverter.UInt16BitsToHalf((ushort)(shuffled >> PairHighShift)));
    }

    private static BFloat16 ShuffleBFloat16(Shfl mode, uint mask, BFloat16 value, int operand, int width) =>
        new(Shuffle(mode, mask, value.Bits, operand, width, nameof(BFloat16)));

    private static BFloat16x2 ShuffleBFloat16x2(Shfl mode, uint mask, BFloat16x2 value, int operand, int width)
    {
        var packed = value.x.Bits | ((uint)value.y.Bits << PairHighShift);
        var shuffled = Shuffle(mode, mask, packed, operand, width, nameof(BFloat16x2));
        return new BFloat16x2(new BFloat16((ushort)shuffled), new BFloat16((ushort)(shuffled >> PairHighShift)));
    }
}
