using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaCalls
{
    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static bool __ldg(ref bool address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static sbyte __ldg(ref sbyte address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static byte __ldg(ref byte address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static short __ldg(ref short address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static ushort __ldg(ref ushort address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static int __ldg(ref int address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static uint __ldg(ref uint address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static CLong __ldg(ref CLong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static CULong __ldg(ref CULong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static long __ldg(ref long address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static ulong __ldg(ref ulong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static float __ldg(ref float address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static double __ldg(ref double address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static char1 __ldg(ref char1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static char2 __ldg(ref char2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static char4 __ldg(ref char4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static uchar1 __ldg(ref uchar1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static uchar2 __ldg(ref uchar2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static uchar4 __ldg(ref uchar4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static short1 __ldg(ref short1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static short2 __ldg(ref short2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static short4 __ldg(ref short4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static ushort1 __ldg(ref ushort1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static ushort2 __ldg(ref ushort2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static ushort4 __ldg(ref ushort4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static int1 __ldg(ref int1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static int2 __ldg(ref int2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static int4 __ldg(ref int4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static uint1 __ldg(ref uint1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static uint2 __ldg(ref uint2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static uint4 __ldg(ref uint4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static longlong1 __ldg(ref longlong1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static longlong2 __ldg(ref longlong2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static longlong4 __ldg(ref longlong4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static ulonglong1 __ldg(ref ulonglong1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static ulonglong2 __ldg(ref ulonglong2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static ulonglong4 __ldg(ref ulonglong4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static float1 __ldg(ref float1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static float2 __ldg(ref float2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static float4 __ldg(ref float4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static double1 __ldg(ref double1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static double2 __ldg(ref double2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function".</para>
    /// </remarks>
    [CudaName("__ldg")]
    public static double4 __ldg(ref double4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static bool __ldcg(ref bool address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static sbyte __ldcg(ref sbyte address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static byte __ldcg(ref byte address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static short __ldcg(ref short address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static ushort __ldcg(ref ushort address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static int __ldcg(ref int address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static uint __ldcg(ref uint address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static CLong __ldcg(ref CLong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static CULong __ldcg(ref CULong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static long __ldcg(ref long address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static ulong __ldcg(ref ulong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static float __ldcg(ref float address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static double __ldcg(ref double address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static char1 __ldcg(ref char1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static char2 __ldcg(ref char2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static char4 __ldcg(ref char4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static uchar1 __ldcg(ref uchar1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static uchar2 __ldcg(ref uchar2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static uchar4 __ldcg(ref uchar4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static short1 __ldcg(ref short1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static short2 __ldcg(ref short2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static short4 __ldcg(ref short4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static ushort1 __ldcg(ref ushort1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static ushort2 __ldcg(ref ushort2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static ushort4 __ldcg(ref ushort4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static int1 __ldcg(ref int1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static int2 __ldcg(ref int2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static int4 __ldcg(ref int4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static uint1 __ldcg(ref uint1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static uint2 __ldcg(ref uint2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static uint4 __ldcg(ref uint4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static longlong1 __ldcg(ref longlong1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static longlong2 __ldcg(ref longlong2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static longlong4 __ldcg(ref longlong4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static ulonglong1 __ldcg(ref ulonglong1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static ulonglong2 __ldcg(ref ulonglong2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static ulonglong4 __ldcg(ref ulonglong4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static float1 __ldcg(ref float1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static float2 __ldcg(ref float2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static float4 __ldcg(ref float4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static double1 __ldcg(ref double1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static double2 __ldcg(ref double2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcg")]
    public static double4 __ldcg(ref double4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static bool __ldca(ref bool address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static sbyte __ldca(ref sbyte address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static byte __ldca(ref byte address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static short __ldca(ref short address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static ushort __ldca(ref ushort address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static int __ldca(ref int address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static uint __ldca(ref uint address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static CLong __ldca(ref CLong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static CULong __ldca(ref CULong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static long __ldca(ref long address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static ulong __ldca(ref ulong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static float __ldca(ref float address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static double __ldca(ref double address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static char1 __ldca(ref char1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static char2 __ldca(ref char2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static char4 __ldca(ref char4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static uchar1 __ldca(ref uchar1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static uchar2 __ldca(ref uchar2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static uchar4 __ldca(ref uchar4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static short1 __ldca(ref short1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static short2 __ldca(ref short2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static short4 __ldca(ref short4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static ushort1 __ldca(ref ushort1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static ushort2 __ldca(ref ushort2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static ushort4 __ldca(ref ushort4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static int1 __ldca(ref int1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static int2 __ldca(ref int2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static int4 __ldca(ref int4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static uint1 __ldca(ref uint1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static uint2 __ldca(ref uint2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static uint4 __ldca(ref uint4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static longlong1 __ldca(ref longlong1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static longlong2 __ldca(ref longlong2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static longlong4 __ldca(ref longlong4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static ulonglong1 __ldca(ref ulonglong1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static ulonglong2 __ldca(ref ulonglong2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static ulonglong4 __ldca(ref ulonglong4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static float1 __ldca(ref float1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static float2 __ldca(ref float2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static float4 __ldca(ref float4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static double1 __ldca(ref double1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static double2 __ldca(ref double2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldca")]
    public static double4 __ldca(ref double4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static bool __ldcs(ref bool address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static sbyte __ldcs(ref sbyte address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static byte __ldcs(ref byte address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static short __ldcs(ref short address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static ushort __ldcs(ref ushort address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static int __ldcs(ref int address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static uint __ldcs(ref uint address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static CLong __ldcs(ref CLong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static CULong __ldcs(ref CULong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static long __ldcs(ref long address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static ulong __ldcs(ref ulong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static float __ldcs(ref float address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static double __ldcs(ref double address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static char1 __ldcs(ref char1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static char2 __ldcs(ref char2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static char4 __ldcs(ref char4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static uchar1 __ldcs(ref uchar1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static uchar2 __ldcs(ref uchar2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static uchar4 __ldcs(ref uchar4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static short1 __ldcs(ref short1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static short2 __ldcs(ref short2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static short4 __ldcs(ref short4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static ushort1 __ldcs(ref ushort1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static ushort2 __ldcs(ref ushort2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static ushort4 __ldcs(ref ushort4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static int1 __ldcs(ref int1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static int2 __ldcs(ref int2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static int4 __ldcs(ref int4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static uint1 __ldcs(ref uint1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static uint2 __ldcs(ref uint2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static uint4 __ldcs(ref uint4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static longlong1 __ldcs(ref longlong1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static longlong2 __ldcs(ref longlong2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static longlong4 __ldcs(ref longlong4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static ulonglong1 __ldcs(ref ulonglong1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static ulonglong2 __ldcs(ref ulonglong2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static ulonglong4 __ldcs(ref ulonglong4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static float1 __ldcs(ref float1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static float2 __ldcs(ref float2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static float4 __ldcs(ref float4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static double1 __ldcs(ref double1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static double2 __ldcs(ref double2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcs")]
    public static double4 __ldcs(ref double4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static bool __ldlu(ref bool address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static sbyte __ldlu(ref sbyte address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static byte __ldlu(ref byte address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static short __ldlu(ref short address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static ushort __ldlu(ref ushort address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static int __ldlu(ref int address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static uint __ldlu(ref uint address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static CLong __ldlu(ref CLong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static CULong __ldlu(ref CULong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static long __ldlu(ref long address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static ulong __ldlu(ref ulong address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static float __ldlu(ref float address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static double __ldlu(ref double address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static char1 __ldlu(ref char1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static char2 __ldlu(ref char2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static char4 __ldlu(ref char4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static uchar1 __ldlu(ref uchar1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static uchar2 __ldlu(ref uchar2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static uchar4 __ldlu(ref uchar4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static short1 __ldlu(ref short1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static short2 __ldlu(ref short2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static short4 __ldlu(ref short4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static ushort1 __ldlu(ref ushort1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static ushort2 __ldlu(ref ushort2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static ushort4 __ldlu(ref ushort4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static int1 __ldlu(ref int1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static int2 __ldlu(ref int2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static int4 __ldlu(ref int4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static uint1 __ldlu(ref uint1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static uint2 __ldlu(ref uint2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static uint4 __ldlu(ref uint4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static longlong1 __ldlu(ref longlong1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static longlong2 __ldlu(ref longlong2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static longlong4 __ldlu(ref longlong4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static ulonglong1 __ldlu(ref ulonglong1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static ulonglong2 __ldlu(ref ulonglong2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static ulonglong4 __ldlu(ref ulonglong4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static float1 __ldlu(ref float1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static float2 __ldlu(ref float2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static float4 __ldlu(ref float4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static double1 __ldlu(ref double1 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static double2 __ldlu(ref double2 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldlu")]
    public static double4 __ldlu(ref double4 address) => CudaThread.Live(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile read via Volatile.Read with acquire ordering and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static bool __ldcv(ref bool address) => Volatile.Read(ref CudaThread.Live(ref address));

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile read via Volatile.Read with acquire ordering and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static sbyte __ldcv(ref sbyte address) => Volatile.Read(ref CudaThread.Live(ref address));

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile read via Volatile.Read with acquire ordering and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static byte __ldcv(ref byte address) => Volatile.Read(ref CudaThread.Live(ref address));

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile read via Volatile.Read with acquire ordering and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static short __ldcv(ref short address) => Volatile.Read(ref CudaThread.Live(ref address));

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile read via Volatile.Read with acquire ordering and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static ushort __ldcv(ref ushort address) => Volatile.Read(ref CudaThread.Live(ref address));

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile read via Volatile.Read with acquire ordering and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static int __ldcv(ref int address) => Volatile.Read(ref CudaThread.Live(ref address));

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile read via Volatile.Read with acquire ordering and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static uint __ldcv(ref uint address) => Volatile.Read(ref CudaThread.Live(ref address));

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static CLong __ldcv(ref CLong address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static CULong __ldcv(ref CULong address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile read via Volatile.Read with acquire ordering and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static long __ldcv(ref long address) => Volatile.Read(ref CudaThread.Live(ref address));

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile read via Volatile.Read with acquire ordering and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static ulong __ldcv(ref ulong address) => Volatile.Read(ref CudaThread.Live(ref address));

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile read via Volatile.Read with acquire ordering and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static float __ldcv(ref float address) => Volatile.Read(ref CudaThread.Live(ref address));

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile read via Volatile.Read with acquire ordering and stops if the launch has failed.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static double __ldcv(ref double address) => Volatile.Read(ref CudaThread.Live(ref address));

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static char1 __ldcv(ref char1 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static char2 __ldcv(ref char2 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static char4 __ldcv(ref char4 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static uchar1 __ldcv(ref uchar1 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static uchar2 __ldcv(ref uchar2 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static uchar4 __ldcv(ref uchar4 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static short1 __ldcv(ref short1 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static short2 __ldcv(ref short2 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static short4 __ldcv(ref short4 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static ushort1 __ldcv(ref ushort1 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static ushort2 __ldcv(ref ushort2 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static ushort4 __ldcv(ref ushort4 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static int1 __ldcv(ref int1 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static int2 __ldcv(ref int2 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static int4 __ldcv(ref int4 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static uint1 __ldcv(ref uint1 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static uint2 __ldcv(ref uint2 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static uint4 __ldcv(ref uint4 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static longlong1 __ldcv(ref longlong1 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static longlong2 __ldcv(ref longlong2 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static longlong4 __ldcv(ref longlong4 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static ulonglong1 __ldcv(ref ulonglong1 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static ulonglong2 __ldcv(ref ulonglong2 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static ulonglong4 __ldcv(ref ulonglong4 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static float1 __ldcv(ref float1 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static float2 __ldcv(ref float2 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static float4 __ldcv(ref float4 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static double1 __ldcv(ref double1 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static double2 __ldcv(ref double2 address) => LoadVolatile(ref address);

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this reads directly from memory between full memory barriers (Interlocked.MemoryBarrier) and stops if the launch has failed. Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__ldcv")]
    public static double4 __ldcv(ref double4 address) => LoadVolatile(ref address);

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref bool address, bool value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref sbyte address, sbyte value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref byte address, byte value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref short address, short value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref ushort address, ushort value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref int address, int value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref uint address, uint value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref CLong address, CLong value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref CULong address, CULong value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref long address, long value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref ulong address, ulong value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref float address, float value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref double address, double value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref char1 address, char1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref char2 address, char2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref char4 address, char4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref uchar1 address, uchar1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref uchar2 address, uchar2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref uchar4 address, uchar4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref short1 address, short1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref short2 address, short2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref short4 address, short4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref ushort1 address, ushort1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref ushort2 address, ushort2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref ushort4 address, ushort4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref int1 address, int1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref int2 address, int2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref int4 address, int4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref uint1 address, uint1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref uint2 address, uint2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref uint4 address, uint4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref longlong1 address, longlong1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref longlong2 address, longlong2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref longlong4 address, longlong4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref ulonglong1 address, ulonglong1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref ulonglong2 address, ulonglong2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref ulonglong4 address, ulonglong4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref float1 address, float1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref float2 address, float2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref float4 address, float4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref double1 address, double1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref double2 address, double2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwb")]
    public static void __stwb(ref double4 address, double4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref bool address, bool value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref sbyte address, sbyte value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref byte address, byte value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref short address, short value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref ushort address, ushort value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref int address, int value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref uint address, uint value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref CLong address, CLong value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref CULong address, CULong value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref long address, long value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref ulong address, ulong value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref float address, float value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref double address, double value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref char1 address, char1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref char2 address, char2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref char4 address, char4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref uchar1 address, uchar1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref uchar2 address, uchar2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref uchar4 address, uchar4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref short1 address, short1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref short2 address, short2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref short4 address, short4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref ushort1 address, ushort1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref ushort2 address, ushort2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref ushort4 address, ushort4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref int1 address, int1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref int2 address, int2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref int4 address, int4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref uint1 address, uint1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref uint2 address, uint2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref uint4 address, uint4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref longlong1 address, longlong1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref longlong2 address, longlong2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref longlong4 address, longlong4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref ulonglong1 address, ulonglong1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref ulonglong2 address, ulonglong2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref ulonglong4 address, ulonglong4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref float1 address, float1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref float2 address, float2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref float4 address, float4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref double1 address, double1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref double2 address, double2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcg")]
    public static void __stcg(ref double4 address, double4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref bool address, bool value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref sbyte address, sbyte value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref byte address, byte value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref short address, short value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref ushort address, ushort value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref int address, int value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref uint address, uint value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref CLong address, CLong value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref CULong address, CULong value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref long address, long value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref ulong address, ulong value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref float address, float value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref double address, double value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref char1 address, char1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref char2 address, char2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref char4 address, char4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref uchar1 address, uchar1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref uchar2 address, uchar2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref uchar4 address, uchar4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref short1 address, short1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref short2 address, short2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref short4 address, short4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref ushort1 address, ushort1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref ushort2 address, ushort2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref ushort4 address, ushort4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref int1 address, int1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref int2 address, int2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref int4 address, int4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref uint1 address, uint1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref uint2 address, uint2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref uint4 address, uint4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref longlong1 address, longlong1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref longlong2 address, longlong2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref longlong4 address, longlong4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref ulonglong1 address, ulonglong1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref ulonglong2 address, ulonglong2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref ulonglong4 address, ulonglong4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref float1 address, float1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref float2 address, float2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref float4 address, float4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref double1 address, double1 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref double2 address, double2 value) => address = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stcs")]
    public static void __stcs(ref double4 address, double4 value) => address = value;

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile write via Volatile.Write with release ordering.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref bool address, bool value) => Volatile.Write(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile write via Volatile.Write with release ordering.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref sbyte address, sbyte value) => Volatile.Write(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile write via Volatile.Write with release ordering.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref byte address, byte value) => Volatile.Write(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile write via Volatile.Write with release ordering.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref short address, short value) => Volatile.Write(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile write via Volatile.Write with release ordering.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref ushort address, ushort value) => Volatile.Write(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile write via Volatile.Write with release ordering.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref int address, int value) => Volatile.Write(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile write via Volatile.Write with release ordering.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref uint address, uint value) => Volatile.Write(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier).</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref CLong address, CLong value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier).</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref CULong address, CULong value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile write via Volatile.Write with release ordering.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref long address, long value) => Volatile.Write(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile write via Volatile.Write with release ordering.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref ulong address, ulong value) => Volatile.Write(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile write via Volatile.Write with release ordering.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref float address, float value) => Volatile.Write(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a volatile write via Volatile.Write with release ordering.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref double address, double value) => Volatile.Write(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref char1 address, char1 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref char2 address, char2 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref char4 address, char4 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref uchar1 address, uchar1 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref uchar2 address, uchar2 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref uchar4 address, uchar4 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref short1 address, short1 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref short2 address, short2 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref short4 address, short4 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref ushort1 address, ushort1 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref ushort2 address, ushort2 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref ushort4 address, ushort4 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref int1 address, int1 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref int2 address, int2 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref int4 address, int4 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref uint1 address, uint1 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref uint2 address, uint2 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref uint4 address, uint4 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref longlong1 address, longlong1 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref longlong2 address, longlong2 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref longlong4 address, longlong4 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref ulonglong1 address, ulonglong1 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref ulonglong2 address, ulonglong2 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref ulonglong4 address, ulonglong4 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref float1 address, float1 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref float2 address, float2 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref float4 address, float4 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref double1 address, double1 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref double2 address, double2 value) => StoreVolatile(ref address, value);

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this writes directly to memory between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints".</para>
    /// </remarks>
    [CudaName("__stwt")]
    public static void __stwt(ref double4 address, double4 value) => StoreVolatile(ref address, value);

    private static T LoadVolatile<T>(ref T address)
        where T : struct
    {
        ref readonly var target = ref CudaThread.Live(ref address);
        Interlocked.MemoryBarrier();
        var value = target;
        Interlocked.MemoryBarrier();
        return value;
    }

    private static void StoreVolatile<T>(ref T address, T value)
        where T : struct
    {
        Interlocked.MemoryBarrier();
        address = value;
        Interlocked.MemoryBarrier();
    }
}
