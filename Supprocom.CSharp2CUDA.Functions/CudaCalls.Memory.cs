using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Loads a value from memory through the read-only data cache.</summary>
    /// <typeparam name="T">The type of the value: one of the accepted types named in the remarks.</typeparam>
    /// <remarks>
    /// <para>On the processor there is no separate read-only data cache, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Read-Only Data Cache Load Function". For Half, Half2, BFloat16 and BFloat16x2 also CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html and group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// <para>Accepted types: bool, sbyte, byte, short, ushort, int, uint, long, ulong, float, double, CLong, CULong, Half, Half2, BFloat16, BFloat16x2, char1, char2, char4, uchar1, uchar2, uchar4, short1, short2, short4, ushort1, ushort2, ushort4, int1, int2, int4, uint1, uint2, uint4, longlong1, longlong2, longlong4, ulonglong1, ulonglong2, ulonglong4, float1, float2, float4, double1, double2, double4.</para>
    /// </remarks>
    /// <exception cref="NotSupportedException"><typeparamref name="T"/> is not an accepted type.</exception>
    [CudaName("__ldg")]
    public static T __ldg<T>(ref T address)
        where T : unmanaged => CudaThread.Live(ref Hinted(ref address));

    /// <summary>Loads a value from memory with the cache-at-all-levels hint.</summary>
    /// <typeparam name="T">The type of the value: one of the accepted types named in the remarks.</typeparam>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints". For Half, Half2, BFloat16 and BFloat16x2 also CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html and group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// <para>Accepted types: bool, sbyte, byte, short, ushort, int, uint, long, ulong, float, double, CLong, CULong, Half, Half2, BFloat16, BFloat16x2, char1, char2, char4, uchar1, uchar2, uchar4, short1, short2, short4, ushort1, ushort2, ushort4, int1, int2, int4, uint1, uint2, uint4, longlong1, longlong2, longlong4, ulonglong1, ulonglong2, ulonglong4, float1, float2, float4, double1, double2, double4.</para>
    /// </remarks>
    /// <exception cref="NotSupportedException"><typeparamref name="T"/> is not an accepted type.</exception>
    [CudaName("__ldca")]
    public static T __ldca<T>(ref T address)
        where T : unmanaged => CudaThread.Live(ref Hinted(ref address));

    /// <summary>Loads a value from memory with the cache-at-global-level hint.</summary>
    /// <typeparam name="T">The type of the value: one of the accepted types named in the remarks.</typeparam>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints". For Half, Half2, BFloat16 and BFloat16x2 also CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html and group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// <para>Accepted types: bool, sbyte, byte, short, ushort, int, uint, long, ulong, float, double, CLong, CULong, Half, Half2, BFloat16, BFloat16x2, char1, char2, char4, uchar1, uchar2, uchar4, short1, short2, short4, ushort1, ushort2, ushort4, int1, int2, int4, uint1, uint2, uint4, longlong1, longlong2, longlong4, ulonglong1, ulonglong2, ulonglong4, float1, float2, float4, double1, double2, double4.</para>
    /// </remarks>
    /// <exception cref="NotSupportedException"><typeparamref name="T"/> is not an accepted type.</exception>
    [CudaName("__ldcg")]
    public static T __ldcg<T>(ref T address)
        where T : unmanaged => CudaThread.Live(ref Hinted(ref address));

    /// <summary>Loads a value from memory with the cache-streaming hint.</summary>
    /// <typeparam name="T">The type of the value: one of the accepted types named in the remarks.</typeparam>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints". For Half, Half2, BFloat16 and BFloat16x2 also CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html and group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// <para>Accepted types: bool, sbyte, byte, short, ushort, int, uint, long, ulong, float, double, CLong, CULong, Half, Half2, BFloat16, BFloat16x2, char1, char2, char4, uchar1, uchar2, uchar4, short1, short2, short4, ushort1, ushort2, ushort4, int1, int2, int4, uint1, uint2, uint4, longlong1, longlong2, longlong4, ulonglong1, ulonglong2, ulonglong4, float1, float2, float4, double1, double2, double4.</para>
    /// </remarks>
    /// <exception cref="NotSupportedException"><typeparamref name="T"/> is not an accepted type.</exception>
    [CudaName("__ldcs")]
    public static T __ldcs<T>(ref T address)
        where T : unmanaged => CudaThread.Live(ref Hinted(ref address));

    /// <summary>Loads a value from memory with the last-use hint.</summary>
    /// <typeparam name="T">The type of the value: one of the accepted types named in the remarks.</typeparam>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this reads directly from memory and stops if the launch has failed.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints". For Half, Half2, BFloat16 and BFloat16x2 also CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html and group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// <para>Accepted types: bool, sbyte, byte, short, ushort, int, uint, long, ulong, float, double, CLong, CULong, Half, Half2, BFloat16, BFloat16x2, char1, char2, char4, uchar1, uchar2, uchar4, short1, short2, short4, ushort1, ushort2, ushort4, int1, int2, int4, uint1, uint2, uint4, longlong1, longlong2, longlong4, ulonglong1, ulonglong2, ulonglong4, float1, float2, float4, double1, double2, double4.</para>
    /// </remarks>
    /// <exception cref="NotSupportedException"><typeparamref name="T"/> is not an accepted type.</exception>
    [CudaName("__ldlu")]
    public static T __ldlu<T>(ref T address)
        where T : unmanaged => CudaThread.Live(ref Hinted(ref address));

    /// <summary>Loads a value from memory as volatile, ignoring cached values.</summary>
    /// <typeparam name="T">The type of the value: one of the accepted types named in the remarks.</typeparam>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a read with acquire ordering and stops if the launch has failed. bool, sbyte, byte, short, ushort, int, uint, long, ulong, float and double are read via Volatile.Read, Half and BFloat16 via Volatile.Read on the underlying 16-bit storage, and every other accepted type between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be read atomically.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Load Functions Using Cache Hints". For Half, Half2, BFloat16 and BFloat16x2 also CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html and group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// <para>Accepted types: bool, sbyte, byte, short, ushort, int, uint, long, ulong, float, double, CLong, CULong, Half, Half2, BFloat16, BFloat16x2, char1, char2, char4, uchar1, uchar2, uchar4, short1, short2, short4, ushort1, ushort2, ushort4, int1, int2, int4, uint1, uint2, uint4, longlong1, longlong2, longlong4, ulonglong1, ulonglong2, ulonglong4, float1, float2, float4, double1, double2, double4.</para>
    /// </remarks>
    /// <exception cref="NotSupportedException"><typeparamref name="T"/> is not an accepted type.</exception>
    [CudaName("__ldcv")]
    public static T __ldcv<T>(ref T address)
        where T : unmanaged => LoadVolatile(ref Hinted(ref address));

    /// <summary>Stores a value to memory with the cache-write-back hint.</summary>
    /// <typeparam name="T">The type of the value: one of the accepted types named in the remarks.</typeparam>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints". For Half, Half2, BFloat16 and BFloat16x2 also CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html and group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// <para>Accepted types: bool, sbyte, byte, short, ushort, int, uint, long, ulong, float, double, CLong, CULong, Half, Half2, BFloat16, BFloat16x2, char1, char2, char4, uchar1, uchar2, uchar4, short1, short2, short4, ushort1, ushort2, ushort4, int1, int2, int4, uint1, uint2, uint4, longlong1, longlong2, longlong4, ulonglong1, ulonglong2, ulonglong4, float1, float2, float4, double1, double2, double4.</para>
    /// </remarks>
    /// <exception cref="NotSupportedException"><typeparamref name="T"/> is not an accepted type.</exception>
    [CudaName("__stwb")]
    public static void __stwb<T>(ref T address, T value)
        where T : unmanaged => Hinted(ref address) = value;

    /// <summary>Stores a value to memory with the cache-at-global-level hint.</summary>
    /// <typeparam name="T">The type of the value: one of the accepted types named in the remarks.</typeparam>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints". For Half, Half2, BFloat16 and BFloat16x2 also CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html and group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// <para>Accepted types: bool, sbyte, byte, short, ushort, int, uint, long, ulong, float, double, CLong, CULong, Half, Half2, BFloat16, BFloat16x2, char1, char2, char4, uchar1, uchar2, uchar4, short1, short2, short4, ushort1, ushort2, ushort4, int1, int2, int4, uint1, uint2, uint4, longlong1, longlong2, longlong4, ulonglong1, ulonglong2, ulonglong4, float1, float2, float4, double1, double2, double4.</para>
    /// </remarks>
    /// <exception cref="NotSupportedException"><typeparamref name="T"/> is not an accepted type.</exception>
    [CudaName("__stcg")]
    public static void __stcg<T>(ref T address, T value)
        where T : unmanaged => Hinted(ref address) = value;

    /// <summary>Stores a value to memory with the cache-streaming hint.</summary>
    /// <typeparam name="T">The type of the value: one of the accepted types named in the remarks.</typeparam>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy, so this writes directly to memory.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints". For Half, Half2, BFloat16 and BFloat16x2 also CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html and group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// <para>Accepted types: bool, sbyte, byte, short, ushort, int, uint, long, ulong, float, double, CLong, CULong, Half, Half2, BFloat16, BFloat16x2, char1, char2, char4, uchar1, uchar2, uchar4, short1, short2, short4, ushort1, ushort2, ushort4, int1, int2, int4, uint1, uint2, uint4, longlong1, longlong2, longlong4, ulonglong1, ulonglong2, ulonglong4, float1, float2, float4, double1, double2, double4.</para>
    /// </remarks>
    /// <exception cref="NotSupportedException"><typeparamref name="T"/> is not an accepted type.</exception>
    [CudaName("__stcs")]
    public static void __stcs<T>(ref T address, T value)
        where T : unmanaged => Hinted(ref address) = value;

    /// <summary>Stores a value to memory with the cache-write-through hint.</summary>
    /// <typeparam name="T">The type of the value: one of the accepted types named in the remarks.</typeparam>
    /// <remarks>
    /// <para>On the processor there is no separate cache hierarchy; this performs a write with release ordering. bool, sbyte, byte, short, ushort, int, uint, long, ulong, float and double are written via Volatile.Write, Half and BFloat16 via Volatile.Write on the underlying 16-bit storage, and every other accepted type between full memory barriers (Interlocked.MemoryBarrier). Values wider than a single word are not guaranteed to be written atomically.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Store Functions Using Cache Hints". For Half, Half2, BFloat16 and BFloat16x2 also CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html and group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// <para>Accepted types: bool, sbyte, byte, short, ushort, int, uint, long, ulong, float, double, CLong, CULong, Half, Half2, BFloat16, BFloat16x2, char1, char2, char4, uchar1, uchar2, uchar4, short1, short2, short4, ushort1, ushort2, ushort4, int1, int2, int4, uint1, uint2, uint4, longlong1, longlong2, longlong4, ulonglong1, ulonglong2, ulonglong4, float1, float2, float4, double1, double2, double4.</para>
    /// </remarks>
    /// <exception cref="NotSupportedException"><typeparamref name="T"/> is not an accepted type.</exception>
    [CudaName("__stwt")]
    public static void __stwt<T>(ref T address, T value)
        where T : unmanaged => StoreVolatile(ref Hinted(ref address), value);

    private static ref T Hinted<T>(ref T address, [CallerMemberName] string call = "")
        where T : unmanaged
    {
        if (!HintedType<T>.Accepted)
        {
            throw new NotSupportedException($"{call} doesn't accept {typeof(T)}.");
        }

        return ref address;
    }

    private static T LoadVolatile<T>(ref T address)
        where T : unmanaged
    {
        ref var target = ref CudaThread.Live(ref address);
        switch (Unsafe.SizeOf<T>())
        {
            case sizeof(byte) when HintedType<T>.SingleWord:
            {
                var bits = Volatile.Read(ref AtomicBits.As<T, byte>(ref target));
                return AtomicBits.As<byte, T>(ref bits);
            }

            case sizeof(ushort) when HintedType<T>.SingleWord:
            {
                var bits = Volatile.Read(ref AtomicBits.As<T, ushort>(ref target));
                return AtomicBits.As<ushort, T>(ref bits);
            }

            case sizeof(uint) when HintedType<T>.SingleWord:
            {
                var bits = Volatile.Read(ref AtomicBits.As<T, uint>(ref target));
                return AtomicBits.As<uint, T>(ref bits);
            }

            case sizeof(ulong) when HintedType<T>.SingleWord:
            {
                var bits = Volatile.Read(ref AtomicBits.As<T, ulong>(ref target));
                return AtomicBits.As<ulong, T>(ref bits);
            }

            default:
            {
                Interlocked.MemoryBarrier();
                var value = target;
                Interlocked.MemoryBarrier();
                return value;
            }
        }
    }

    private static void StoreVolatile<T>(ref T address, T value)
        where T : unmanaged
    {
        switch (Unsafe.SizeOf<T>())
        {
            case sizeof(byte) when HintedType<T>.SingleWord:
                Volatile.Write(ref AtomicBits.As<T, byte>(ref address), AtomicBits.As<T, byte>(ref value));
                break;
            case sizeof(ushort) when HintedType<T>.SingleWord:
                Volatile.Write(ref AtomicBits.As<T, ushort>(ref address), AtomicBits.As<T, ushort>(ref value));
                break;
            case sizeof(uint) when HintedType<T>.SingleWord:
                Volatile.Write(ref AtomicBits.As<T, uint>(ref address), AtomicBits.As<T, uint>(ref value));
                break;
            case sizeof(ulong) when HintedType<T>.SingleWord:
                Volatile.Write(ref AtomicBits.As<T, ulong>(ref address), AtomicBits.As<T, ulong>(ref value));
                break;
            default:
                Interlocked.MemoryBarrier();
                address = value;
                Interlocked.MemoryBarrier();
                break;
        }
    }

    private static class HintedTypes
    {
        /// <summary>The types that <c>__ldcv</c> and <c>__stwt</c> read and write in one volatile access of their size.</summary>
        public static readonly HashSet<Type> SingleWord =
        [
            typeof(bool), typeof(sbyte), typeof(byte), typeof(short), typeof(ushort), typeof(int), typeof(uint),
            typeof(long), typeof(ulong), typeof(float), typeof(double), typeof(Half), typeof(BFloat16),
        ];

        /// <summary>The types that the cache-hint loads and stores accept.</summary>
        public static readonly HashSet<Type> Accepted =
        [
            .. SingleWord,
            typeof(CLong), typeof(CULong), typeof(Half2), typeof(BFloat16x2),
            typeof(char1), typeof(char2), typeof(char4),
            typeof(uchar1), typeof(uchar2), typeof(uchar4),
            typeof(short1), typeof(short2), typeof(short4),
            typeof(ushort1), typeof(ushort2), typeof(ushort4),
            typeof(int1), typeof(int2), typeof(int4),
            typeof(uint1), typeof(uint2), typeof(uint4),
            typeof(longlong1), typeof(longlong2), typeof(longlong4),
            typeof(ulonglong1), typeof(ulonglong2), typeof(ulonglong4),
            typeof(float1), typeof(float2), typeof(float4),
            typeof(double1), typeof(double2), typeof(double4),
        ];
    }

    private static class HintedType<T>
    {
        public static readonly bool Accepted = HintedTypes.Accepted.Contains(typeof(T));

        public static readonly bool SingleWord = HintedTypes.SingleWord.Contains(typeof(T));
    }
}
