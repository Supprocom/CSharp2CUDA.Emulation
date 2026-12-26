using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

internal static class TileAtomics
{
    internal static void ValidateReductionMode(memory_order order, thread_scope scope)
    {
        if (order != memory_order.relaxed)
        {
            throw new ArgumentException("View reduction atomics require memory_order.relaxed.", nameof(order));
        }

        if (scope is not (thread_scope.device or thread_scope.block))
        {
            throw new ArgumentException("View reduction atomics require thread_scope.device or thread_scope.block.", nameof(scope));
        }
    }

    internal static void ValidateLoadMode(memory_order order, thread_scope scope)
    {
        if (order is not (memory_order.relaxed or memory_order.acquire))
        {
            throw new ArgumentException("atomic_load only supports memory_order.relaxed or memory_order.acquire.", nameof(order));
        }

        ValidateScope(scope);
    }

    internal static void ValidateStoreMode(memory_order order, thread_scope scope)
    {
        if (order is not (memory_order.relaxed or memory_order.release))
        {
            throw new ArgumentException("atomic_store only supports memory_order.relaxed or memory_order.release.", nameof(order));
        }

        ValidateScope(scope);
    }

    internal static void ApplyAdd<T>(Memory<T> memory, int offset, T value)
    {
        var (array, index) = RequireArray(memory, offset, "atomic_add");
        if (typeof(T) == typeof(int)) { if (array is not int[] a || value is not int v) throw Unsupported<T>("atomic_add"); CudaCalls.atomicAdd(ref a[index], v); return; }
        if (typeof(T) == typeof(uint)) { if (array is not uint[] a || value is not uint v) throw Unsupported<T>("atomic_add"); CudaCalls.atomicAdd(ref a[index], v); return; }
        if (typeof(T) == typeof(ulong)) { if (array is not ulong[] a || value is not ulong v) throw Unsupported<T>("atomic_add"); CudaCalls.atomicAdd(ref a[index], v); return; }
        if (typeof(T) == typeof(float)) { if (array is not float[] a || value is not float v) throw Unsupported<T>("atomic_add"); CudaCalls.atomicAdd(ref a[index], v); return; }
        if (typeof(T) == typeof(double)) { if (array is not double[] a || value is not double v) throw Unsupported<T>("atomic_add"); CudaCalls.atomicAdd(ref a[index], v); return; }
        ApplyAddSmallFloat(array, index, value);
    }

    private static void ApplyAddSmallFloat<T>(Array array, int index, T value)
    {
        if (typeof(T) == typeof(Half)) { if (array is not Half[] a || value is not Half v) throw Unsupported<T>("atomic_add"); CudaCalls.atomicAdd(ref a[index], v); return; }
        if (typeof(T) == typeof(Half2)) { if (array is not Half2[] a || value is not Half2 v) throw Unsupported<T>("atomic_add"); CudaCalls.atomicAdd(ref a[index], v); return; }
        if (typeof(T) == typeof(BFloat16)) { if (array is not BFloat16[] a || value is not BFloat16 v) throw Unsupported<T>("atomic_add"); CudaCalls.atomicAdd(ref a[index], v); return; }
        if (typeof(T) == typeof(BFloat16x2)) { if (array is not BFloat16x2[] a || value is not BFloat16x2 v) throw Unsupported<T>("atomic_add"); CudaCalls.atomicAdd(ref a[index], v); return; }
        throw Unsupported<T>("atomic_add");
    }

    internal static void ApplySub<T>(Memory<T> memory, int offset, T value)
    {
        var (array, index) = RequireArray(memory, offset, "atomic_sub");
        if (typeof(T) == typeof(int)) { if (array is not int[] a || value is not int v) throw Unsupported<T>("atomic_sub"); CudaCalls.atomicSub(ref a[index], v); return; }
        if (typeof(T) == typeof(uint)) { if (array is not uint[] a || value is not uint v) throw Unsupported<T>("atomic_sub"); CudaCalls.atomicSub(ref a[index], v); return; }
        throw Unsupported<T>("atomic_sub");
    }

    internal static void ApplyAnd<T>(Memory<T> memory, int offset, T value)
    {
        var (array, index) = RequireArray(memory, offset, "atomic_and");
        if (typeof(T) == typeof(int)) { if (array is not int[] a || value is not int v) throw Unsupported<T>("atomic_and"); CudaCalls.atomicAnd(ref a[index], v); return; }
        if (typeof(T) == typeof(uint)) { if (array is not uint[] a || value is not uint v) throw Unsupported<T>("atomic_and"); CudaCalls.atomicAnd(ref a[index], v); return; }
        if (typeof(T) == typeof(ulong)) { if (array is not ulong[] a || value is not ulong v) throw Unsupported<T>("atomic_and"); CudaCalls.atomicAnd(ref a[index], v); return; }
        throw Unsupported<T>("atomic_and");
    }

    internal static void ApplyOr<T>(Memory<T> memory, int offset, T value)
    {
        var (array, index) = RequireArray(memory, offset, "atomic_or");
        if (typeof(T) == typeof(int)) { if (array is not int[] a || value is not int v) throw Unsupported<T>("atomic_or"); CudaCalls.atomicOr(ref a[index], v); return; }
        if (typeof(T) == typeof(uint)) { if (array is not uint[] a || value is not uint v) throw Unsupported<T>("atomic_or"); CudaCalls.atomicOr(ref a[index], v); return; }
        if (typeof(T) == typeof(ulong)) { if (array is not ulong[] a || value is not ulong v) throw Unsupported<T>("atomic_or"); CudaCalls.atomicOr(ref a[index], v); return; }
        throw Unsupported<T>("atomic_or");
    }

    internal static void ApplyXor<T>(Memory<T> memory, int offset, T value)
    {
        var (array, index) = RequireArray(memory, offset, "atomic_xor");
        if (typeof(T) == typeof(int)) { if (array is not int[] a || value is not int v) throw Unsupported<T>("atomic_xor"); CudaCalls.atomicXor(ref a[index], v); return; }
        if (typeof(T) == typeof(uint)) { if (array is not uint[] a || value is not uint v) throw Unsupported<T>("atomic_xor"); CudaCalls.atomicXor(ref a[index], v); return; }
        if (typeof(T) == typeof(ulong)) { if (array is not ulong[] a || value is not ulong v) throw Unsupported<T>("atomic_xor"); CudaCalls.atomicXor(ref a[index], v); return; }
        throw Unsupported<T>("atomic_xor");
    }

    internal static void ApplyMax<T>(Memory<T> memory, int offset, T value)
    {
        var (array, index) = RequireArray(memory, offset, "atomic_max");
        if (typeof(T) == typeof(int)) { if (array is not int[] a || value is not int v) throw Unsupported<T>("atomic_max"); CudaCalls.atomicMax(ref a[index], v); return; }
        if (typeof(T) == typeof(uint)) { if (array is not uint[] a || value is not uint v) throw Unsupported<T>("atomic_max"); CudaCalls.atomicMax(ref a[index], v); return; }
        if (typeof(T) == typeof(ulong)) { if (array is not ulong[] a || value is not ulong v) throw Unsupported<T>("atomic_max"); CudaCalls.atomicMax(ref a[index], v); return; }
        if (typeof(T) == typeof(long)) { if (array is not long[] a || value is not long v) throw Unsupported<T>("atomic_max"); CudaCalls.atomicMax(ref a[index], v); return; }
        throw Unsupported<T>("atomic_max");
    }

    internal static void ApplyMin<T>(Memory<T> memory, int offset, T value)
    {
        var (array, index) = RequireArray(memory, offset, "atomic_min");
        if (typeof(T) == typeof(int)) { if (array is not int[] a || value is not int v) throw Unsupported<T>("atomic_min"); CudaCalls.atomicMin(ref a[index], v); return; }
        if (typeof(T) == typeof(uint)) { if (array is not uint[] a || value is not uint v) throw Unsupported<T>("atomic_min"); CudaCalls.atomicMin(ref a[index], v); return; }
        if (typeof(T) == typeof(ulong)) { if (array is not ulong[] a || value is not ulong v) throw Unsupported<T>("atomic_min"); CudaCalls.atomicMin(ref a[index], v); return; }
        if (typeof(T) == typeof(long)) { if (array is not long[] a || value is not long v) throw Unsupported<T>("atomic_min"); CudaCalls.atomicMin(ref a[index], v); return; }
        throw Unsupported<T>("atomic_min");
    }

    internal static T AtomicRead<T>(Memory<T> memory, int offset, memory_order order)
    {
        if (order == memory_order.acquire)
        {
            Thread.MemoryBarrier();
        }

        if (MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)memory, out var seg) && seg.Array is not null)
        {
            var index = seg.Offset + offset;
            if (typeof(T) == typeof(int)) return Cast<int, T>(Volatile.Read(ref RequireTypedArray<int>(seg.Array, "atomic_load")[index]));
            if (typeof(T) == typeof(uint)) return Cast<uint, T>(Volatile.Read(ref RequireTypedArray<uint>(seg.Array, "atomic_load")[index]));
            if (typeof(T) == typeof(long)) return Cast<long, T>(Volatile.Read(ref RequireTypedArray<long>(seg.Array, "atomic_load")[index]));
            if (typeof(T) == typeof(ulong)) return Cast<ulong, T>(Volatile.Read(ref RequireTypedArray<ulong>(seg.Array, "atomic_load")[index]));
            if (typeof(T) == typeof(short)) return Cast<short, T>(Volatile.Read(ref RequireTypedArray<short>(seg.Array, "atomic_load")[index]));
            if (typeof(T) == typeof(ushort)) return Cast<ushort, T>(Volatile.Read(ref RequireTypedArray<ushort>(seg.Array, "atomic_load")[index]));
            if (typeof(T) == typeof(sbyte)) return Cast<sbyte, T>(Volatile.Read(ref RequireTypedArray<sbyte>(seg.Array, "atomic_load")[index]));
            if (typeof(T) == typeof(byte)) return Cast<byte, T>(Volatile.Read(ref RequireTypedArray<byte>(seg.Array, "atomic_load")[index]));
            if (typeof(T) == typeof(float)) return Cast<float, T>(Volatile.Read(ref RequireTypedArray<float>(seg.Array, "atomic_load")[index]));
            if (typeof(T) == typeof(double)) return Cast<double, T>(Volatile.Read(ref RequireTypedArray<double>(seg.Array, "atomic_load")[index]));
        }

        var result = memory.Span[offset];
        Thread.MemoryBarrier();
        return result;
    }

    internal static void AtomicWrite<T>(Memory<T> memory, int offset, T value, memory_order order)
    {
        if (MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)memory, out var seg) && seg.Array is not null)
        {
            var index = seg.Offset + offset;
            if (typeof(T) == typeof(int)) Volatile.Write(ref RequireTypedArray<int>(seg.Array, "atomic_store")[index], Cast<T, int>(value));
            else if (typeof(T) == typeof(uint)) Volatile.Write(ref RequireTypedArray<uint>(seg.Array, "atomic_store")[index], Cast<T, uint>(value));
            else if (typeof(T) == typeof(long)) Volatile.Write(ref RequireTypedArray<long>(seg.Array, "atomic_store")[index], Cast<T, long>(value));
            else if (typeof(T) == typeof(ulong)) Volatile.Write(ref RequireTypedArray<ulong>(seg.Array, "atomic_store")[index], Cast<T, ulong>(value));
            else if (typeof(T) == typeof(short)) Volatile.Write(ref RequireTypedArray<short>(seg.Array, "atomic_store")[index], Cast<T, short>(value));
            else if (typeof(T) == typeof(ushort)) Volatile.Write(ref RequireTypedArray<ushort>(seg.Array, "atomic_store")[index], Cast<T, ushort>(value));
            else if (typeof(T) == typeof(sbyte)) Volatile.Write(ref RequireTypedArray<sbyte>(seg.Array, "atomic_store")[index], Cast<T, sbyte>(value));
            else if (typeof(T) == typeof(byte)) Volatile.Write(ref RequireTypedArray<byte>(seg.Array, "atomic_store")[index], Cast<T, byte>(value));
            else if (typeof(T) == typeof(float)) Volatile.Write(ref RequireTypedArray<float>(seg.Array, "atomic_store")[index], Cast<T, float>(value));
            else if (typeof(T) == typeof(double)) Volatile.Write(ref RequireTypedArray<double>(seg.Array, "atomic_store")[index], Cast<T, double>(value));
            else
            {
                Thread.MemoryBarrier();
                memory.Span[offset] = value;
            }
        }
        else
        {
            Thread.MemoryBarrier();
            memory.Span[offset] = value;
        }

        if (order == memory_order.release)
        {
            Thread.MemoryBarrier();
        }
    }

    private static TElem[] RequireTypedArray<TElem>(Array array, string op) =>
        array is TElem[] typed ? typed : throw Unsupported<TElem>(op);

    private static (Array Array, int Index) RequireArray<T>(Memory<T> memory, int offset, string op)
    {
        if (!MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)memory, out var seg) || seg.Array is null)
        {
            throw new NotSupportedException($"{op} requires array-backed Memory<{typeof(T).Name}>.");
        }

        return (seg.Array, seg.Offset + offset);
    }

    private static void ValidateScope(thread_scope scope)
    {
        if (scope is not (thread_scope.system or thread_scope.device or thread_scope.block))
        {
            throw new ArgumentOutOfRangeException(nameof(scope), scope, "Unknown thread_scope value.");
        }
    }

    private static TTo Cast<TFrom, TTo>(TFrom value) =>
        value is TTo result ? result : throw new UnreachableException($"Expected {typeof(TTo).Name}.");

    private static NotSupportedException Unsupported<T>(string op) =>
        new($"{op} is not supported for element type {typeof(T).Name}.");
}
