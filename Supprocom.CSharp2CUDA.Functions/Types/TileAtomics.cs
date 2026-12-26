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
        if (array is int[] ia && value is int iv) CudaCalls.atomicAdd(ref ia[index], iv);
        else if (array is uint[] ua && value is uint uv) CudaCalls.atomicAdd(ref ua[index], uv);
        else if (array is ulong[] ula && value is ulong ulv) CudaCalls.atomicAdd(ref ula[index], ulv);
        else if (array is float[] fa && value is float fv) CudaCalls.atomicAdd(ref fa[index], fv);
        else if (array is double[] da && value is double dv) CudaCalls.atomicAdd(ref da[index], dv);
        else if (array is Half[] ha && value is Half hv) CudaCalls.atomicAdd(ref ha[index], hv);
        else if (array is Half2[] h2a && value is Half2 h2v) CudaCalls.atomicAdd(ref h2a[index], h2v);
        else if (array is BFloat16[] bfa && value is BFloat16 bfv) CudaCalls.atomicAdd(ref bfa[index], bfv);
        else if (array is BFloat16x2[] bf2a && value is BFloat16x2 bf2v) CudaCalls.atomicAdd(ref bf2a[index], bf2v);
        else throw Unsupported<T>("atomic_add");
    }

    internal static void ApplySub<T>(Memory<T> memory, int offset, T value)
    {
        var (array, index) = RequireArray(memory, offset, "atomic_sub");
        if (array is int[] ia && value is int iv) CudaCalls.atomicSub(ref ia[index], iv);
        else if (array is uint[] ua && value is uint uv) CudaCalls.atomicSub(ref ua[index], uv);
        else throw Unsupported<T>("atomic_sub");
    }

    internal static void ApplyAnd<T>(Memory<T> memory, int offset, T value)
    {
        var (array, index) = RequireArray(memory, offset, "atomic_and");
        if (array is int[] ia && value is int iv) CudaCalls.atomicAnd(ref ia[index], iv);
        else if (array is uint[] ua && value is uint uv) CudaCalls.atomicAnd(ref ua[index], uv);
        else if (array is ulong[] ula && value is ulong ulv) CudaCalls.atomicAnd(ref ula[index], ulv);
        else throw Unsupported<T>("atomic_and");
    }

    internal static void ApplyOr<T>(Memory<T> memory, int offset, T value)
    {
        var (array, index) = RequireArray(memory, offset, "atomic_or");
        if (array is int[] ia && value is int iv) CudaCalls.atomicOr(ref ia[index], iv);
        else if (array is uint[] ua && value is uint uv) CudaCalls.atomicOr(ref ua[index], uv);
        else if (array is ulong[] ula && value is ulong ulv) CudaCalls.atomicOr(ref ula[index], ulv);
        else throw Unsupported<T>("atomic_or");
    }

    internal static void ApplyXor<T>(Memory<T> memory, int offset, T value)
    {
        var (array, index) = RequireArray(memory, offset, "atomic_xor");
        if (array is int[] ia && value is int iv) CudaCalls.atomicXor(ref ia[index], iv);
        else if (array is uint[] ua && value is uint uv) CudaCalls.atomicXor(ref ua[index], uv);
        else if (array is ulong[] ula && value is ulong ulv) CudaCalls.atomicXor(ref ula[index], ulv);
        else throw Unsupported<T>("atomic_xor");
    }

    internal static void ApplyMax<T>(Memory<T> memory, int offset, T value)
    {
        var (array, index) = RequireArray(memory, offset, "atomic_max");
        if (array is int[] ia && value is int iv) CudaCalls.atomicMax(ref ia[index], iv);
        else if (array is uint[] ua && value is uint uv) CudaCalls.atomicMax(ref ua[index], uv);
        else if (array is ulong[] ula && value is ulong ulv) CudaCalls.atomicMax(ref ula[index], ulv);
        else if (array is long[] la && value is long lv) CudaCalls.atomicMax(ref la[index], lv);
        else throw Unsupported<T>("atomic_max");
    }

    internal static void ApplyMin<T>(Memory<T> memory, int offset, T value)
    {
        var (array, index) = RequireArray(memory, offset, "atomic_min");
        if (array is int[] ia && value is int iv) CudaCalls.atomicMin(ref ia[index], iv);
        else if (array is uint[] ua && value is uint uv) CudaCalls.atomicMin(ref ua[index], uv);
        else if (array is ulong[] ula && value is ulong ulv) CudaCalls.atomicMin(ref ula[index], ulv);
        else if (array is long[] la && value is long lv) CudaCalls.atomicMin(ref la[index], lv);
        else throw Unsupported<T>("atomic_min");
    }

    internal static T AtomicRead<T>(Memory<T> memory, int offset, memory_order order)
    {
        if (order == memory_order.acquire)
        {
            Thread.MemoryBarrier();
        }

        if (MemoryMarshal.TryGetArray(memory, out var seg) && seg.Array is not null)
        {
            var index = seg.Offset + offset;
            if (seg.Array is int[] ia) return Cast<int, T>(Volatile.Read(ref ia[index]));
            if (seg.Array is uint[] ua) return Cast<uint, T>(Volatile.Read(ref ua[index]));
            if (seg.Array is long[] la) return Cast<long, T>(Volatile.Read(ref la[index]));
            if (seg.Array is ulong[] ula) return Cast<ulong, T>(Volatile.Read(ref ula[index]));
            if (seg.Array is short[] sa) return Cast<short, T>(Volatile.Read(ref sa[index]));
            if (seg.Array is ushort[] usa) return Cast<ushort, T>(Volatile.Read(ref usa[index]));
            if (seg.Array is sbyte[] sba) return Cast<sbyte, T>(Volatile.Read(ref sba[index]));
            if (seg.Array is byte[] ba) return Cast<byte, T>(Volatile.Read(ref ba[index]));
            if (seg.Array is float[] fa) return Cast<float, T>(Volatile.Read(ref fa[index]));
            if (seg.Array is double[] da) return Cast<double, T>(Volatile.Read(ref da[index]));
        }

        var result = memory.Span[offset];
        Thread.MemoryBarrier();
        return result;
    }

    internal static void AtomicWrite<T>(Memory<T> memory, int offset, T value, memory_order order)
    {
        if (MemoryMarshal.TryGetArray(memory, out var seg) && seg.Array is not null)
        {
            var index = seg.Offset + offset;
            if (seg.Array is int[] ia && value is int iv) Volatile.Write(ref ia[index], iv);
            else if (seg.Array is uint[] ua && value is uint uv) Volatile.Write(ref ua[index], uv);
            else if (seg.Array is long[] la && value is long lv) Volatile.Write(ref la[index], lv);
            else if (seg.Array is ulong[] ula && value is ulong ulv) Volatile.Write(ref ula[index], ulv);
            else if (seg.Array is short[] sa && value is short sv) Volatile.Write(ref sa[index], sv);
            else if (seg.Array is ushort[] usa && value is ushort usv) Volatile.Write(ref usa[index], usv);
            else if (seg.Array is sbyte[] sba && value is sbyte sbv) Volatile.Write(ref sba[index], sbv);
            else if (seg.Array is byte[] ba && value is byte bv) Volatile.Write(ref ba[index], bv);
            else if (seg.Array is float[] fa && value is float fv) Volatile.Write(ref fa[index], fv);
            else if (seg.Array is double[] da && value is double dv) Volatile.Write(ref da[index], dv);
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

    private static (Array Array, int Index) RequireArray<T>(Memory<T> memory, int offset, string op)
    {
        if (!MemoryMarshal.TryGetArray(memory, out var seg) || seg.Array is null)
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
