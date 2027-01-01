using System.Diagnostics;
using System.Runtime.CompilerServices;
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

    internal static void ValidateMode(memory_order order, thread_scope scope)
    {
        if (!Enum.IsDefined(order))
        {
            throw new ArgumentOutOfRangeException(nameof(order), order, "Unknown memory_order value.");
        }

        ValidateScope(scope);
    }

    /// <summary>The one read-modify-write of the views and the free functions; returns the old value.</summary>
    internal static T Update<T>(ref T target, T value, TileViewOps.Op op)
    {
        var integer = typeof(T) == typeof(int) || typeof(T) == typeof(uint) || typeof(T) == typeof(long) || typeof(T) == typeof(ulong);
        var floating = typeof(T) == typeof(float) || typeof(T) == typeof(double);
        if (integer && op is TileViewOps.Op.Min or TileViewOps.Op.Max)
        {
            return Order(ref target, value, op == TileViewOps.Op.Max);
        }

        if (integer || (floating && op == TileViewOps.Op.Xchg))
        {
            return Unsafe.SizeOf<T>() == sizeof(uint)
                ? Unsafe.BitCast<uint, T>(Update32(ref Unsafe.As<T, uint>(ref target), Unsafe.BitCast<T, uint>(value), op))
                : Unsafe.BitCast<ulong, T>(Update64(ref Unsafe.As<T, ulong>(ref target), Unsafe.BitCast<T, ulong>(value), op));
        }

        return op is TileViewOps.Op.Add or TileViewOps.Op.Sub
            ? AddFloating(ref target, value, op == TileViewOps.Op.Sub)
            : throw Unsupported<T>(Name(op));
    }

    internal static T CompareExchange<T>(ref T target, T compare, T value)
    {
        if (typeof(T) == typeof(int) || typeof(T) == typeof(uint) || typeof(T) == typeof(float))
        {
            return Unsafe.BitCast<uint, T>(CudaCalls.atomicCAS(
                ref Unsafe.As<T, uint>(ref target), Unsafe.BitCast<T, uint>(compare), Unsafe.BitCast<T, uint>(value)));
        }

        if (typeof(T) == typeof(long) || typeof(T) == typeof(ulong) || typeof(T) == typeof(double))
        {
            return Unsafe.BitCast<ulong, T>(CudaCalls.atomicCAS(
                ref Unsafe.As<T, ulong>(ref target), Unsafe.BitCast<T, ulong>(compare), Unsafe.BitCast<T, ulong>(value)));
        }

        throw Unsupported<T>("atomic_compare_exchange");
    }

    private static uint Update32(ref uint target, uint value, TileViewOps.Op op) => op switch
    {
        TileViewOps.Op.Add => CudaCalls.atomicAdd(ref target, value),
        TileViewOps.Op.Sub => CudaCalls.atomicSub(ref target, value),
        TileViewOps.Op.And => CudaCalls.atomicAnd(ref target, value),
        TileViewOps.Op.Or => CudaCalls.atomicOr(ref target, value),
        TileViewOps.Op.Xor => CudaCalls.atomicXor(ref target, value),
        _ => CudaCalls.atomicExch(ref target, value),
    };

    private static ulong Update64(ref ulong target, ulong value, TileViewOps.Op op) => op switch
    {
        TileViewOps.Op.Add => CudaCalls.atomicAdd(ref target, value),
        TileViewOps.Op.Sub => CudaCalls.atomicAdd(ref target, unchecked(0UL - value)),
        TileViewOps.Op.And => CudaCalls.atomicAnd(ref target, value),
        TileViewOps.Op.Or => CudaCalls.atomicOr(ref target, value),
        TileViewOps.Op.Xor => CudaCalls.atomicXor(ref target, value),
        _ => CudaCalls.atomicExch(ref target, value),
    };

    private static T Order<T>(ref T target, T value, bool max)
    {
        if (typeof(T) == typeof(int))
        {
            ref var at = ref Unsafe.As<T, int>(ref target);
            var v = Unsafe.BitCast<T, int>(value);
            return Unsafe.BitCast<int, T>(max ? CudaCalls.atomicMax(ref at, v) : CudaCalls.atomicMin(ref at, v));
        }

        if (typeof(T) == typeof(uint))
        {
            ref var at = ref Unsafe.As<T, uint>(ref target);
            var v = Unsafe.BitCast<T, uint>(value);
            return Unsafe.BitCast<uint, T>(max ? CudaCalls.atomicMax(ref at, v) : CudaCalls.atomicMin(ref at, v));
        }

        if (typeof(T) == typeof(long))
        {
            ref var at = ref Unsafe.As<T, long>(ref target);
            var v = Unsafe.BitCast<T, long>(value);
            return Unsafe.BitCast<long, T>(max ? CudaCalls.atomicMax(ref at, v) : CudaCalls.atomicMin(ref at, v));
        }

        ref var wide = ref Unsafe.As<T, ulong>(ref target);
        var bits = Unsafe.BitCast<T, ulong>(value);
        return Unsafe.BitCast<ulong, T>(max ? CudaCalls.atomicMax(ref wide, bits) : CudaCalls.atomicMin(ref wide, bits));
    }

    private static T AddFloating<T>(ref T target, T value, bool negate)
    {
        if (typeof(T) == typeof(float))
        {
            var v = Unsafe.BitCast<T, float>(value);
            return Unsafe.BitCast<float, T>(CudaCalls.atomicAdd(ref Unsafe.As<T, float>(ref target), negate ? -v : v));
        }

        if (typeof(T) == typeof(double))
        {
            var v = Unsafe.BitCast<T, double>(value);
            return Unsafe.BitCast<double, T>(CudaCalls.atomicAdd(ref Unsafe.As<T, double>(ref target), negate ? -v : v));
        }

        if (typeof(T) == typeof(Half))
        {
            var v = Unsafe.BitCast<T, Half>(value);
            return Unsafe.BitCast<Half, T>(CudaCalls.atomicAdd(ref Unsafe.As<T, Half>(ref target), negate ? -v : v));
        }

        if (typeof(T) == typeof(BFloat16))
        {
            var v = Unsafe.BitCast<T, BFloat16>(value);
            return Unsafe.BitCast<BFloat16, T>(CudaCalls.atomicAdd(ref Unsafe.As<T, BFloat16>(ref target), negate ? -v : v));
        }

        throw Unsupported<T>(negate ? "atomic_sub" : "atomic_add");
    }

    private static string Name(TileViewOps.Op op) => op switch
    {
        TileViewOps.Op.And => "atomic_and",
        TileViewOps.Op.Or => "atomic_or",
        TileViewOps.Op.Xor => "atomic_xor",
        TileViewOps.Op.Min => "atomic_min",
        TileViewOps.Op.Max => "atomic_max",
        _ => "atomic_xchg",
    };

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
