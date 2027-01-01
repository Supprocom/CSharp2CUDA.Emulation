using System.Runtime.CompilerServices;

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
        var narrow = typeof(T) == typeof(Half) || typeof(T) == typeof(BFloat16);
        var additive = op is TileViewOps.Op.Add or TileViewOps.Op.Sub;
        if (!integer && !(additive && (floating || narrow)) && !(floating && op == TileViewOps.Op.Xchg))
        {
            throw Unsupported<T>(Name(op));
        }

        // A floating subtraction adds the negated value, which also decides the sign of a NaN result.
        if (op == TileViewOps.Op.Sub && typeof(T) == typeof(float))
        {
            return Apply<T, float>(ref target, Unsafe.BitCast<float, T>(-Unsafe.BitCast<T, float>(value)), TileViewOps.Op.Add);
        }

        if (op == TileViewOps.Op.Sub && typeof(T) == typeof(double))
        {
            return Apply<T, double>(ref target, Unsafe.BitCast<double, T>(-Unsafe.BitCast<T, double>(value)), TileViewOps.Op.Add);
        }

        if (typeof(T) == typeof(int))
        {
            return Apply<T, int>(ref target, value, op);
        }

        if (typeof(T) == typeof(uint))
        {
            return Apply<T, uint>(ref target, value, op);
        }

        if (typeof(T) == typeof(long))
        {
            return Apply<T, long>(ref target, value, op);
        }

        if (typeof(T) == typeof(ulong))
        {
            return Apply<T, ulong>(ref target, value, op);
        }

        if (typeof(T) == typeof(float))
        {
            return Apply<T, float>(ref target, value, op);
        }

        if (typeof(T) == typeof(double))
        {
            return Apply<T, double>(ref target, value, op);
        }

        return typeof(T) == typeof(Half)
            ? Apply<T, Half>(ref target, value, op)
            : Apply<T, BFloat16>(ref target, value, op);
    }

    internal static T CompareExchange<T>(ref T target, T compare, T value)
    {
        if (typeof(T) == typeof(int) || typeof(T) == typeof(uint) || typeof(T) == typeof(float))
        {
            return CompareBits<T, uint>(ref target, compare, value);
        }

        if (typeof(T) == typeof(long) || typeof(T) == typeof(ulong) || typeof(T) == typeof(double))
        {
            return CompareBits<T, ulong>(ref target, compare, value);
        }

        throw Unsupported<T>("atomic_compare_exchange");
    }

    private static T Apply<T, TElement>(ref T target, T value, TileViewOps.Op op)
        where TElement : unmanaged
    {
        var atomic = new CudaAtomicRef<TElement>(ref Unsafe.As<T, TElement>(ref target));
        var operand = Unsafe.BitCast<T, TElement>(value);
        return Unsafe.BitCast<TElement, T>(op switch
        {
            TileViewOps.Op.Add => atomic.fetch_add(operand),
            TileViewOps.Op.Sub => atomic.fetch_sub(operand),
            TileViewOps.Op.And => atomic.fetch_and(operand),
            TileViewOps.Op.Or => atomic.fetch_or(operand),
            TileViewOps.Op.Xor => atomic.fetch_xor(operand),
            TileViewOps.Op.Min => atomic.fetch_min(operand),
            TileViewOps.Op.Max => atomic.fetch_max(operand),
            _ => atomic.exchange(operand),
        });
    }

    private static T CompareBits<T, TBits>(ref T target, T compare, T value)
        where TBits : unmanaged
    {
        var expected = Unsafe.BitCast<T, TBits>(compare);
        var atomic = new CudaAtomicRef<TBits>(ref Unsafe.As<T, TBits>(ref target));

        // Succeeded or not, expected then holds the bits of the old value.
        _ = atomic.compare_exchange_strong(ref expected, Unsafe.BitCast<T, TBits>(value));
        return Unsafe.BitCast<TBits, T>(expected);
    }

    private static string Name(TileViewOps.Op op) => op switch
    {
        TileViewOps.Op.Add => "atomic_add",
        TileViewOps.Op.Sub => "atomic_sub",
        TileViewOps.Op.And => "atomic_and",
        TileViewOps.Op.Or => "atomic_or",
        TileViewOps.Op.Xor => "atomic_xor",
        TileViewOps.Op.Min => "atomic_min",
        TileViewOps.Op.Max => "atomic_max",
        _ => "atomic_xchg",
    };

    internal static T AtomicRead<T>(ref T element, memory_order order)
    {
        CudaThread.ThrowIfStopped();
        if (order == memory_order.acquire)
        {
            Thread.MemoryBarrier();
        }

        return AtomicBits.LoadVolatile(ref element);
    }

    internal static void AtomicWrite<T>(ref T element, T value, memory_order order)
    {
        AtomicBits.StoreVolatile(ref element, value);
        if (order == memory_order.release)
        {
            Thread.MemoryBarrier();
        }
    }

    private static void ValidateScope(thread_scope scope)
    {
        if (scope is not (thread_scope.system or thread_scope.device or thread_scope.block))
        {
            throw new ArgumentOutOfRangeException(nameof(scope), scope, "Unknown thread_scope value.");
        }
    }

    private static NotSupportedException Unsupported<T>(string op) =>
        new($"{op} is not supported for element type {typeof(T).Name}.");
}
