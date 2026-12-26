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

    internal static void ApplyAdd<T>(ref T address, T value)
    {
        if (typeof(T) == typeof(int)) CudaCalls.atomicAdd(ref As<T, int>(ref address), Value<T, int>(value));
        else if (typeof(T) == typeof(uint)) CudaCalls.atomicAdd(ref As<T, uint>(ref address), Value<T, uint>(value));
        else if (typeof(T) == typeof(ulong)) CudaCalls.atomicAdd(ref As<T, ulong>(ref address), Value<T, ulong>(value));
        else if (typeof(T) == typeof(float)) CudaCalls.atomicAdd(ref As<T, float>(ref address), Value<T, float>(value));
        else if (typeof(T) == typeof(double)) CudaCalls.atomicAdd(ref As<T, double>(ref address), Value<T, double>(value));
        else if (typeof(T) == typeof(Half)) CudaCalls.atomicAdd(ref As<T, Half>(ref address), Value<T, Half>(value));
        else if (typeof(T) == typeof(Half2)) CudaCalls.atomicAdd(ref As<T, Half2>(ref address), Value<T, Half2>(value));
        else if (typeof(T) == typeof(BFloat16)) CudaCalls.atomicAdd(ref As<T, BFloat16>(ref address), Value<T, BFloat16>(value));
        else if (typeof(T) == typeof(BFloat16x2)) CudaCalls.atomicAdd(ref As<T, BFloat16x2>(ref address), Value<T, BFloat16x2>(value));
        else throw Unsupported<T>("atomic_add");
    }

    internal static void ApplySub<T>(ref T address, T value)
    {
        if (typeof(T) == typeof(int)) CudaCalls.atomicSub(ref As<T, int>(ref address), Value<T, int>(value));
        else if (typeof(T) == typeof(uint)) CudaCalls.atomicSub(ref As<T, uint>(ref address), Value<T, uint>(value));
        else throw Unsupported<T>("atomic_sub");
    }

    internal static void ApplyAnd<T>(ref T address, T value)
    {
        if (typeof(T) == typeof(int)) CudaCalls.atomicAnd(ref As<T, int>(ref address), Value<T, int>(value));
        else if (typeof(T) == typeof(uint)) CudaCalls.atomicAnd(ref As<T, uint>(ref address), Value<T, uint>(value));
        else if (typeof(T) == typeof(ulong)) CudaCalls.atomicAnd(ref As<T, ulong>(ref address), Value<T, ulong>(value));
        else throw Unsupported<T>("atomic_and");
    }

    internal static void ApplyOr<T>(ref T address, T value)
    {
        if (typeof(T) == typeof(int)) CudaCalls.atomicOr(ref As<T, int>(ref address), Value<T, int>(value));
        else if (typeof(T) == typeof(uint)) CudaCalls.atomicOr(ref As<T, uint>(ref address), Value<T, uint>(value));
        else if (typeof(T) == typeof(ulong)) CudaCalls.atomicOr(ref As<T, ulong>(ref address), Value<T, ulong>(value));
        else throw Unsupported<T>("atomic_or");
    }

    internal static void ApplyXor<T>(ref T address, T value)
    {
        if (typeof(T) == typeof(int)) CudaCalls.atomicXor(ref As<T, int>(ref address), Value<T, int>(value));
        else if (typeof(T) == typeof(uint)) CudaCalls.atomicXor(ref As<T, uint>(ref address), Value<T, uint>(value));
        else if (typeof(T) == typeof(ulong)) CudaCalls.atomicXor(ref As<T, ulong>(ref address), Value<T, ulong>(value));
        else throw Unsupported<T>("atomic_xor");
    }

    internal static void ApplyMax<T>(ref T address, T value)
    {
        if (typeof(T) == typeof(int)) CudaCalls.atomicMax(ref As<T, int>(ref address), Value<T, int>(value));
        else if (typeof(T) == typeof(uint)) CudaCalls.atomicMax(ref As<T, uint>(ref address), Value<T, uint>(value));
        else if (typeof(T) == typeof(ulong)) CudaCalls.atomicMax(ref As<T, ulong>(ref address), Value<T, ulong>(value));
        else if (typeof(T) == typeof(long)) CudaCalls.atomicMax(ref As<T, long>(ref address), Value<T, long>(value));
        else throw Unsupported<T>("atomic_max");
    }

    internal static void ApplyMin<T>(ref T address, T value)
    {
        if (typeof(T) == typeof(int)) CudaCalls.atomicMin(ref As<T, int>(ref address), Value<T, int>(value));
        else if (typeof(T) == typeof(uint)) CudaCalls.atomicMin(ref As<T, uint>(ref address), Value<T, uint>(value));
        else if (typeof(T) == typeof(ulong)) CudaCalls.atomicMin(ref As<T, ulong>(ref address), Value<T, ulong>(value));
        else if (typeof(T) == typeof(long)) CudaCalls.atomicMin(ref As<T, long>(ref address), Value<T, long>(value));
        else throw Unsupported<T>("atomic_min");
    }

    internal static T AtomicRead<T>(ref T address, memory_order order)
    {
        if (order == memory_order.acquire)
        {
            Thread.MemoryBarrier();
        }

        if (typeof(T) == typeof(int)) return AsVal<int, T>(Volatile.Read(ref As<T, int>(ref address)));
        if (typeof(T) == typeof(uint)) return AsVal<uint, T>(Volatile.Read(ref As<T, uint>(ref address)));
        if (typeof(T) == typeof(long)) return AsVal<long, T>(Volatile.Read(ref As<T, long>(ref address)));
        if (typeof(T) == typeof(ulong)) return AsVal<ulong, T>(Volatile.Read(ref As<T, ulong>(ref address)));
        if (typeof(T) == typeof(short)) return AsVal<short, T>(Volatile.Read(ref As<T, short>(ref address)));
        if (typeof(T) == typeof(ushort)) return AsVal<ushort, T>(Volatile.Read(ref As<T, ushort>(ref address)));
        if (typeof(T) == typeof(sbyte)) return AsVal<sbyte, T>(Volatile.Read(ref As<T, sbyte>(ref address)));
        if (typeof(T) == typeof(byte)) return AsVal<byte, T>(Volatile.Read(ref As<T, byte>(ref address)));
        if (typeof(T) == typeof(float)) return AsVal<float, T>(Volatile.Read(ref As<T, float>(ref address)));
        if (typeof(T) == typeof(double)) return AsVal<double, T>(Volatile.Read(ref As<T, double>(ref address)));
        var result = address;
        Thread.MemoryBarrier();
        return result;
    }

    internal static void AtomicWrite<T>(ref T address, T value, memory_order order)
    {
        if (typeof(T) == typeof(int)) Volatile.Write(ref As<T, int>(ref address), Value<T, int>(value));
        else if (typeof(T) == typeof(uint)) Volatile.Write(ref As<T, uint>(ref address), Value<T, uint>(value));
        else if (typeof(T) == typeof(long)) Volatile.Write(ref As<T, long>(ref address), Value<T, long>(value));
        else if (typeof(T) == typeof(ulong)) Volatile.Write(ref As<T, ulong>(ref address), Value<T, ulong>(value));
        else if (typeof(T) == typeof(short)) Volatile.Write(ref As<T, short>(ref address), Value<T, short>(value));
        else if (typeof(T) == typeof(ushort)) Volatile.Write(ref As<T, ushort>(ref address), Value<T, ushort>(value));
        else if (typeof(T) == typeof(sbyte)) Volatile.Write(ref As<T, sbyte>(ref address), Value<T, sbyte>(value));
        else if (typeof(T) == typeof(byte)) Volatile.Write(ref As<T, byte>(ref address), Value<T, byte>(value));
        else if (typeof(T) == typeof(float)) Volatile.Write(ref As<T, float>(ref address), Value<T, float>(value));
        else if (typeof(T) == typeof(double)) Volatile.Write(ref As<T, double>(ref address), Value<T, double>(value));
        else
        {
            Thread.MemoryBarrier();
            address = value;
        }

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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ref TTo As<TFrom, TTo>(ref TFrom value) => ref Unsafe.As<TFrom, TTo>(ref value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TTo Value<TFrom, TTo>(TFrom value) => Unsafe.As<TFrom, TTo>(ref value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TTo AsVal<TFrom, TTo>(TFrom value) => Unsafe.As<TFrom, TTo>(ref value);

    private static NotSupportedException Unsupported<T>(string op) =>
        new($"{op} is not supported for element type {typeof(T).Name}.");
}
