using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Reinterprets a managed reference as another same-sized unmanaged type so .NET <see cref="Interlocked"/>
/// and <see cref="Volatile"/> can operate atomically on the caller's exact storage address, and holds the
/// volatile load and store by size.
/// </summary>
internal static class AtomicBits
{
    public static ref TTo As<TFrom, TTo>(ref TFrom address)
        where TFrom : unmanaged
        where TTo : unmanaged
    {
        // UGG override: UGG4002
        // Why: .NET Interlocked and Volatile only accept primitive ref types (not Half, BFloat16, or generic T), and callers already match the type or byte size before reinterpreting the address.
        return ref Unsafe.As<TFrom, TTo>(ref address);
    }

    /// <summary>
    /// Reads 1, 2, 4 or 8 bytes in one volatile access. Another size, and a value that is not
    /// <paramref name="singleWord"/>, is copied between full memory barriers.
    /// </summary>
    public static T LoadVolatile<T>(ref T address, bool singleWord = true)
    {
        switch (singleWord ? Unsafe.SizeOf<T>() : 0)
        {
            case sizeof(byte):
                return Unsafe.BitCast<byte, T>(Volatile.Read(ref Unsafe.As<T, byte>(ref address)));
            case sizeof(ushort):
                return Unsafe.BitCast<ushort, T>(Volatile.Read(ref Unsafe.As<T, ushort>(ref address)));
            case sizeof(uint):
                return Unsafe.BitCast<uint, T>(Volatile.Read(ref Unsafe.As<T, uint>(ref address)));
            case sizeof(ulong):
                return Unsafe.BitCast<ulong, T>(Volatile.Read(ref Unsafe.As<T, ulong>(ref address)));
            default:
            {
                Interlocked.MemoryBarrier();
                var value = address;
                Interlocked.MemoryBarrier();
                return value;
            }
        }
    }

    /// <summary>Writes as <see cref="LoadVolatile{T}"/> reads.</summary>
    public static void StoreVolatile<T>(ref T address, T value, bool singleWord = true)
    {
        switch (singleWord ? Unsafe.SizeOf<T>() : 0)
        {
            case sizeof(byte):
                Volatile.Write(ref Unsafe.As<T, byte>(ref address), Unsafe.BitCast<T, byte>(value));
                break;
            case sizeof(ushort):
                Volatile.Write(ref Unsafe.As<T, ushort>(ref address), Unsafe.BitCast<T, ushort>(value));
                break;
            case sizeof(uint):
                Volatile.Write(ref Unsafe.As<T, uint>(ref address), Unsafe.BitCast<T, uint>(value));
                break;
            case sizeof(ulong):
                Volatile.Write(ref Unsafe.As<T, ulong>(ref address), Unsafe.BitCast<T, ulong>(value));
                break;
            default:
                Interlocked.MemoryBarrier();
                address = value;
                Interlocked.MemoryBarrier();
                break;
        }
    }
}
