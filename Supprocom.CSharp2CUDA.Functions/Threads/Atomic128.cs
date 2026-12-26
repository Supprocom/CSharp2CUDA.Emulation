using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Serializes 128-bit atomic operations across threads. C# / .NET has no portable lock-free 16-byte
/// <see cref="Interlocked"/> across all CPUs, so a process-wide lock provides tear-free, sequentially consistent
/// 128-bit accesses.
/// </summary>
internal static class Atomic128
{
    private static readonly Lock Gate = new();
    private static readonly int ByteSize = Unsafe.SizeOf<UInt128>();

    public static T Load<T>(ref T address)
        where T : unmanaged
    {
        CudaThread.ThrowIfStopped();
        lock (Gate)
        {
            return Unsafe.BitCast<UInt128, T>(ReadBits(ref address));
        }
    }

    public static void Store<T>(ref T address, T value)
        where T : unmanaged
    {
        CudaThread.ThrowIfStopped();
        lock (Gate)
        {
            WriteBits(ref address, Unsafe.BitCast<T, UInt128>(value));
        }
    }

    public static T Exchange<T>(ref T address, T value)
        where T : unmanaged
    {
        CudaThread.ThrowIfStopped();
        lock (Gate)
        {
            var old = ReadBits(ref address);
            WriteBits(ref address, Unsafe.BitCast<T, UInt128>(value));
            return Unsafe.BitCast<UInt128, T>(old);
        }
    }

    public static T CompareExchange<T>(ref T address, T compare, T value)
        where T : unmanaged
    {
        CudaThread.ThrowIfStopped();
        lock (Gate)
        {
            var old = ReadBits(ref address);
            if (old == Unsafe.BitCast<T, UInt128>(compare))
            {
                WriteBits(ref address, Unsafe.BitCast<T, UInt128>(value));
            }

            return Unsafe.BitCast<UInt128, T>(old);
        }
    }

    public static bool TryCompareExchange<T>(ref T address, ref T expected, T desired)
        where T : unmanaged
    {
        CudaThread.ThrowIfStopped();
        lock (Gate)
        {
            var old = ReadBits(ref address);
            if (old == Unsafe.BitCast<T, UInt128>(expected))
            {
                WriteBits(ref address, Unsafe.BitCast<T, UInt128>(desired));
                return true;
            }

            expected = Unsafe.BitCast<UInt128, T>(old);
            return false;
        }
    }

    private static unsafe UInt128 ReadBits<T>(ref T address)
        where T : unmanaged
    {
        UInt128 bits = default;
        fixed (T* pointer = &address)
        {
            Buffer.MemoryCopy(pointer, &bits, ByteSize, ByteSize);
        }

        return bits;
    }

    private static unsafe void WriteBits<T>(ref T address, UInt128 bits)
        where T : unmanaged
    {
        fixed (T* pointer = &address)
        {
            Buffer.MemoryCopy(&bits, pointer, ByteSize, ByteSize);
        }
    }
}
