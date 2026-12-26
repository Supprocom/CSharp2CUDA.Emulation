using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Emulation;

/// <summary>
/// Reinterprets a managed reference as another same-sized unmanaged type so .NET <see cref="Interlocked"/>
/// and <see cref="Volatile"/> can operate atomically on the caller's exact storage address.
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
}
