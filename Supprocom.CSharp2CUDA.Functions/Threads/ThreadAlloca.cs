using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Per-thread <c>alloca</c> storage, freed when each thread's kernel call ends.</summary>
internal static unsafe class ThreadAlloca
{
    private static long _liveAllocaBytes;

    [ThreadStatic]
    private static List<(nint Pointer, nuint Bytes)>? _threadAlloca;

    public static long LiveAllocaBytes => Volatile.Read(ref _liveAllocaBytes);

    public static nuint Alloca(nuint size)
    {
        if (!DeviceHeap.TryRoundUp16(size, out var roundedSize))
        {
            throw new InvalidOperationException("The requested alloca size overflows.");
        }

        var pointer = NativeMemory.AlignedAlloc(roundedSize, DeviceHeap.MinimumAlignment);
        (_threadAlloca ??= []).Add(((nint)pointer, roundedSize));
        Interlocked.Add(ref _liveAllocaBytes, checked((long)roundedSize));
        return (nuint)pointer;
    }

    internal static List<(nint Pointer, nuint Bytes)>? PushAllocaFrame()
    {
        var previous = _threadAlloca;
        _threadAlloca = null;
        return previous;
    }

    internal static void PopAllocaFrame(List<(nint Pointer, nuint Bytes)>? previous)
    {
        FreeAlloca();
        _threadAlloca = previous;
    }

    private static void FreeAlloca()
    {
        var list = _threadAlloca;
        if (list is null || list.Count == 0)
        {
            return;
        }

        var freed = 0L;
        foreach (var (pointer, bytes) in list)
        {
            NativeMemory.AlignedFree((void*)pointer);
            freed += (long)bytes;
        }

        list.Clear();
        Interlocked.Add(ref _liveAllocaBytes, -freed);
    }
}
