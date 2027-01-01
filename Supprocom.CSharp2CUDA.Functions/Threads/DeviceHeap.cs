using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Process-wide native device heap shared across all threads, blocks, and launches, plus per-thread
/// <c>alloca</c> tracking freed when each thread's kernel call ends.
/// </summary>
internal static unsafe class DeviceHeap
{
    // UGG override: UGG7001
    // Why: 8 MiB (8388608 bytes) is CUDA's default device malloc heap size, and callers can override it via CudaCalls.cudaDeviceSetLimit.
    public const long DefaultLimitBytes = 8 * 1024 * 1024;

    // UGG override: UGG7001
    // Why: the device heap specification requires every allocated pointer to be aligned to at least 16 bytes and rounded up to multiples of 16.
    private const nuint MinimumAlignment = 16;
    private const nuint BaseAlignment = 4096;

    private static readonly Lock Gate = new();
    private static readonly Dictionary<nuint, (nuint Offset, nuint Size)> Allocations = [];
    private static readonly List<(nuint Start, nuint Length)> FreeBlocks = [];

    private static byte* _base;
    private static nuint _capacity;
    private static long _limit = DefaultLimitBytes;
    private static long _liveAllocaBytes;

    [ThreadStatic]
    private static List<(nint Pointer, nuint Bytes)>? _threadAlloca;

    public static long LimitBytes
    {
        get
        {
            lock (Gate)
            {
                return _limit;
            }
        }
    }

    // The size is fixed once the heap has been reserved.
    public static bool TrySetLimit(long value)
    {
        lock (Gate)
        {
            if (_base is not null)
            {
                return false;
            }

            _limit = value;
            return true;
        }
    }

    // Gives a reserved heap back, only when nothing in it is allocated, so that a test can set another size.
    public static bool ReleaseIfUnused()
    {
        lock (Gate)
        {
            if (Allocations.Count != 0)
            {
                return false;
            }

            if (_base is not null)
            {
                NativeMemory.AlignedFree(_base);
                _base = null;
            }

            _capacity = 0;
            FreeBlocks.Clear();
            return true;
        }
    }

    public static long LiveAllocaBytes => Volatile.Read(ref _liveAllocaBytes);

    public static nuint Allocate(nuint size, nuint align)
    {
        if (align == 0 || !BitOperations.IsPow2(align))
        {
            return 0;
        }

        if (!TryRoundUp16(size, out var roundedSize))
        {
            return 0;
        }

        var effectiveAlign = align < MinimumAlignment ? MinimumAlignment : align;
        lock (Gate)
        {
            if ((ulong)roundedSize > (ulong)_limit)
            {
                return 0;
            }

            EnsureReserved();
            return TryReserveLocked(roundedSize, effectiveAlign);
        }
    }

    public static nuint Calloc(nuint num, nuint size)
    {
        if (num != 0 && size > nuint.MaxValue / num)
        {
            return 0;
        }

        var total = num * size;
        var result = Allocate(total, MinimumAlignment);
        if (result != 0 && total != 0)
        {
            NativeMemory.Clear((void*)result, total);
        }

        return result;
    }

    public static void Free(nuint address)
    {
        if (address != 0)
        {
            lock (Gate)
            {
                if (!Allocations.Remove(address, out var allocation))
                {
                    throw new InvalidOperationException("Pointer is not a live allocation from the device heap.");
                }

                InsertAndCoalesce(allocation.Offset, allocation.Size);
            }
        }
    }

    public static nuint Alloca(nuint size)
    {
        if (!TryRoundUp16(size, out var roundedSize))
        {
            throw new InvalidOperationException("The requested alloca size overflows.");
        }

        var pointer = NativeMemory.AlignedAlloc(roundedSize, MinimumAlignment);
        (_threadAlloca ??= []).Add(((nint)pointer, roundedSize));
        Interlocked.Add(ref _liveAllocaBytes, checked((long)roundedSize));
        return (nuint)pointer;
    }

    public static void FreeAlloca()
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

    private static bool TryRoundUp16(nuint size, out nuint rounded)
    {
        if (size == 0)
        {
            rounded = MinimumAlignment;
            return true;
        }

        rounded = (size + (MinimumAlignment - 1)) & ~(MinimumAlignment - 1);
        return rounded >= size;
    }

    private static void EnsureReserved()
    {
        if (_base is not null)
        {
            return;
        }

        _capacity = checked((nuint)_limit);
        _base = (byte*)NativeMemory.AlignedAlloc(_capacity, BaseAlignment);
        FreeBlocks.Add((0, _capacity));
    }

    private static nuint TryReserveLocked(nuint roundedSize, nuint effectiveAlign)
    {
        var baseAddress = (nuint)_base;
        var mask = effectiveAlign - 1;
        for (var i = 0; i < FreeBlocks.Count; i++)
        {
            var (start, length) = FreeBlocks[i];
            var absoluteStart = baseAddress + start;
            var remainder = absoluteStart & mask;
            var padding = remainder == 0 ? 0 : effectiveAlign - remainder;
            if (padding >= length || length - padding < roundedSize)
            {
                continue;
            }

            var allocStart = start + padding;
            var allocEnd = allocStart + roundedSize;
            ReplaceFreeRange(i, start, allocStart, allocEnd, start + length);

            var pointer = baseAddress + allocStart;
            Allocations.Add(pointer, (allocStart, roundedSize));
            return pointer;
        }

        return 0;
    }

    private static void ReplaceFreeRange(int index, nuint start, nuint allocStart, nuint allocEnd, nuint rangeEnd)
    {
        var hasBefore = allocStart > start;
        var hasAfter = allocEnd < rangeEnd;
        if (hasBefore && hasAfter)
        {
            FreeBlocks[index] = (start, allocStart - start);
            FreeBlocks.Insert(index + 1, (allocEnd, rangeEnd - allocEnd));
        }
        else if (hasBefore)
        {
            FreeBlocks[index] = (start, allocStart - start);
        }
        else if (hasAfter)
        {
            FreeBlocks[index] = (allocEnd, rangeEnd - allocEnd);
        }
        else
        {
            FreeBlocks.RemoveAt(index);
        }
    }

    private static void InsertAndCoalesce(nuint offset, nuint size)
    {
        var index = 0;
        while (index < FreeBlocks.Count && FreeBlocks[index].Start < offset)
        {
            index++;
        }

        var end = offset + size;
        var mergePrev = index > 0 && FreeBlocks[index - 1].Start + FreeBlocks[index - 1].Length == offset;
        var mergeNext = index < FreeBlocks.Count && end == FreeBlocks[index].Start;

        if (mergePrev && mergeNext)
        {
            var prev = FreeBlocks[index - 1];
            var next = FreeBlocks[index];
            FreeBlocks[index - 1] = (prev.Start, prev.Length + size + next.Length);
            FreeBlocks.RemoveAt(index);
        }
        else if (mergePrev)
        {
            var prev = FreeBlocks[index - 1];
            FreeBlocks[index - 1] = (prev.Start, prev.Length + size);
        }
        else if (mergeNext)
        {
            var next = FreeBlocks[index];
            FreeBlocks[index] = (offset, size + next.Length);
        }
        else
        {
            FreeBlocks.Insert(index, (offset, size));
        }
    }
}
