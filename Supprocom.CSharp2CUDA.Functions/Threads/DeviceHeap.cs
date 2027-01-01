using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Native device heap. <see cref="Shared"/> is the process-wide one, used by all threads, blocks, and launches.
/// </summary>
internal sealed unsafe class DeviceHeap
{
    // UGG override: UGG7001
    // Why: 8 MiB (8388608 bytes) is CUDA's default device malloc heap size, and callers can override it via CudaCalls.cudaDeviceSetLimit.
    public const long DefaultLimitBytes = 8 * 1024 * 1024;

    // UGG override: UGG7001
    // Why: the device heap specification requires every allocated pointer to be aligned to at least 16 bytes and rounded up to multiples of 16.
    internal const nuint MinimumAlignment = 16;
    private const nuint BaseAlignment = 4096;

    private readonly Lock _gate = new();
    private readonly Dictionary<nuint, (nuint Offset, nuint Size)> _allocations = [];
    private readonly List<(nuint Start, nuint Length)> _freeBlocks = [];

    private byte* _base;
    private nuint _capacity;
    private long _limit = DefaultLimitBytes;

    public static DeviceHeap Shared { get; } = new();

    public long LimitBytes
    {
        get
        {
            lock (_gate)
            {
                return _limit;
            }
        }
    }

    // The size is fixed once the heap has been reserved.
    public bool TrySetLimit(long value)
    {
        lock (_gate)
        {
            // UGG override: UGG1005
            // Why: the pointer is null until the first allocation reserves the heap, and until then the size can be set.
            if (_base is not null)
            {
                return false;
            }

            _limit = value;
            return true;
        }
    }

    public nuint Allocate(nuint size, nuint align)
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
        lock (_gate)
        {
            if ((ulong)roundedSize > (ulong)_limit)
            {
                return 0;
            }

            EnsureReserved();
            return TryReserveLocked(roundedSize, effectiveAlign);
        }
    }

    public nuint Calloc(nuint num, nuint size)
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

    public void Free(nuint address)
    {
        if (address != 0)
        {
            lock (_gate)
            {
                if (!_allocations.Remove(address, out var allocation))
                {
                    throw new InvalidOperationException("Pointer is not a live allocation from the device heap.");
                }

                InsertAndCoalesce(allocation.Offset, allocation.Size);
            }
        }
    }

    internal static bool TryRoundUp16(nuint size, out nuint rounded)
    {
        if (size == 0)
        {
            rounded = MinimumAlignment;
            return true;
        }

        rounded = (size + (MinimumAlignment - 1)) & ~(MinimumAlignment - 1);
        return rounded >= size;
    }

    private void EnsureReserved()
    {
        if (_base is not null)
        {
            return;
        }

        _capacity = checked((nuint)_limit);
        _base = (byte*)NativeMemory.AlignedAlloc(_capacity, BaseAlignment);
        _freeBlocks.Add((0, _capacity));
    }

    private nuint TryReserveLocked(nuint roundedSize, nuint effectiveAlign)
    {
        var baseAddress = (nuint)_base;
        var mask = effectiveAlign - 1;
        for (var i = 0; i < _freeBlocks.Count; i++)
        {
            var (start, length) = _freeBlocks[i];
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
            _allocations.Add(pointer, (allocStart, roundedSize));
            return pointer;
        }

        return 0;
    }

    private void ReplaceFreeRange(int index, nuint start, nuint allocStart, nuint allocEnd, nuint rangeEnd)
    {
        var hasBefore = allocStart > start;
        var hasAfter = allocEnd < rangeEnd;
        if (hasBefore && hasAfter)
        {
            _freeBlocks[index] = (start, allocStart - start);
            _freeBlocks.Insert(index + 1, (allocEnd, rangeEnd - allocEnd));
        }
        else if (hasBefore)
        {
            _freeBlocks[index] = (start, allocStart - start);
        }
        else if (hasAfter)
        {
            _freeBlocks[index] = (allocEnd, rangeEnd - allocEnd);
        }
        else
        {
            _freeBlocks.RemoveAt(index);
        }
    }

    private void InsertAndCoalesce(nuint offset, nuint size)
    {
        var index = 0;
        while (index < _freeBlocks.Count && _freeBlocks[index].Start < offset)
        {
            index++;
        }

        var end = offset + size;
        var mergePrev = index > 0 && _freeBlocks[index - 1].Start + _freeBlocks[index - 1].Length == offset;
        var mergeNext = index < _freeBlocks.Count && end == _freeBlocks[index].Start;

        if (mergePrev && mergeNext)
        {
            var prev = _freeBlocks[index - 1];
            var next = _freeBlocks[index];
            _freeBlocks[index - 1] = (prev.Start, prev.Length + size + next.Length);
            _freeBlocks.RemoveAt(index);
        }
        else if (mergePrev)
        {
            var prev = _freeBlocks[index - 1];
            _freeBlocks[index - 1] = (prev.Start, prev.Length + size);
        }
        else if (mergeNext)
        {
            var next = _freeBlocks[index];
            _freeBlocks[index] = (offset, size + next.Length);
        }
        else
        {
            _freeBlocks.Insert(index, (offset, size));
        }
    }
}
