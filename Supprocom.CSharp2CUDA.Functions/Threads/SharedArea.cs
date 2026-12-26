using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// The shared memory of a launch: a pinned array, so that it never moves, for each __shared__ variable and one
/// for the dynamic bytes, each made when a thread first asks for it. Blocks run one after another and use the
/// variables' arrays again.
/// </summary>
internal sealed class SharedArea(int dynamicBytes)
{
    private readonly Lock _gate = new();
    private readonly Dictionary<(string Name, string File, string Member), Variable> _variables = [];
    private Variable? _dynamic;

    // All arrays. Replaced as a whole when one is added, so that Contains reads it without the lock.
    private (Array Array, nint Start, int Bytes)[] _arrays = [];

    /// <summary>The variable of this name in this method, the same for every thread that asks.</summary>
    public Span<T> Get<T>((string Name, string File, string Member) key, int length)
        where T : unmanaged
    {
        lock (_gate)
        {
            if (!_variables.TryGetValue(key, out var stored))
            {
                stored = new Variable<T>(Allocate<T>(length));
                _variables.Add(key, stored);
            }

            // The array is wrapped, since an int[] by itself would pass for a uint[] in this pattern.
            return stored is Variable<T> variable && variable.Array.Length == length
                ? variable.Array
                : throw new InvalidOperationException(
                    $"The shared variable '{key.Name}' of {key.Member} is {stored}, not {typeof(T)}[{length}].");
        }
    }

    /// <summary>The dynamic bytes as elements of <typeparamref name="T"/>, the same type for a whole block.</summary>
    public Span<T> Dynamic<T>()
        where T : unmanaged
    {
        lock (_gate)
        {
            _dynamic ??= new Variable<T>(Allocate<T>(dynamicBytes / Unsafe.SizeOf<T>()));
            return _dynamic is Variable<T> variable
                ? variable.Array
                : throw new InvalidOperationException(
                    $"The dynamic shared memory of this block is {_dynamic}, not {typeof(T)}. " +
                    "MemoryMarshal.Cast gives another view of the same memory.");
        }
    }

    /// <summary>Whether the location lies in one of the arrays.</summary>
    public unsafe bool Contains<T>(ref readonly T location) =>
        // The arrays are pinned, so this holds for a location elsewhere too, wherever the collector moves it.
        Contains((nint)Unsafe.AsPointer(ref Unsafe.AsRef(in location)));

    /// <summary>Whether the address lies in one of the arrays.</summary>
    public bool Contains(nint address)
    {
        foreach (var (_, start, bytes) in Volatile.Read(ref _arrays))
        {
            if (address >= start && address < start + bytes)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Makes the memory ready for the next block: all zero. No thread may be running.</summary>
    public void StartBlock()
    {
        _arrays = [.. _arrays.Where(entry => entry.Array != _dynamic?.Untyped)];
        _dynamic = null;
        foreach (var (array, _, _) in _arrays)
        {
            Array.Clear(array);
        }
    }

    // A new pinned array starts at a multiple of 8. A type that is aligned to 16 needs every second such address,
    // and shifting by elements of 16 bytes can't reach it, so arrays are made until one starts there. The others
    // stay referenced until then, so that the next one can't take their place.
    private T[] Allocate<T>(int length)
        where T : unmanaged
    {
        if (length == 0)
        {
            return [];
        }

        var byteLength = checked(length * Unsafe.SizeOf<T>());
        var alignment = Unsafe.SizeOf<AfterByte<T>>() - Unsafe.SizeOf<T>();
        var elsewhere = new List<Array>();
        var array = GC.AllocateArray<T>(length, pinned: true);
        var start = Marshal.UnsafeAddrOfPinnedArrayElement(array, 0);
        while (start % alignment != 0)
        {
            elsewhere.Add(array);
            elsewhere.Add(GC.AllocateArray<byte>(0, pinned: true));
            array = GC.AllocateArray<T>(length, pinned: true);
            start = Marshal.UnsafeAddrOfPinnedArrayElement(array, 0);
        }

        Volatile.Write(ref _arrays, [.. _arrays, (array, start, byteLength)]);
        return array;
    }

    private abstract class Variable(Array untyped)
    {
        public Array Untyped { get; } = untyped;
    }

    private sealed class Variable<T>(T[] array) : Variable(array)
    {
        public T[] Array { get; } = array;

        public override string ToString() => $"{typeof(T)}[{Array.Length}]";
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct AfterByte<T>
        where T : unmanaged
    {
        public readonly byte First;
        public readonly T Value;
    }
}
