using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// The shared memory of a block: a pinned array, so that it never moves, for each __shared__ variable and one
/// for the dynamic bytes, each made when a thread first asks for it. When a launch reuses a block across waves,
/// it clears the variables' arrays and drops the dynamic view between waves.
/// </summary>
internal sealed class SharedArea(int dynamicBytes)
{
    private const int PinnedArrayAlignmentBytes = 8;

    private readonly Lock _gate = new();
    private readonly Dictionary<(string Name, string File, string Member), Variable> _variables = [];
    private Variable? _dynamic;

    // All non-empty arrays. Replaced as a whole when one is added, so that Contains and TryLocate read it without the lock.
    private Variable[] _arrays = [];

    /// <summary>The variable of this name in this method, the same for every thread that asks.</summary>
    public Span<T> Get<T>((string Name, string File, string Member) key, int length)
        where T : unmanaged =>
        GetOrCreateVariable<T>(key, length).Array;

    /// <summary>The dynamic bytes as elements of <typeparamref name="T"/>, the same type for a whole block.</summary>
    public Span<T> Dynamic<T>()
        where T : unmanaged =>
        GetOrCreateDynamic<T>().Array;

    /// <summary>Whether the location lies in one of the arrays.</summary>
    public unsafe bool Contains<T>(ref readonly T location) =>
        // The arrays are pinned, so this holds for a location elsewhere too, wherever the collector moves it.
        Contains((nint)Unsafe.AsPointer(ref Unsafe.AsRef(in location)));

    /// <summary>Whether the address lies in one of the arrays.</summary>
    public bool Contains(nint address) => TryLocate(address, out _, out _);

    /// <summary>Finds the shared variable and byte offset containing <paramref name="address"/>.</summary>
    public bool TryLocate(nint address, [NotNullWhen(true)] out Variable? variable, out int byteOffset)
    {
        foreach (var entry in Volatile.Read(ref _arrays))
        {
            if (address >= entry.Start && address < entry.Start + entry.ByteLength)
            {
                variable = entry;
                byteOffset = checked((int)(address - entry.Start));
                return true;
            }
        }

        variable = null;
        byteOffset = 0;
        return false;
    }

    /// <summary>Makes the memory ready for the next block: all zero. No thread may be running.</summary>
    public void StartBlock()
    {
        _arrays = [.. _arrays.Where(entry => entry != _dynamic)];
        _dynamic = null;
        foreach (var entry in _arrays)
        {
            Array.Clear(entry.Untyped);
        }
    }

    private Variable<T> GetOrCreateVariable<T>((string Name, string File, string Member) key, int length)
        where T : unmanaged
    {
        lock (_gate)
        {
            if (!_variables.TryGetValue(key, out var stored))
            {
                var (array, start, bytes) = Allocate<T>(length);
                stored = new Variable<T>(array, key, isDynamic: false, start, bytes);
                _variables.Add(key, stored);
                if (bytes > 0)
                {
                    Publish(stored);
                }
            }

            // The array is wrapped, since an int[] by itself would pass for a uint[] in this pattern.
            return stored is Variable<T> variable && variable.Array.Length == length
                ? variable
                : throw new InvalidOperationException(
                    $"The shared variable '{key.Name}' of {key.Member} is {stored}, not {typeof(T)}[{length}].");
        }
    }

    private Variable<T> GetOrCreateDynamic<T>()
        where T : unmanaged
    {
        lock (_gate)
        {
            if (_dynamic is null)
            {
                var (array, start, bytes) = Allocate<T>(dynamicBytes / Unsafe.SizeOf<T>());
                var variable = new Variable<T>(array, key: null, isDynamic: true, start, bytes);
                _dynamic = variable;
                if (bytes > 0)
                {
                    Publish(variable);
                }
            }

            return _dynamic is Variable<T> typed
                ? typed
                : throw new InvalidOperationException(
                    $"The dynamic shared memory of this block is {_dynamic}, not {typeof(T)}. " +
                    "MemoryMarshal.Cast gives another view of the same memory.");
        }
    }

    private void Publish(Variable variable) =>
        Volatile.Write(ref _arrays, [.. _arrays, variable]);

    // A new pinned array starts at a multiple of 8. Types aligned to 16 or 32 bytes need an address on that
    // boundary, so arrays are allocated with cycling filler lengths 0, 8, 16, 24 until one aligns. The rejected
    // arrays stay referenced until then, so that the next allocation cannot reuse their address.
    private static (T[] Array, nint Start, int Bytes) Allocate<T>(int length)
        where T : unmanaged
    {
        if (length == 0)
        {
            return ([], 0, 0);
        }

        var byteLength = checked(length * Unsafe.SizeOf<T>());
        var alignment = Unsafe.SizeOf<AfterByte<T>>() - Unsafe.SizeOf<T>();
        var elsewhere = new List<Array>();
        var array = GC.AllocateArray<T>(length, pinned: true);
        var start = Marshal.UnsafeAddrOfPinnedArrayElement(array, 0);
        var filler = 0;
        while (start % alignment != 0)
        {
            elsewhere.Add(array);
            elsewhere.Add(GC.AllocateArray<byte>(filler, pinned: true));
            filler = (filler + PinnedArrayAlignmentBytes) % alignment;
            array = GC.AllocateArray<T>(length, pinned: true);
            start = Marshal.UnsafeAddrOfPinnedArrayElement(array, 0);
        }

        return (array, start, byteLength);
    }

    /// <summary>A pinned shared-memory variable allocated in a block.</summary>
    public abstract class Variable(
        Array untyped,
        (string Name, string File, string Member)? key,
        bool isDynamic,
        nint start,
        int byteLength)
    {
        public Array Untyped { get; } = untyped;

        protected (string Name, string File, string Member)? Key { get; } = key;

        protected bool IsDynamic { get; } = isDynamic;

        public nint Start { get; } = start;

        public int ByteLength { get; } = byteLength;

        /// <summary>Ensures the same variable exists in <paramref name="target"/> and returns a direct reference at <paramref name="byteOffset"/>.</summary>
        public abstract ref T MapRef<T>(SharedArea target, int byteOffset)
            where T : unmanaged;

        /// <summary>Ensures the same variable exists in <paramref name="target"/> and returns a direct span at <paramref name="byteOffset"/>.</summary>
        public abstract Span<T> MapSpan<T>(SharedArea target, int byteOffset, int length)
            where T : unmanaged;
    }

    private sealed class Variable<T>(
        T[] array,
        (string Name, string File, string Member)? key,
        bool isDynamic,
        nint start,
        int byteLength) : Variable(array, key, isDynamic, start, byteLength)
        where T : unmanaged
    {
        public T[] Array { get; } = array;

        public override ref TElement MapRef<TElement>(SharedArea target, int byteOffset)
        {
            var destination = EnsureVariable(target);
            var bytes = MemoryMarshal.AsBytes(destination.Array.AsSpan());
            // UGG override: UGG4002
            // Why: maps a bounds-checked byte slice of the block's shared-memory array to the caller's unmanaged element type.
            return ref MemoryMarshal.Cast<byte, TElement>(bytes.Slice(byteOffset, Unsafe.SizeOf<TElement>()))[0];
        }

        public override Span<TElement> MapSpan<TElement>(SharedArea target, int byteOffset, int length)
        {
            var destination = EnsureVariable(target);
            var bytes = MemoryMarshal.AsBytes(destination.Array.AsSpan());
            var sliceBytes = checked(length * Unsafe.SizeOf<TElement>());
            // UGG override: UGG4002
            // Why: maps a bounds-checked byte slice of the block's shared-memory array to a typed span of the caller's unmanaged element type.
            return MemoryMarshal.Cast<byte, TElement>(bytes.Slice(byteOffset, sliceBytes));
        }

        public override string ToString() => $"{typeof(T)}[{Array.Length}]";

        private Variable<T> EnsureVariable(SharedArea target)
        {
            if (IsDynamic)
            {
                return target.GetOrCreateDynamic<T>();
            }

            var variableKey = Key ?? throw new UnreachableException("Non-dynamic shared variable must have a key.");
            return target.GetOrCreateVariable<T>(variableKey, Array.Length);
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct AfterByte<T>
        where T : unmanaged
    {
        public readonly byte First;
        public readonly T Value;
    }
}
