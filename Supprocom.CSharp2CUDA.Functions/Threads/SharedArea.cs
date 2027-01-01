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
    // UGG override: UGG7001
    // Why: the longest swizzle pattern of the PTX ISA document, 128B, starts at addresses that are multiples of 1024, so a tile's layout in a variable must not depend on where the variable happens to lie.
    private const int VariableAlignment = 1024;

    private readonly Lock _gate = new();
    private readonly Dictionary<(string Name, string File, string Member), Variable> _variables = [];
    private Variable? _dynamic;

    // All non-empty arrays. Replaced as a whole when one is added, so that Contains and TryLocate read it without the lock.
    private Variable[] _arrays = [];

    /// <summary>The variable of this name in this method, the same for every thread that asks.</summary>
    public Span<T> Get<T>((string Name, string File, string Member) key, int length)
        where T : unmanaged =>
        GetOrCreateVariable<T>(key, length).Values;

    /// <summary>The dynamic bytes as elements of <typeparamref name="T"/>, the same type for a whole block.</summary>
    public Span<T> Dynamic<T>()
        where T : unmanaged =>
        GetOrCreateDynamic<T>().Values;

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
            entry.Clear();
        }
    }

    private Variable<T> GetOrCreateVariable<T>((string Name, string File, string Member) key, int length)
        where T : unmanaged
    {
        lock (_gate)
        {
            if (!_variables.TryGetValue(key, out var stored))
            {
                stored = new Variable<T>(key, length);
                _variables.Add(key, stored);
                Publish(stored);
            }

            return stored is Variable<T> variable && variable.Values.Length == length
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
                _dynamic = new Variable<T>(key: null, dynamicBytes / Unsafe.SizeOf<T>());
                Publish(_dynamic);
            }

            return _dynamic is Variable<T> typed
                ? typed
                : throw new InvalidOperationException(
                    $"The dynamic shared memory of this block is {_dynamic}, not {typeof(T)}. " +
                    "MemoryMarshal.Cast gives another view of the same memory.");
        }
    }

    private void Publish(Variable variable)
    {
        if (variable.ByteLength > 0)
        {
            Volatile.Write(ref _arrays, [.. _arrays, variable]);
        }
    }

    public abstract class Variable
    {
        // Pinned, and long enough for an aligned start. A null key is the block's dynamic shared memory.
        private readonly byte[] _storage;
        private readonly int _offset;

        protected Variable((string Name, string File, string Member)? key, int byteLength)
        {
            Key = key;
            ByteLength = byteLength;
            _storage = GC.AllocateArray<byte>(checked(byteLength + VariableAlignment), pinned: true);
            var address = Marshal.UnsafeAddrOfPinnedArrayElement(_storage, 0);
            _offset = (int)(-address & (VariableAlignment - 1));
            Start = address + _offset;
        }

        public nint Start { get; }

        public int ByteLength { get; }

        protected (string Name, string File, string Member)? Key { get; }

        protected Span<byte> Bytes => _storage.AsSpan(_offset, ByteLength);

        public void Clear() => Bytes.Clear();

        public abstract ref T MapRef<T>(SharedArea target, int byteOffset)
            where T : unmanaged;

        public abstract Span<T> MapSpan<T>(SharedArea target, int byteOffset, int length)
            where T : unmanaged;
    }

    private sealed class Variable<T>((string Name, string File, string Member)? key, int length)
        : Variable(key, checked(length * Unsafe.SizeOf<T>()))
        where T : unmanaged
    {
        // UGG override: UGG4002
        // Why: views the variable's own bytes, a whole number of elements at an aligned address, as its unmanaged element type.
        public Span<T> Values => MemoryMarshal.Cast<byte, T>(Bytes);

        public override ref TElement MapRef<TElement>(SharedArea target, int byteOffset) =>
            ref MapSpan<TElement>(target, byteOffset, 1)[0];

        public override Span<TElement> MapSpan<TElement>(SharedArea target, int byteOffset, int length)
        {
            var bytes = MemoryMarshal.AsBytes(EnsureVariable(target).Values);

            // UGG override: UGG4002
            // Why: maps a bounds-checked byte slice of the block's shared memory to a typed span of the caller's unmanaged element type.
            return MemoryMarshal.Cast<byte, TElement>(bytes.Slice(byteOffset, checked(length * Unsafe.SizeOf<TElement>())));
        }

        public override string ToString() => $"{typeof(T)}[{Values.Length}]";

        private Variable<T> EnsureVariable(SharedArea target) =>
            Key is { } variableKey
                ? target.GetOrCreateVariable<T>(variableKey, Values.Length)
                : target.GetOrCreateDynamic<T>();
    }
}
