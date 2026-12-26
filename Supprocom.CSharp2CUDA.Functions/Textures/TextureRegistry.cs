using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Process-wide handle tables for CUDA arrays, mipmapped arrays, texture objects, and surface objects.
/// Reads take no lock so texture and surface fetches index directly into the current slot snapshot.
/// </summary>
internal static unsafe class TextureRegistry
{
    // UGG override: UGG7001
    // Why: initial capacity of the lock-free handle slot table before doubling, and bit shift packing a 32-bit generation above a 32-bit slot index in a 64-bit handle.
    private const int
        InitialSlotCapacity = 64,
        GenerationShift = 32;

    private static readonly SlotTable<TextureArrayEntry> Arrays = new(typeof(cudaArray_t));
    private static readonly SlotTable<MipmappedArrayEntry> MipmappedArrays = new(typeof(cudaMipmappedArray_t));
    private static readonly SlotTable<TextureObjectEntry> TextureObjects = new(typeof(cudaTextureObject_t));
    private static readonly SlotTable<SurfaceObjectEntry> SurfaceObjects = new(typeof(cudaSurfaceObject_t));

    public static cudaArray_t AddArray(TextureArrayEntry entry) => new(Arrays.Add(entry));

    public static cudaArray_t AddMultiPlanarArray(TextureArrayEntry parent, TextureArrayEntry[] planeEntries)
    {
        var planeHandles = new cudaArray_t[planeEntries.Length];
        var registeredCount = 0;
        try
        {
            for (var i = 0; i < planeEntries.Length; i++)
            {
                planeHandles[i] = new cudaArray_t(Arrays.Add(planeEntries[i]));
                registeredCount++;
            }

            parent.Planes = planeHandles;
            return new cudaArray_t(Arrays.Add(parent));
        }
        catch
        {
            foreach (ref var planeHandle in planeHandles.AsSpan(0, registeredCount))
            {
                Arrays.Remove(planeHandle.Handle);
            }

            NativeMemory.Free(parent.Data);
            throw;
        }
    }

    public static TextureArrayEntry GetArray(ulong handle) => Arrays.Get(handle);

    public static void FreeArray(ulong handle, string paramName)
    {
        if (handle != 0)
        {
            var entry = Arrays.RemoveIfOwned(handle, paramName);
            foreach (var plane in entry.Planes)
            {
                Arrays.Remove(plane.Handle);
            }

            NativeMemory.Free(entry.Data);
        }
    }

    public static cudaMipmappedArray_t AddMipmappedArray(
        byte* data,
        cudaChannelFormatDesc desc,
        cudaExtent extent,
        uint flags,
        nuint elementSize,
        int componentCount,
        TextureArrayEntry[] levelEntries,
        cudaArraySparseProperties sparseProperties = default)
    {
        var levels = new cudaArray_t[levelEntries.Length];
        var registeredCount = 0;
        try
        {
            for (var i = 0; i < levelEntries.Length; i++)
            {
                levels[i] = new cudaArray_t(Arrays.Add(levelEntries[i]));
                registeredCount++;
            }

            var entry = new MipmappedArrayEntry(
                data,
                desc,
                extent,
                flags,
                elementSize,
                componentCount,
                levelEntries,
                levels,
                sparseProperties);
            return new cudaMipmappedArray_t(MipmappedArrays.Add(entry));
        }
        catch
        {
            foreach (ref var levelHandle in levels.AsSpan(0, registeredCount))
            {
                Arrays.Remove(levelHandle.Handle);
            }

            NativeMemory.Free(data);
            throw;
        }
    }

    public static MipmappedArrayEntry GetMipmappedArray(ulong handle) => MipmappedArrays.Get(handle);

    public static void FreeMipmappedArray(ulong handle)
    {
        if (handle != 0)
        {
            var entry = MipmappedArrays.Remove(handle);
            foreach (var level in entry.Levels)
            {
                Arrays.Remove(level.Handle);
            }

            NativeMemory.Free(entry.Data);
        }
    }

    public static cudaTextureObject_t AddTextureObject(TextureObjectEntry entry) => new(TextureObjects.Add(entry));

    public static TextureObjectEntry GetTextureObject(ulong handle) => TextureObjects.Get(handle);

    public static void DestroyTextureObject(ulong handle)
    {
        if (handle != 0)
        {
            _ = TextureObjects.Remove(handle);
        }
    }

    public static cudaSurfaceObject_t AddSurfaceObject(SurfaceObjectEntry entry) => new(SurfaceObjects.Add(entry));

    public static SurfaceObjectEntry GetSurfaceObject(ulong handle) => SurfaceObjects.Get(handle);

    public static void DestroySurfaceObject(ulong handle)
    {
        if (handle != 0)
        {
            _ = SurfaceObjects.Remove(handle);
        }
    }

    private sealed class SlotTable<TEntry>
        where TEntry : TextureHandleEntry
    {
        private readonly Lock _gate = new();
        private readonly Stack<int> _freeSlots = new();
        private readonly Type _handleType;

        private TEntry?[] _slots = new TEntry?[InitialSlotCapacity];
        private int _nextSlot = 1;
        private uint _nextGeneration = 1;

        public SlotTable(Type handleType) => _handleType = handleType;

        public ulong Add(TEntry entry)
        {
            lock (_gate)
            {
                var slot = _freeSlots.Count > 0 ? _freeSlots.Pop() : _nextSlot++;
                var slots = _slots;
                if (slot >= slots.Length)
                {
                    var grown = new TEntry?[slots.Length * 2];
                    Array.Copy(slots, grown, slots.Length);
                    slots = grown;
                    Volatile.Write(ref _slots, grown);
                }

                var generation = _nextGeneration++;
                if (generation == 0)
                {
                    generation = _nextGeneration++;
                }

                var handle = ((ulong)generation << GenerationShift) | (uint)slot;
                entry.Handle = handle;
                Volatile.Write(ref slots[slot], entry);
                return handle;
            }
        }

        public TEntry Get(ulong handle)
        {
            ObjectDisposedException.ThrowIf(handle == 0, _handleType);

            var slots = Volatile.Read(ref _slots);
            var slot = (int)(handle & uint.MaxValue);
            ObjectDisposedException.ThrowIf((uint)slot >= (uint)slots.Length, _handleType);

            var entry = Volatile.Read(ref slots[slot]);
            ObjectDisposedException.ThrowIf(entry is null, _handleType);
            ObjectDisposedException.ThrowIf(entry.Handle != handle || Volatile.Read(ref entry.Disposed) != 0, _handleType);

            return entry;
        }

        public TEntry Remove(ulong handle)
        {
            lock (_gate)
            {
                var slot = ValidateAndGetSlot(handle, out var entry);
                ObjectDisposedException.ThrowIf(Interlocked.Exchange(ref entry.Disposed, 1) != 0, _handleType);

                Volatile.Write(ref _slots[slot], null);
                _freeSlots.Push(slot);
                return entry;
            }
        }

        public TextureArrayEntry RemoveIfOwned(ulong handle, string paramName)
        {
            lock (_gate)
            {
                var slot = ValidateAndGetSlot(handle, out var entry);
                if (entry is not TextureArrayEntry arrayEntry)
                {
                    throw new UnreachableException("RemoveIfOwned is only valid on the array handle table.");
                }
                if (!arrayEntry.OwnsMemory)
                {
                    throw new ArgumentException("Mipmap level arrays cannot be freed individually.", paramName);
                }

                ObjectDisposedException.ThrowIf(Interlocked.Exchange(ref entry.Disposed, 1) != 0, _handleType);

                Volatile.Write(ref _slots[slot], null);
                _freeSlots.Push(slot);
                return arrayEntry;
            }
        }

        private int ValidateAndGetSlot(ulong handle, out TEntry entry)
        {
            var slot = (int)(handle & uint.MaxValue);
            ObjectDisposedException.ThrowIf(handle == 0 || (uint)slot >= (uint)_slots.Length, _handleType);

            var current = _slots[slot];
            ObjectDisposedException.ThrowIf(current is null, _handleType);
            ObjectDisposedException.ThrowIf(current.Handle != handle, _handleType);

            entry = current;
            return slot;
        }
    }
}
