namespace Supprocom.CSharp2CUDA.Functions;

internal static class TileViewOps
{
    internal enum Op
    {
        Add,
        Sub,
        And,
        Or,
        Xor,
        Min,
        Max,
        Xchg,
    }

    internal static int[] ValidateChunkBases(in extents extents, int[] tileDims, ulong[] chunkStrides, uint[] idx, bool masked)
    {
        var rank = extents.Rank;
        if (idx.Length != rank || tileDims.Length != rank)
        {
            throw new ArgumentException("Index rank must match tensor_span and tile rank.", nameof(idx));
        }

        var bases = new int[rank];
        for (var k = 0; k < rank; k++)
        {
            var start = (ulong)idx[k] * chunkStrides[k];
            var ext = (ulong)extents[k];
            if (start >= ext)
            {
                throw new ArgumentOutOfRangeException(nameof(idx), start, $"Tile start on axis {k} is outside extent {ext}.");
            }

            if (!masked && start + (ulong)tileDims[k] > ext)
            {
                throw new ArgumentOutOfRangeException(nameof(idx), start, $"Unmasked tile on axis {k} extends past extent {ext}.");
            }

            bases[k] = (int)start;
        }

        return bases;
    }

    internal static ulong[] ExtentStrides(in extents extents)
    {
        var rank = extents.Rank;
        var strides = new ulong[rank];
        var stride = 1UL;
        for (var k = rank - 1; k >= 0; k--)
        {
            strides[k] = stride;
            stride *= extents[k];
        }

        return strides;
    }

    internal static ulong[] PartitionStrides(int[] tileDims)
    {
        var result = new ulong[tileDims.Length];
        for (var k = 0; k < tileDims.Length; k++)
        {
            result[k] = (ulong)tileDims[k];
        }

        return result;
    }

    // The place in memory of every element of the tile; -1 where it lies outside the extents.
    internal static int[] Places<T, TTile>(in tensor_span<T> span, ulong[] chunkStrides, uint[] idx, bool masked)
        where T : unmanaged
        where TTile : struct, IShape
    {
        var dims = TileShape.Dims<TTile>();
        var bases = ValidateChunkBases(span.Extents, dims, chunkStrides, idx, masked);
        var extStrides = ExtentStrides(span.Extents);
        var places = new int[TileShape.Count<TTile>()];
        var local = new int[dims.Length];
        var dataLength = span.Data.Length;
        for (var i = 0; i < places.Length; i++)
        {
            TileShape.Unravel(i, dims, local);
            places[i] = LinearInBounds(span.Extents, extStrides, bases, local, dataLength);
        }

        return places;
    }

    private static int LinearInBounds(
        in extents extents,
        ulong[] extStrides,
        int[] bases,
        int[] local,
        int dataLength)
    {
        var acc = 0UL;
        for (var k = 0; k < bases.Length; k++)
        {
            var coord = (ulong)bases[k] + (ulong)local[k];
            if (coord >= extents[k])
            {
                return -1;
            }

            acc += coord * extStrides[k];
        }

        if (acc >= (ulong)dataLength)
        {
            throw new ArgumentOutOfRangeException(nameof(bases), acc, "Computed element offset exceeds backing memory.");
        }

        return (int)acc;
    }

    // A null order is a plain read or write.
    internal static tile<T, TTile> Load<T, TTile>(in tensor_span<T> span, int[] places, T padValue, memory_order? order)
        where T : unmanaged
        where TTile : struct, IShape
    {
        var result = new T[places.Length];
        var memory = span.Data.Span;
        for (var i = 0; i < places.Length; i++)
        {
            var place = places[i];
            if (place < 0)
            {
                result[i] = padValue;
            }
            else
            {
                result[i] = order is { } mode ? TileAtomics.AtomicRead(ref memory[place], mode) : memory[place];
            }
        }

        return new tile<T, TTile>(result);
    }

    internal static void Store<T, TTile>(in tensor_span<T> span, int[] places, in tile<T, TTile> value, memory_order? order)
        where T : unmanaged
        where TTile : struct, IShape
    {
        var memory = span.Data.Span;
        for (var i = 0; i < places.Length; i++)
        {
            var place = places[i];
            if (place < 0)
            {
                continue;
            }

            if (order is { } mode)
            {
                TileAtomics.AtomicWrite(ref memory[place], value[i], mode);
            }
            else
            {
                memory[place] = value[i];
            }
        }
    }

    internal static tile<T, TTile> LoadChunk<T, TTile>(
        in tensor_span<T> span,
        ulong[] chunkStrides,
        uint[] idx,
        bool masked,
        bool hasPad,
        T pad)
        where T : unmanaged
        where TTile : struct, IShape =>
        Load<T, TTile>(span, Places<T, TTile>(span, chunkStrides, idx, masked), PadValue(masked, hasPad, pad), null);

    internal static void StoreChunk<T, TTile>(
        in tensor_span<T> span,
        ulong[] chunkStrides,
        in tile<T, TTile> value,
        uint[] idx,
        bool masked)
        where T : unmanaged
        where TTile : struct, IShape =>
        Store(span, Places<T, TTile>(span, chunkStrides, idx, masked), value, null);

    internal static tile<T, TTile> AtomicLoadChunk<T, TTile>(
        in tensor_span<T> span,
        ulong[] chunkStrides,
        uint[] idx,
        bool masked,
        bool hasPad,
        T pad,
        memory_order order,
        thread_scope scope)
        where T : unmanaged
        where TTile : struct, IShape
    {
        TileAtomics.ValidateLoadMode(order, scope);
        return Load<T, TTile>(span, Places<T, TTile>(span, chunkStrides, idx, masked), PadValue(masked, hasPad, pad), order);
    }

    internal static void AtomicStoreChunk<T, TTile>(
        in tensor_span<T> span,
        ulong[] chunkStrides,
        in tile<T, TTile> value,
        uint[] idx,
        bool masked,
        memory_order order,
        thread_scope scope)
        where T : unmanaged
        where TTile : struct, IShape
    {
        TileAtomics.ValidateStoreMode(order, scope);
        Store(span, Places<T, TTile>(span, chunkStrides, idx, masked), value, order);
    }

    internal static void AtomicReduceChunk<T, TTile>(
        in tensor_span<T> span,
        ulong[] chunkStrides,
        in tile<T, TTile> value,
        uint[] idx,
        bool masked,
        memory_order order,
        thread_scope scope,
        Op opKind)
        where T : unmanaged
        where TTile : struct, IShape
    {
        TileAtomics.ValidateReductionMode(order, scope);
        var places = Places<T, TTile>(span, chunkStrides, idx, masked);
        var memory = span.Data.Span;
        for (var i = 0; i < places.Length; i++)
        {
            if (places[i] >= 0)
            {
                TileAtomics.Update(ref memory[places[i]], value[i], opKind);
            }
        }
    }

    internal static T PadValue<T>(bool masked, bool hasPad, T pad)
    {
        if (!masked)
        {
            return TileArithmetic.ZeroUnchecked<T>();
        }

        return hasPad ? pad : TileArithmetic.Zero<T>();
    }
}
