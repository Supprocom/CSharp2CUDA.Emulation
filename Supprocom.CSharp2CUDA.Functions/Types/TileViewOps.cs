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

    internal static bool TryLinearInBounds(
        in extents extents,
        ulong[] extStrides,
        int[] bases,
        int[] local,
        int dataLength,
        out int linear)
    {
        var acc = 0UL;
        for (var k = 0; k < bases.Length; k++)
        {
            var coord = (ulong)bases[k] + (ulong)local[k];
            if (coord >= extents[k])
            {
                linear = 0;
                return false;
            }

            acc += coord * extStrides[k];
        }

        if (acc >= (ulong)dataLength)
        {
            throw new ArgumentOutOfRangeException(nameof(bases), acc, "Computed element offset exceeds backing memory.");
        }

        linear = (int)acc;
        return true;
    }

    internal static tile<T, TTile> LoadChunk<T, TTile>(
        in tensor_span<T> span,
        ulong[] chunkStrides,
        uint[] idx,
        bool masked,
        bool hasPad,
        T pad)
        where TTile : struct, IShape
    {
        var dims = TileShape.Dims<TTile>();
        var bases = ValidateChunkBases(span.Extents, dims, chunkStrides, idx, masked);
        var extStrides = ExtentStrides(span.Extents);
        var count = TileShape.Count<TTile>();
        var result = new T[count];
        var local = new int[dims.Length];
        var memory = span.Data.Span;
        var padValue = masked ? ResolvePad(hasPad, pad) : default!;
        for (var i = 0; i < count; i++)
        {
            TileShape.Unravel(i, dims, local);
            if (TryLinearInBounds(span.Extents, extStrides, bases, local, memory.Length, out var linear))
            {
                result[i] = memory[linear];
            }
            else
            {
                result[i] = padValue;
            }
        }

        return new tile<T, TTile>(result);
    }

    internal static void StoreChunk<T, TTile>(
        in tensor_span<T> span,
        ulong[] chunkStrides,
        in tile<T, TTile> value,
        uint[] idx,
        bool masked)
        where TTile : struct, IShape
    {
        var dims = TileShape.Dims<TTile>();
        var bases = ValidateChunkBases(span.Extents, dims, chunkStrides, idx, masked);
        var extStrides = ExtentStrides(span.Extents);
        var count = TileShape.Count<TTile>();
        var local = new int[dims.Length];
        var memory = span.Data.Span;
        for (var i = 0; i < count; i++)
        {
            TileShape.Unravel(i, dims, local);
            if (TryLinearInBounds(span.Extents, extStrides, bases, local, memory.Length, out var linear))
            {
                memory[linear] = value[i];
            }
        }
    }

    internal static tile<T, TTile> AtomicLoadChunk<T, TTile>(
        in tensor_span<T> span,
        ulong[] chunkStrides,
        uint[] idx,
        bool masked,
        bool hasPad,
        T pad,
        memory_order order,
        thread_scope scope)
        where TTile : struct, IShape
    {
        TileAtomics.ValidateLoadMode(order, scope);
        var dims = TileShape.Dims<TTile>();
        var bases = ValidateChunkBases(span.Extents, dims, chunkStrides, idx, masked);
        var extStrides = ExtentStrides(span.Extents);
        var count = TileShape.Count<TTile>();
        var result = new T[count];
        var local = new int[dims.Length];
        var memory = span.Data.Span;
        var padValue = masked ? ResolvePad(hasPad, pad) : default!;
        for (var i = 0; i < count; i++)
        {
            TileShape.Unravel(i, dims, local);
            if (TryLinearInBounds(span.Extents, extStrides, bases, local, memory.Length, out var linear))
            {
                result[i] = TileAtomics.AtomicRead(ref memory[linear], order);
            }
            else
            {
                result[i] = padValue;
            }
        }

        return new tile<T, TTile>(result);
    }

    internal static void AtomicStoreChunk<T, TTile>(
        in tensor_span<T> span,
        ulong[] chunkStrides,
        in tile<T, TTile> value,
        uint[] idx,
        bool masked,
        memory_order order,
        thread_scope scope)
        where TTile : struct, IShape
    {
        TileAtomics.ValidateStoreMode(order, scope);
        var dims = TileShape.Dims<TTile>();
        var bases = ValidateChunkBases(span.Extents, dims, chunkStrides, idx, masked);
        var extStrides = ExtentStrides(span.Extents);
        var count = TileShape.Count<TTile>();
        var local = new int[dims.Length];
        var memory = span.Data.Span;
        for (var i = 0; i < count; i++)
        {
            TileShape.Unravel(i, dims, local);
            if (TryLinearInBounds(span.Extents, extStrides, bases, local, memory.Length, out var linear))
            {
                TileAtomics.AtomicWrite(ref memory[linear], value[i], order);
            }
        }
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
        where TTile : struct, IShape
    {
        TileAtomics.ValidateReductionMode(order, scope);
        var dims = TileShape.Dims<TTile>();
        var bases = ValidateChunkBases(span.Extents, dims, chunkStrides, idx, masked);
        var extStrides = ExtentStrides(span.Extents);
        var count = TileShape.Count<TTile>();
        var local = new int[dims.Length];
        var memory = span.Data.Span;
        for (var i = 0; i < count; i++)
        {
            TileShape.Unravel(i, dims, local);
            if (TryLinearInBounds(span.Extents, extStrides, bases, local, memory.Length, out var linear))
            {
                ApplyReduce(ref memory[linear], value[i], opKind);
            }
        }
    }

    internal static T ResolvePad<T>(bool hasPad, T pad) =>
        hasPad ? pad : TileArithmetic.Zero<T>();

    private static void ApplyReduce<T>(ref T slot, T val, Op opKind)
    {
        switch (opKind)
        {
            case Op.Add:
                TileAtomics.ApplyAdd(ref slot, val);
                break;
            case Op.Sub:
                TileAtomics.ApplySub(ref slot, val);
                break;
            case Op.And:
                TileAtomics.ApplyAnd(ref slot, val);
                break;
            case Op.Or:
                TileAtomics.ApplyOr(ref slot, val);
                break;
            case Op.Xor:
                TileAtomics.ApplyXor(ref slot, val);
                break;
            case Op.Min:
                TileAtomics.ApplyMin(ref slot, val);
                break;
            default:
                TileAtomics.ApplyMax(ref slot, val);
                break;
        }
    }
}
