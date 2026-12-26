namespace Supprocom.CSharp2CUDA.Functions;

internal static class TileShape
{
    // UGG override: UGG7001
    // Why: CUDA Tile shapes in this API support ranks 1..4 (matching shape<D0>..shape<D0,D1,D2,D3>) and unit extent 1 broadcasts along an axis.
    internal const int
        Rank1 = 1,
        Rank2 = 2,
        Rank3 = 3,
        MaxRank = 4,
        UnitExtent = 1;

    internal static int[] Dims<S>()
        where S : struct, IShape
    {
        var s = default(S);
        return s.Rank switch
        {
            Rank1 => [s.Dim0],
            Rank2 => [s.Dim0, s.Dim1],
            Rank3 => [s.Dim0, s.Dim1, s.Dim2],
            MaxRank => [s.Dim0, s.Dim1, s.Dim2, s.Dim3],
            _ => throw new InvalidOperationException($"Unsupported tile rank {s.Rank}."),
        };
    }

    internal static int Count<S>()
        where S : struct, IShape
    {
        var dims = Dims<S>();
        var total = 1;
        foreach (var dim in dims)
        {
            total *= dim;
        }

        return total;
    }

    internal static int[] Strides(int[] dims)
    {
        var strides = new int[dims.Length];
        var stride = 1;
        for (var i = dims.Length - 1; i >= 0; i--)
        {
            strides[i] = stride;
            stride *= dims[i];
        }

        return strides;
    }

    internal static int LinearIndex(int[] coords, int[] strides)
    {
        var index = 0;
        for (var i = 0; i < coords.Length; i++)
        {
            index += coords[i] * strides[i];
        }

        return index;
    }

    internal static void Unravel(int linear, int[] dims, int[] coords)
    {
        var rem = linear;
        for (var i = dims.Length - 1; i >= 0; i--)
        {
            coords[i] = rem % dims[i];
            rem /= dims[i];
        }
    }

    internal static bool EqualDims(int[] a, int[] b)
    {
        if (a.Length != b.Length)
        {
            return false;
        }

        for (var i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i])
            {
                return false;
            }
        }

        return true;
    }

    internal static int[] BroadcastDims(int[] a, int[] b, string paramName)
    {
        var rank = Math.Max(a.Length, b.Length);
        var result = new int[rank];
        for (var i = 0; i < rank; i++)
        {
            if (i < rank - a.Length)
            {
                result[i] = i < rank - b.Length ? UnitExtent : b[i - (rank - b.Length)];
            }
            else if (i < rank - b.Length)
            {
                result[i] = a[i - (rank - a.Length)];
            }
            else
            {
                var da = a[i - (rank - a.Length)];
                var db = b[i - (rank - b.Length)];
                if (da != db && da != UnitExtent && db != UnitExtent)
                {
                    throw new ArgumentException("Tile shapes are not broadcast-compatible.", paramName);
                }

                result[i] = Math.Max(da, db);
            }
        }

        return result;
    }

    internal static int BroadcastSourceIndex(int[] outCoords, int outRank, int[] srcDims, int[] srcStrides)
    {
        var offset = outRank - srcDims.Length;
        var index = 0;
        for (var i = 0; i < srcDims.Length; i++)
        {
            var coord = srcDims[i] == UnitExtent ? 0 : outCoords[offset + i];
            index += coord * srcStrides[i];
        }

        return index;
    }

    internal static void ValidateAxis(int axis, int rank)
    {
        if (axis < 0 || axis >= rank)
        {
            throw new ArgumentOutOfRangeException(nameof(axis), axis, $"Axis must be in 0..{rank - 1}.");
        }
    }

    internal static void ValidateSameShape<SR>(int[] expected, string paramName)
        where SR : struct, IShape
    {
        var actual = Dims<SR>();
        if (!EqualDims(actual, expected))
        {
            throw new ArgumentException("Result shape does not match the operation shape.", paramName);
        }
    }
}
