namespace Supprocom.CSharp2CUDA.Functions;

public static partial class ct
{
    /// <summary>Sums elements along <paramref name="axis"/>, keeping that axis with extent 1.</summary>
    /// <remarks>
    /// <para>
    /// Result: each addition is <see cref="add{T, S}(in tile{T, S}, in tile{T, S})"/> (ties to even; integers wrap), in the
    /// order of the elements. CUDA leaves the grouping and the order of the additions unspecified, so a floating-point result
    /// on a device may be another valid one.
    /// </para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::sum</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::sum")]
    public static tile<T, SR> sum<T, S, SR>(in tile<T, S> x, int axis)
        where T : struct
        where S : struct, IShape
        where SR : struct, IShape
    {
        var (srcDims, outDims, srcStrides, outCount) = PrepareReduction<S, SR>(axis);
        var result = new T[outCount];
        var coords = new int[srcDims.Length];
        for (var o = 0; o < outCount; o++)
        {
            TileShape.Unravel(o, outDims, coords);
            result[o] = ReduceSumLane(x, coords, srcDims[axis], axis, srcStrides);
        }

        return new tile<T, SR>(result);
    }

    /// <summary>Computes the inclusive prefix sum along <paramref name="axis"/>.</summary>
    /// <remarks>
    /// <para>
    /// Result: each addition rounds ties to even (integers wrap), in the order of the elements. CUDA leaves the grouping and
    /// the order of the additions unspecified, so a floating-point result on a device may be another valid one.
    /// </para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partial_sum</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::partial_sum")]
    public static tile<T, S> partial_sum<T, S>(in tile<T, S> x, int axis)
        where T : struct
        where S : struct, IShape =>
        partial_sum(x, axis, rounding_mode.round_ties_to_even, subnormals_rounding_mode.preserve_subnormals);

    /// <summary>Computes the inclusive prefix sum along <paramref name="axis"/> with explicit rounding and subnormal modes.</summary>
    /// <remarks>
    /// <para>
    /// Result: each addition rounds with <paramref name="rounding"/> (integers wrap), in the order of the elements. CUDA
    /// leaves the grouping and the order of the additions unspecified, so a floating-point result may differ on a device.
    /// </para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partial_sum</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::partial_sum")]
    public static tile<T, S> partial_sum<T, S>(
        in tile<T, S> x,
        int axis,
        rounding_mode rounding,
        subnormals_rounding_mode subnormals)
        where T : struct
        where S : struct, IShape
    {
        var dims = TileShape.Dims<S>();
        TileShape.ValidateAxis(axis, dims.Length);
        var strides = TileShape.Strides(dims);
        var result = new T[TileShape.Count<S>()];
        var laneDims = (int[])dims.Clone();
        laneDims[axis] = 1;
        var laneCount = result.Length / dims[axis];
        var coords = new int[dims.Length];
        var isFloat = TileArithmetic.IsFloatType<T>();
        for (var lane = 0; lane < laneCount; lane++)
        {
            TileShape.Unravel(lane, laneDims, coords);
            ScanSumLane(x, result, coords, dims[axis], axis, strides, isFloat, rounding, subnormals);
        }

        return new tile<T, S>(result);
    }

    /// <summary>Computes the inclusive prefix product along <paramref name="axis"/>.</summary>
    /// <remarks>
    /// <para>Result: exact for integers (wrapping); sequential rounding for floating-point.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partial_prod</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::partial_prod")]
    public static tile<T, S> partial_prod<T, S>(in tile<T, S> x, int axis)
        where T : struct
        where S : struct, IShape =>
        partial_prod(x, axis, rounding_mode.round_ties_to_even, subnormals_rounding_mode.preserve_subnormals);

    /// <summary>Computes the inclusive prefix product along <paramref name="axis"/> with explicit rounding and subnormal modes.</summary>
    /// <remarks>
    /// <para>Result: exact for integers (wrapping); floating-point prefix products flush subnormals when requested.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::partial_prod</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::partial_prod")]
    public static tile<T, S> partial_prod<T, S>(
        in tile<T, S> x,
        int axis,
        rounding_mode rounding,
        subnormals_rounding_mode subnormals)
        where T : struct
        where S : struct, IShape
    {
        var dims = TileShape.Dims<S>();
        TileShape.ValidateAxis(axis, dims.Length);
        var strides = TileShape.Strides(dims);
        var result = new T[TileShape.Count<S>()];
        var laneDims = (int[])dims.Clone();
        laneDims[axis] = 1;
        var laneCount = result.Length / dims[axis];
        var coords = new int[dims.Length];
        var isFloat = TileArithmetic.IsFloatType<T>();
        for (var lane = 0; lane < laneCount; lane++)
        {
            TileShape.Unravel(lane, laneDims, coords);
            ScanProdLane(x, result, coords, dims[axis], axis, strides, isFloat, rounding, subnormals);
        }

        return new tile<T, S>(result);
    }

    /// <summary>Returns the index of the maximum element along <paramref name="axis"/> (first index wins ties), keeping that axis with extent 1.</summary>
    /// <remarks>
    /// <para>Result: exact (NaN handling suppresses single NaN).</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::max_element</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::max_element")]
    public static tile<int, SR> max_element<T, S, SR>(in tile<T, S> x, int axis)
        where T : struct
        where S : struct, IShape
        where SR : struct, IShape =>
        ArgExtreme<T, S, SR>(x, axis, findMax: true);

    /// <summary>Returns the index of the minimum element along <paramref name="axis"/> (first index wins ties), keeping that axis with extent 1.</summary>
    /// <remarks>
    /// <para>Result: exact (NaN handling suppresses single NaN).</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::min_element</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::min_element")]
    public static tile<int, SR> min_element<T, S, SR>(in tile<T, S> x, int axis)
        where T : struct
        where S : struct, IShape
        where SR : struct, IShape =>
        ArgExtreme<T, S, SR>(x, axis, findMax: false);

    /// <summary>Reduces elements along <paramref name="axis"/> with bitwise AND, keeping that axis with extent 1.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::reduce_bitand</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::reduce_bitand")]
    public static tile<T, SR> reduce_bitand<T, S, SR>(in tile<T, S> x, int axis)
        where T : struct
        where S : struct, IShape
        where SR : struct, IShape =>
        ReduceBitwise<T, S, SR>(x, axis, TileArithmetic.BitOpKind.And);

    /// <summary>Reduces elements along <paramref name="axis"/> with bitwise OR, keeping that axis with extent 1.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::reduce_bitor</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::reduce_bitor")]
    public static tile<T, SR> reduce_bitor<T, S, SR>(in tile<T, S> x, int axis)
        where T : struct
        where S : struct, IShape
        where SR : struct, IShape =>
        ReduceBitwise<T, S, SR>(x, axis, TileArithmetic.BitOpKind.Or);

    /// <summary>Reduces elements along <paramref name="axis"/> with bitwise XOR, keeping that axis with extent 1.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::reduce_bitxor</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::reduce_bitxor")]
    public static tile<T, SR> reduce_bitxor<T, S, SR>(in tile<T, S> x, int axis)
        where T : struct
        where S : struct, IShape
        where SR : struct, IShape =>
        ReduceBitwise<T, S, SR>(x, axis, TileArithmetic.BitOpKind.Xor);

    private static (int[] SrcDims, int[] OutDims, int[] SrcStrides, int OutCount) PrepareReduction<S, SR>(int axis)
        where S : struct, IShape
        where SR : struct, IShape
    {
        var srcDims = TileShape.Dims<S>();
        TileShape.ValidateAxis(axis, srcDims.Length);
        var outDims = (int[])srcDims.Clone();
        outDims[axis] = 1;
        TileShape.ValidateSameShape<SR>(outDims, "x");
        return (srcDims, outDims, TileShape.Strides(srcDims), TileShape.Count<SR>());
    }

    private static T ReduceSumLane<T, S>(in tile<T, S> x, int[] coords, int extent, int axis, int[] strides)
        where T : struct
        where S : struct, IShape
    {
        coords[axis] = 0;
        var sum = x[TileShape.LinearIndex(coords, strides)];
        for (var k = 1; k < extent; k++)
        {
            coords[axis] = k;
            sum = TileArithmetic.Add(sum, x[TileShape.LinearIndex(coords, strides)]);
        }

        return sum;
    }

    private static void ScanSumLane<T, S>(
        in tile<T, S> x,
        T[] result,
        int[] coords,
        int extent,
        int axis,
        int[] strides,
        bool isFloat,
        rounding_mode rounding,
        subnormals_rounding_mode subnormals)
        where T : struct
        where S : struct, IShape
    {
        var acc = TileArithmetic.ZeroUnchecked<T>();
        for (var k = 0; k < extent; k++)
        {
            coords[axis] = k;
            var idx = TileShape.LinearIndex(coords, strides);
            var value = TileExact.FlushSubnormal(x[idx], subnormals);
            if (k == 0)
            {
                acc = value;
            }
            else if (isFloat)
            {
                // One addition, rounded with the requested mode.
                var exact = default(TileExact);
                exact.Add(TileArithmetic.ToDouble(acc));
                exact.Add(TileArithmetic.ToDouble(value));
                acc = TileExact.FlushSubnormal(TileArithmetic.RoundExactSum<T>(exact, rounding), subnormals);
            }
            else
            {
                acc = TileArithmetic.Add(acc, value);
            }

            result[idx] = acc;
        }
    }

    private static void ScanProdLane<T, S>(
        in tile<T, S> x,
        T[] result,
        int[] coords,
        int extent,
        int axis,
        int[] strides,
        bool isFloat,
        rounding_mode rounding,
        subnormals_rounding_mode subnormals)
        where T : struct
        where S : struct, IShape
    {
        var acc = TileArithmetic.One<T>();
        for (var k = 0; k < extent; k++)
        {
            coords[axis] = k;
            var idx = TileShape.LinearIndex(coords, strides);
            if (isFloat)
            {
                var exact = default(TileExact);
                var a = TileExact.FlushSubnormal(acc, subnormals);
                var b = TileExact.FlushSubnormal(x[idx], subnormals);
                exact.AddProduct(TileArithmetic.ToDouble(a), TileArithmetic.ToDouble(b));
                var rounded = TileArithmetic.RoundExactSum<T>(exact, rounding);
                acc = TileExact.FlushSubnormal(rounded, subnormals);
            }
            else
            {
                acc = TileArithmetic.Mul(acc, x[idx]);
            }

            result[idx] = acc;
        }
    }

    private static tile<int, SR> ArgExtreme<T, S, SR>(in tile<T, S> x, int axis, bool findMax)
        where T : struct
        where S : struct, IShape
        where SR : struct, IShape
    {
        var (srcDims, outDims, srcStrides, outCount) = PrepareReduction<S, SR>(axis);
        var result = new int[outCount];
        var coords = new int[srcDims.Length];
        for (var o = 0; o < outCount; o++)
        {
            TileShape.Unravel(o, outDims, coords);
            var bestIdx = 0;
            coords[axis] = 0;
            var bestVal = x[TileShape.LinearIndex(coords, srcStrides)];
            for (var k = 1; k < srcDims[axis]; k++)
            {
                coords[axis] = k;
                var candidate = x[TileShape.LinearIndex(coords, srcStrides)];
                if (IsBetterExtreme(candidate, bestVal, findMax))
                {
                    bestVal = candidate;
                    bestIdx = k;
                }
            }

            result[o] = bestIdx;
        }

        return new tile<int, SR>(result);
    }

    private static bool IsBetterExtreme<T>(T candidate, T best, bool findMax)
    {
        if (TileArithmetic.IsFloatType<T>())
        {
            var dc = TileArithmetic.ToDouble(candidate);
            var db = TileArithmetic.ToDouble(best);
            if (double.IsNaN(dc))
            {
                return false;
            }

            if (double.IsNaN(db))
            {
                return true;
            }

            return findMax ? dc > db : dc < db;
        }

        var cmp = TileArithmetic.Compare(candidate, best);
        return findMax ? cmp > 0 : cmp < 0;
    }

    private static tile<T, SR> ReduceBitwise<T, S, SR>(in tile<T, S> x, int axis, TileArithmetic.BitOpKind kind)
        where T : struct
        where S : struct, IShape
        where SR : struct, IShape
    {
        var (srcDims, outDims, srcStrides, outCount) = PrepareReduction<S, SR>(axis);
        var result = new T[outCount];
        var coords = new int[srcDims.Length];
        for (var o = 0; o < outCount; o++)
        {
            TileShape.Unravel(o, outDims, coords);
            coords[axis] = 0;
            var acc = x[TileShape.LinearIndex(coords, srcStrides)];
            for (var k = 1; k < srcDims[axis]; k++)
            {
                coords[axis] = k;
                acc = TileArithmetic.BitOp(acc, x[TileShape.LinearIndex(coords, srcStrides)], kind);
            }

            result[o] = acc;
        }

        return new tile<T, SR>(result);
    }
}
