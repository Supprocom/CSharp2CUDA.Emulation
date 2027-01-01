namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Entry point for CUDA Tile operations (<c>cuda::tiles</c>).</summary>
/// <remarks>
/// <para>Result: exact unless stated per member.</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5.</para>
/// </remarks>
[CudaName("cuda::tiles")]
public static partial class ct
{
    // UGG override: UGG7001
    // Why: batched mma/scaled_mma require rank 3 with unit batch broadcasting (1), and irange defaults to step 1.
    private const int
        BroadcastBatch = 1,
        BatchedRank = 3,
        DefaultStep = 1,
        BitsPerByte = 8;

    [ThreadStatic]
    private static TileLaunchContext? s_context;

    /// <summary>Runs <paramref name="kernel"/> once per block in <paramref name="grid"/> (x fastest) on the calling thread.</summary>
    /// <remarks>
    /// <para>Result: exact (throws <see cref="ArgumentException"/> if any grid component is zero).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels".</para>
    /// </remarks>
    [CudaName("<<<grid, 1>>>")]
    public static void launchTile(dim3 grid, Action kernel)
    {
        ArgumentNullException.ThrowIfNull(kernel);
        if (grid.x == 0 || grid.y == 0 || grid.z == 0)
        {
            throw new ArgumentException("Grid dimensions must all be non-zero.", nameof(grid));
        }

        var previous = s_context;
        try
        {
            for (uint z = 0; z < grid.z; z++)
            {
                for (uint y = 0; y < grid.y; y++)
                {
                    for (uint x = 0; x < grid.x; x++)
                    {
                        s_context = new TileLaunchContext(new uint3 { x = x, y = y, z = z }, grid);
                        kernel();
                    }
                }
            }
        }
        finally
        {
            s_context = previous;
        }
    }

    /// <summary>Returns the current tile block coordinates inside <see cref="launchTile"/>.</summary>
    /// <remarks>
    /// <para>Result: exact (throws <see cref="InvalidOperationException"/> outside <see cref="launchTile"/>).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::bid</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::bid")]
    public static uint3 bid() =>
        s_context?.Bid ?? throw new InvalidOperationException("bid() may only be called inside launchTile.");

    /// <summary>Returns the tile grid dimensions inside <see cref="launchTile"/>.</summary>
    /// <remarks>
    /// <para>Result: exact (throws <see cref="InvalidOperationException"/> outside <see cref="launchTile"/>).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::num_blocks</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::num_blocks")]
    public static dim3 num_blocks() =>
        s_context?.Grid ?? throw new InvalidOperationException("num_blocks() may only be called inside launchTile.");

    /// <summary>Creates a tile filled with zeros.</summary>
    /// <remarks>
    /// <para>Result: exact (throws <see cref="InvalidOperationException"/> for <see cref="Fp8E8M0"/>).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::zeros</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::zeros")]
    public static tile<T, S> zeros<T, S>()
        where T : struct
        where S : struct, IShape
    {
        var zero = TileArithmetic.Zero<T>();
        return full<T, S>(zero);
    }

    /// <summary>Creates a tile filled with ones.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::ones</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::ones")]
    public static tile<T, S> ones<T, S>()
        where T : struct
        where S : struct, IShape =>
        full<T, S>(TileArithmetic.One<T>());

    /// <summary>Creates a tile filled with <paramref name="value"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::full</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::full")]
    public static tile<T, S> full<T, S>(T value)
        where T : struct
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var data = new T[count];
        Array.Fill(data, value);
        return new tile<T, S>(data);
    }

    /// <summary>Creates a tile containing <c>0, 1, 2, ...</c> in row-major order.</summary>
    /// <remarks>
    /// <para>Result: exact. Integers only, and the last index has to fit the type: otherwise <see cref="OverflowException"/>.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::iota</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::iota")]
    public static tile<T, S> iota<T, S>()
        where T : struct
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var data = new T[count];
        for (var i = 0; i < count; i++)
        {
            data[i] = TileArithmetic.FromIndex<T>(i);
        }

        return new tile<T, S>(data);
    }

    /// <summary>Swaps the first two axes of <paramref name="x"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::transpose</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::transpose")]
    public static tile<T, SR> transpose<T, S, SR>(in tile<T, S> x)
        where T : struct
        where S : struct, IShape
        where SR : struct, IShape
    {
        var srcDims = TileShape.Dims<S>();
        if (srcDims.Length < 2)
        {
            throw new ArgumentException("transpose requires a tile of rank at least 2.", nameof(x));
        }

        var map = new int[srcDims.Length];
        map[0] = 1;
        map[1] = 0;
        for (var i = 2; i < srcDims.Length; i++)
        {
            map[i] = i;
        }

        return permute<T, S, SR>(x, map);
    }

    /// <summary>Reorders axes so that result axis <c>d</c> comes from source axis <c>map[d]</c>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::permute</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::permute")]
    public static tile<T, SR> permute<T, S, SR>(in tile<T, S> x, params int[] map)
        where T : struct
        where S : struct, IShape
        where SR : struct, IShape
    {
        ArgumentNullException.ThrowIfNull(map);
        var srcDims = TileShape.Dims<S>();
        if (map.Length != srcDims.Length)
        {
            throw new ArgumentException("Permutation map length must match tile rank.", nameof(map));
        }

        var expected = BuildPermutedDims(srcDims, map);
        TileShape.ValidateSameShape<SR>(expected, nameof(x));
        var srcStrides = TileShape.Strides(srcDims);
        var count = TileShape.Count<SR>();
        var result = new T[count];
        var outCoords = new int[srcDims.Length];
        var srcCoords = new int[srcDims.Length];
        for (var i = 0; i < count; i++)
        {
            TileShape.Unravel(i, expected, outCoords);
            for (var d = 0; d < map.Length; d++)
            {
                srcCoords[map[d]] = outCoords[d];
            }

            result[i] = x[TileShape.LinearIndex(srcCoords, srcStrides)];
        }

        return new tile<T, SR>(result);
    }

    /// <summary>Selects elements from <paramref name="x"/> where <paramref name="cond"/> is <see langword="true"/>, else from <paramref name="y"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::select</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::select")]
    public static tile<T, S> select<T, S>(in tile<bool, S> cond, in tile<T, S> x, in tile<T, S> y)
        where T : struct
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = cond[i] ? x[i] : y[i];
        }

        return new tile<T, S>(result);
    }

    /// <summary>Concatenates tiles <paramref name="a"/> and <paramref name="b"/> along <paramref name="axis"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::cat</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::cat")]
    public static tile<T, SR> cat<T, SA, SB, SR>(in tile<T, SA> a, in tile<T, SB> b, int axis)
        where T : struct
        where SA : struct, IShape
        where SB : struct, IShape
        where SR : struct, IShape
    {
        var dimsA = TileShape.Dims<SA>();
        var dimsB = TileShape.Dims<SB>();
        var expected = BuildCatDims(dimsA, dimsB, axis);
        TileShape.ValidateSameShape<SR>(expected, nameof(b));
        var stridesA = TileShape.Strides(dimsA);
        var stridesB = TileShape.Strides(dimsB);
        var count = TileShape.Count<SR>();
        var result = new T[count];
        var coords = new int[expected.Length];
        for (var i = 0; i < count; i++)
        {
            TileShape.Unravel(i, expected, coords);
            if (coords[axis] < dimsA[axis])
            {
                result[i] = a[TileShape.LinearIndex(coords, stridesA)];
            }
            else
            {
                coords[axis] -= dimsA[axis];
                result[i] = b[TileShape.LinearIndex(coords, stridesB)];
            }
        }

        return new tile<T, SR>(result);
    }

    /// <summary>Returns a copy of <paramref name="destination"/> with one partition overwritten by <paramref name="source"/>.</summary>
    /// <remarks>
    /// <para>
    /// Result: exact. <paramref name="destination"/> is divided into partitions of the shape of <paramref name="source"/>, and
    /// <c>indices[d]</c> is the zero-based partition number in dimension <c>d</c> (element <c>indices[d] * extent</c>).
    /// Throws <see cref="ArgumentOutOfRangeException"/> for a partition outside <paramref name="destination"/> (undefined in CUDA).
    /// </para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::insert</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::insert")]
    public static tile<T, SDst> insert<T, SDst, SSrc>(in tile<T, SDst> destination, in tile<T, SSrc> source, params int[] indices)
        where T : struct
        where SDst : struct, IShape
        where SSrc : struct, IShape
    {
        ArgumentNullException.ThrowIfNull(indices);
        var dstDims = TileShape.Dims<SDst>();
        var srcDims = TileShape.Dims<SSrc>();
        ValidateInsertIndices(dstDims, srcDims, indices);
        var result = destination.CopyData();
        var dstStrides = TileShape.Strides(dstDims);
        var srcCoords = new int[srcDims.Length];
        var dstCoords = new int[dstDims.Length];
        var srcCount = TileShape.Count<SSrc>();
        for (var i = 0; i < srcCount; i++)
        {
            TileShape.Unravel(i, srcDims, srcCoords);
            for (var k = 0; k < dstDims.Length; k++)
            {
                dstCoords[k] = (indices[k] * srcDims[k]) + srcCoords[k];
            }

            result[TileShape.LinearIndex(dstCoords, dstStrides)] = source[i];
        }

        return new tile<T, SDst>(result);
    }

    /// <summary>Reinterprets and repacks elements of <paramref name="source"/> along <paramref name="axis"/> in little-endian bit order.</summary>
    /// <remarks>
    /// <para>Result: exact bit pattern repack along <paramref name="axis"/> (supports 1-bit <see cref="bool"/> and 4-, 6-, 8-, 16-, 32-, and
    /// 64-bit elements; the less significant bits come first, so one byte gives eight <see cref="bool"/> elements).
    /// Throws <see cref="ArgumentException"/> if the bits along <paramref name="axis"/> differ, or do not fill whole bytes
    /// while the element types differ.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::repack</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::repack")]
    public static tile<TOut, SOut> repack<TOut, TIn, SIn, SOut>(in tile<TIn, SIn> source, int axis)
        where TOut : struct
        where TIn : struct
        where SIn : struct, IShape
        where SOut : struct, IShape
    {
        var inDims = TileShape.Dims<SIn>();
        var outDims = TileShape.Dims<SOut>();
        TileShape.ValidateAxis(axis, inDims.Length);
        var inBits = TileCast.BitWidth<TIn>();
        var outBits = TileCast.BitWidth<TOut>();
        ValidateRepackShapes(inDims, outDims, axis, inBits, outBits);
        if (typeof(TIn) != typeof(TOut) && inDims[axis] * inBits % BitsPerByte != 0)
        {
            throw new ArgumentException("repack between element types needs whole bytes along the axis.", nameof(axis));
        }

        var result = new TOut[TileShape.Count<SOut>()];
        var inStrides = TileShape.Strides(inDims);
        var outStrides = TileShape.Strides(outDims);
        var laneDims = (int[])inDims.Clone();
        laneDims[axis] = 1;
        var laneCount = TileShape.Count<SIn>() / inDims[axis];
        var coords = new int[inDims.Length];
        for (var lane = 0; lane < laneCount; lane++)
        {
            TileShape.Unravel(lane, laneDims, coords);
            RepackLane(source, result, coords, axis, inDims[axis], outDims[axis], inStrides, outStrides, inBits, outBits);
        }

        return new tile<TOut, SOut>(result);
    }

    /// <summary>Computes matrix multiply-accumulate <c>acc + a * b</c> (2D or batched 3D) with exact-then-round-once accumulation for floating-point tiles.</summary>
    /// <remarks>
    /// <para>Result: exact accumulation rounded once to <typeparamref name="T"/> for floating-point tiles; wrapping sum for integers.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::mma</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::mma")]
    public static tile<T, SMN> mma<T, TIn, SMK, SKN, SMN>(in tile<TIn, SMK> a, in tile<TIn, SKN> b, in tile<T, SMN> acc)
        where T : struct
        where TIn : struct
        where SMK : struct, IShape
        where SKN : struct, IShape
        where SMN : struct, IShape
    {
        var (batches, m, k, n, batA, batB) = ValidateMmaShapes(TileShape.Dims<SMK>(), TileShape.Dims<SKN>(), TileShape.Dims<SMN>());
        var result = new T[batches * m * n];
        var isFloat = TileArithmetic.IsFloatType<T>() || TileArithmetic.IsFloatType<TIn>();
        for (var batch = 0; batch < batches; batch++)
        {
            var baseA = (batA == BroadcastBatch ? 0 : batch) * m * k;
            var baseB = (batB == BroadcastBatch ? 0 : batch) * k * n;
            var baseC = batch * m * n;
            ComputeMmaBatch(a, b, acc, result, baseA, baseB, baseC, m, k, n, isFloat);
        }

        return new tile<T, SMN>(result);
    }

    /// <summary>Computes block-scaled matrix multiply-accumulate <c>acc + (lhs * lhsScale) * (rhs * rhsScale)</c> with exact-then-round-once accumulation.</summary>
    /// <remarks>
    /// <para>Result: exact accumulation rounded once to <typeparamref name="T"/>.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::scaled_mma</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::scaled_mma")]
    public static tile<T, SMN> scaled_mma<T, TIn, TScale, SMK, SKN, SMN, SScaleA, SScaleB>(
        in tile<TIn, SMK> lhs,
        in tile<TScale, SScaleA> lhsScale,
        in tile<TIn, SKN> rhs,
        in tile<TScale, SScaleB> rhsScale,
        in tile<T, SMN> acc)
        where T : struct
        where TIn : struct
        where TScale : struct
        where SMK : struct, IShape
        where SKN : struct, IShape
        where SMN : struct, IShape
        where SScaleA : struct, IShape
        where SScaleB : struct, IShape
    {
        var (batches, m, k, n, batA, batB) = ValidateMmaShapes(TileShape.Dims<SMK>(), TileShape.Dims<SKN>(), TileShape.Dims<SMN>());
        var (scaleKA, scaleKB, batSA, batSB) = ValidateScaleShapes(TileShape.Dims<SScaleA>(), TileShape.Dims<SScaleB>(), batches, m, k, n);
        var result = new T[batches * m * n];
        var vecA = k / scaleKA;
        var vecB = k / scaleKB;
        for (var batch = 0; batch < batches; batch++)
        {
            ComputeScaledBatch(
                lhs, lhsScale, rhs, rhsScale, acc, result,
                (batA == BroadcastBatch ? 0 : batch) * m * k,
                (batSA == BroadcastBatch ? 0 : batch) * m * scaleKA,
                (batB == BroadcastBatch ? 0 : batch) * k * n,
                (batSB == BroadcastBatch ? 0 : batch) * scaleKB * n,
                batch * m * n,
                m, k, n, scaleKA, vecA, vecB);
        }

        return new tile<T, SMN>(result);
    }

    /// <summary>Enumerates integers starting at <paramref name="lo"/> while less than <paramref name="hi"/>, advancing by <c>1</c>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::irange</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::irange")]
    public static IEnumerable<int> irange(int lo, int hi) =>
        IterateRange(lo, hi, DefaultStep);

    /// <summary>Enumerates integers starting at <paramref name="lo"/> while less than <paramref name="hi"/>, advancing by <paramref name="step"/>.</summary>
    /// <remarks>
    /// <para>Result: exact (throws <see cref="ArgumentOutOfRangeException"/> if <paramref name="step"/> &lt;= 0).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::irange</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::irange")]
    public static IEnumerable<int> irange(int lo, int hi, int step)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(step);
        return IterateRange(lo, hi, step);
    }

    private static IEnumerable<int> IterateRange(int lo, int hi, int step)
    {
        for (long current = lo; current < hi; current += step)
        {
            yield return (int)current;
        }
    }

    private static int[] BuildPermutedDims(int[] srcDims, int[] map)
    {
        var rank = srcDims.Length;
        var seen = new bool[rank];
        var result = new int[rank];
        for (var d = 0; d < rank; d++)
        {
            var srcAxis = map[d];
            TileShape.ValidateAxis(srcAxis, rank);
            if (seen[srcAxis])
            {
                throw new ArgumentException("Permutation map contains duplicate axes.", nameof(map));
            }

            seen[srcAxis] = true;
            result[d] = srcDims[srcAxis];
        }

        return result;
    }

    private static int[] BuildCatDims(int[] dimsA, int[] dimsB, int axis)
    {
        if (dimsA.Length != dimsB.Length)
        {
            throw new ArgumentException("Concatenated tiles must have the same rank.", nameof(dimsB));
        }

        TileShape.ValidateAxis(axis, dimsA.Length);
        var result = new int[dimsA.Length];
        for (var k = 0; k < dimsA.Length; k++)
        {
            if (k == axis)
            {
                result[k] = dimsA[k] + dimsB[k];
            }
            else if (dimsA[k] != dimsB[k])
            {
                throw new ArgumentException("Non-concatenated tile dimensions must match.", nameof(dimsB));
            }
            else
            {
                result[k] = dimsA[k];
            }
        }

        return result;
    }

    private static void ValidateInsertIndices(int[] dstDims, int[] srcDims, int[] indices)
    {
        if (dstDims.Length != srcDims.Length || indices.Length != dstDims.Length)
        {
            throw new ArgumentException("insert requires matching tile and index ranks.", nameof(indices));
        }

        for (var k = 0; k < dstDims.Length; k++)
        {
            if (indices[k] < 0 || indices[k] >= dstDims[k] / srcDims[k])
            {
                throw new ArgumentOutOfRangeException(nameof(indices), indices[k], $"insert partition on axis {k} is outside the destination.");
            }
        }
    }

    private static void ValidateRepackShapes(int[] inDims, int[] outDims, int axis, int inBits, int outBits)
    {
        if (inDims.Length != outDims.Length)
        {
            throw new ArgumentException("repack requires equal input and output ranks.", nameof(outDims));
        }

        for (var k = 0; k < inDims.Length; k++)
        {
            if (k == axis)
            {
                if ((long)inDims[k] * inBits != (long)outDims[k] * outBits)
                {
                    throw new ArgumentException("repack bit widths along axis must match.", nameof(outDims));
                }
            }
            else if (inDims[k] != outDims[k])
            {
                throw new ArgumentException("repack non-axis dimensions must match.", nameof(outDims));
            }
        }
    }

    private static void RepackLane<TIn, TOut, SIn>(
        in tile<TIn, SIn> source,
        TOut[] result,
        int[] coords,
        int axis,
        int inLen,
        int outLen,
        int[] inStrides,
        int[] outStrides,
        int inBits,
        int outBits)
        where TIn : struct
        where SIn : struct, IShape
    {
        var totalBits = inLen * inBits;
        var bitBuf = new bool[totalBits];
        var bitPos = 0;
        for (var i = 0; i < inLen; i++)
        {
            coords[axis] = i;
            var raw = TileCast.ReadRawBits(source[TileShape.LinearIndex(coords, inStrides)]);
            for (var b = 0; b < inBits; b++)
            {
                bitBuf[bitPos++] = ((raw >> b) & 1UL) != 0UL;
            }
        }

        bitPos = 0;
        for (var o = 0; o < outLen; o++)
        {
            coords[axis] = o;
            var raw = 0UL;
            for (var b = 0; b < outBits; b++)
            {
                if (bitBuf[bitPos++])
                {
                    raw |= 1UL << b;
                }
            }

            result[TileShape.LinearIndex(coords, outStrides)] = TileCast.WriteRawBits<TOut>(raw);
        }
    }

    private static (int Batches, int M, int K, int N, int BatA, int BatB) ValidateMmaShapes(int[] dA, int[] dB, int[] dC)
    {
        if (dA.Length is not (2 or 3) || dB.Length != dA.Length || dC.Length != dA.Length)
        {
            throw new ArgumentException("mma requires all operands to be rank 2 or rank 3.", nameof(dC));
        }

        var m = dA[^2];
        var k = dA[^1];
        var n = dB[^1];
        if (dB[^2] != k || dC[^2] != m || dC[^1] != n)
        {
            throw new ArgumentException("mma inner dimensions must satisfy (M, K) x (K, N) -> (M, N).", nameof(dB));
        }

        // UGG override: UGG7001
        // Why: CUDA Tile batched matrix multiplication is defined on rank-3 tensors (batch, M, N) with batch size 1 broadcasting.
        if (dA.Length == BatchedRank)
        {
            var batA = dA[0];
            var batB = dB[0];
            var batches = dC[0];
            // UGG override: UGG7001
            // Why: CUDA Tile batch broadcasting allows unit batch extent 1 to match the output batch count.
            if ((batA != BroadcastBatch && batA != batches) || (batB != BroadcastBatch && batB != batches))
            {
                throw new ArgumentException("mma batch dimensions must match or broadcast from 1.", nameof(dC));
            }

            return (batches, m, k, n, batA, batB);
        }

        return (BroadcastBatch, m, k, n, BroadcastBatch, BroadcastBatch);
    }

    private static (int ScaleKA, int ScaleKB, int BatSA, int BatSB) ValidateScaleShapes(
        int[] dSA, int[] dSB, int batches, int m, int k, int n)
    {
        if (dSA.Length is not (2 or BatchedRank) || dSB.Length != dSA.Length)
        {
            throw new ArgumentException("scaled_mma scale tiles must be rank 2 or rank 3.", nameof(dSA));
        }

        var scaleKA = dSA[^1];
        var scaleKB = dSB[^2];
        if (dSA[^2] != m || dSB[^1] != n || scaleKA <= 0 || scaleKB <= 0 || k % scaleKA != 0 || k % scaleKB != 0)
        {
            throw new ArgumentException("scaled_mma scale shapes must evenly divide K and match M and N.", nameof(dSA));
        }

        // UGG override: UGG7001
        // Why: CUDA Tile batched scaled matrix multiplication is defined on rank-3 tensors with batch size 1 broadcasting.
        if (dSA.Length == BatchedRank)
        {
            var batSA = dSA[0];
            var batSB = dSB[0];
            // UGG override: UGG7001
            // Why: CUDA Tile batch broadcasting allows unit batch extent 1 to match the output batch count.
            if ((batSA != BroadcastBatch && batSA != batches) || (batSB != BroadcastBatch && batSB != batches))
            {
                throw new ArgumentException("scaled_mma scale batch dimensions must match or broadcast from 1.", nameof(dSA));
            }

            return (scaleKA, scaleKB, batSA, batSB);
        }

        return (scaleKA, scaleKB, BroadcastBatch, BroadcastBatch);
    }

    private static void ComputeMmaBatch<T, TIn, SMK, SKN, SMN>(
        in tile<TIn, SMK> a,
        in tile<TIn, SKN> b,
        in tile<T, SMN> acc,
        T[] result,
        int baseA,
        int baseB,
        int baseC,
        int m,
        int k,
        int n,
        bool isFloat)
        where T : struct
        where TIn : struct
        where SMK : struct, IShape
        where SKN : struct, IShape
        where SMN : struct, IShape
    {
        for (var i = 0; i < m; i++)
        {
            for (var j = 0; j < n; j++)
            {
                var idxC = baseC + (i * n) + j;
                if (isFloat)
                {
                    var exact = default(TileExact);
                    exact.Add(TileArithmetic.ToDouble(acc[idxC]));
                    for (var p = 0; p < k; p++)
                    {
                        exact.AddProduct(
                            TileArithmetic.ToDouble(a[baseA + (i * k) + p]),
                            TileArithmetic.ToDouble(b[baseB + (p * n) + j]));
                    }

                    result[idxC] = TileArithmetic.RoundExactSum<T>(exact, rounding_mode.round_ties_to_even);
                }
                else
                {
                    var sum = acc[idxC];
                    for (var p = 0; p < k; p++)
                    {
                        var pa = TileCast.Convert<TIn, T>(a[baseA + (i * k) + p]);
                        var pb = TileCast.Convert<TIn, T>(b[baseB + (p * n) + j]);
                        sum = TileArithmetic.Add(sum, TileArithmetic.Mul(pa, pb));
                    }

                    result[idxC] = sum;
                }
            }
        }
    }

    private static void ComputeScaledBatch<T, TIn, TScale, SMK, SKN, SMN, SScaleA, SScaleB>(
        in tile<TIn, SMK> lhs,
        in tile<TScale, SScaleA> lhsScale,
        in tile<TIn, SKN> rhs,
        in tile<TScale, SScaleB> rhsScale,
        in tile<T, SMN> acc,
        T[] result,
        int baseA,
        int baseSA,
        int baseB,
        int baseSB,
        int baseC,
        int m,
        int k,
        int n,
        int scaleKA,
        int vecA,
        int vecB)
        where T : struct
        where TIn : struct
        where TScale : struct
        where SMK : struct, IShape
        where SKN : struct, IShape
        where SMN : struct, IShape
        where SScaleA : struct, IShape
        where SScaleB : struct, IShape
    {
        for (var i = 0; i < m; i++)
        {
            for (var j = 0; j < n; j++)
            {
                var idxC = baseC + (i * n) + j;
                var exact = default(TileExact);
                exact.Add(TileArithmetic.ToDouble(acc[idxC]));
                for (var p = 0; p < k; p++)
                {
                    var sa = TileArithmetic.ToDouble(lhsScale[baseSA + (i * scaleKA) + (p / vecA)]);
                    var sb = TileArithmetic.ToDouble(rhsScale[baseSB + ((p / vecB) * n) + j]);
                    var av = TileArithmetic.ToDouble(lhs[baseA + (i * k) + p]);
                    var bv = TileArithmetic.ToDouble(rhs[baseB + (p * n) + j]);
                    exact.AddScaledProduct(av, sa, bv, sb);
                }

                result[idxC] = TileArithmetic.RoundExactSum<T>(exact, rounding_mode.round_ties_to_even);
            }
        }
    }

    private sealed record TileLaunchContext(uint3 Bid, dim3 Grid);
}
