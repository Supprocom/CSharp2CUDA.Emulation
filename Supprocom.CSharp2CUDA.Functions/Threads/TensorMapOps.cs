namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Implements validation, PTX ISA 9.5 §5.5.6 interleave layout mapping, §5.5.7 16B-chunk swizzle
/// permutations, and 1-D through 5-D tiled transfers for <see cref="CUtensorMap"/>.
/// </summary>
internal static unsafe class TensorMapOps
{
    // UGG override: UGG7001
    // Why: CUDA Driver API and PTX TMA specifications fix rank to 1..5, global/1-D alignment to 16B, and multi-D shared alignment to 128B.
    private const int MaxRank = 5;
    private const int MinRank = 1;
    private const int MinBatchRank = 4;
    private const int ChunkBytes = 16;
    private const int Flip8Bytes = 8;
    private const int BytesPerU8 = 1;
    private const int BytesPer16Bit = 2;
    private const int BytesPer32Bit = 4;
    private const int BytesPer64Bit = 8;
    private const int BytesPer128Bit = 16;

    // UGG override: UGG7001
    // Why: CUDA Driver API and PTX TMA specifications fix alignment boundaries to 16, 32, 64, and 128 bytes.
    private const nuint
        Align16 = 16,
        Align32 = 32,
        Align64 = 64,
        Align128 = 128;

    private const byte InitializedFlag = 1;

    // UGG override: UGG7001
    // Why: PTX ISA 9.5 §5.5.7 / tensormap.replace.tile.swizzle_atomicity defines sub-modes 0 (16B), 1 (32B), 2 (32B+8B-flip), and 3 (64B).
    private const byte
        Atomicity16B = 0,
        Atomicity32B = 1,
        Atomicity32BFlip8B = 2,
        Atomicity64B = 3;

    private const ushort HalfQuietNaN = 0x7E00;
    private const ushort BFloat16QuietNaN = 0x7FC0;
    private const uint FloatQuietNaN = 0x7FC0_0000u;
    private const ulong DoubleQuietNaN = 0x7FF8_0000_0000_0000ul;

    internal static int EncodeTiled(
        out CUtensorMap tensorMap,
        CUtensorMapDataType tensorDataType,
        uint tensorRank,
        void* globalAddress,
        ulong* globalDim,
        ulong* globalStrides,
        uint* boxDim,
        uint* elementStrides,
        CUtensorMapInterleave interleave,
        CUtensorMapSwizzle swizzle,
        CUtensorMapL2promotion l2,
        CUtensorMapFloatOOBfill fill)
    {
        ValidateEncodeArguments(tensorDataType, tensorRank, globalAddress, interleave, swizzle, l2, fill);
        ValidateDimensionsAndStrides(tensorRank, globalDim, globalStrides, boxDim, elementStrides);

        var elemBytes = ElementByteSize(tensorDataType);
        var interleaveBytes = InterleaveSliceBytes(interleave, tensorDataType, elemBytes);
        var boxBytes = ComputeBoxTransferBytes(tensorRank, boxDim, elemBytes, interleaveBytes);
        ValidateBoxAlignment(boxBytes, (int)boxDim[0] * elemBytes, interleaveBytes, swizzle);

        tensorMap = default;
        PopulateTensorMap(ref tensorMap, tensorDataType, tensorRank, globalAddress, globalDim, globalStrides, boxDim, elementStrides, interleave, swizzle, l2, fill);
        return 0;
    }

    internal static long CopyGlobalToShared(void* destination, CUtensorMap* tensorMap, ReadOnlySpan<int> coordinates)
    {
        ValidateTransferPointers(destination, tensorMap, coordinates, isWrite: false);
        var elemBytes = ElementByteSize((CUtensorMapDataType)tensorMap->DataType);
        var interleaveBytes = InterleaveSliceBytes((CUtensorMapInterleave)tensorMap->Interleave, (CUtensorMapDataType)tensorMap->DataType, elemBytes);
        var boxBytes = ComputeBoxTransferBytes(tensorMap, elemBytes, interleaveBytes);
        var rowBytes = ComputeSwizzleRowBytes(tensorMap, elemBytes, interleaveBytes);

        TransferTile(
            (byte*)destination,
            tensorMap,
            coordinates,
            elemBytes,
            interleaveBytes,
            rowBytes,
            isWrite: false);

        Interlocked.MemoryBarrier();
        return boxBytes;
    }

    internal static void CopySharedToGlobal(CUtensorMap* tensorMap, ReadOnlySpan<int> coordinates, void* source)
    {
        ValidateTransferPointers(source, tensorMap, coordinates, isWrite: true);
        if (coordinates[0] < 0)
        {
            throw new ArgumentException($"The first coordinate of a TMA write cannot be negative, got {coordinates[0]}.", nameof(coordinates));
        }

        var elemBytes = ElementByteSize((CUtensorMapDataType)tensorMap->DataType);
        var interleaveBytes = InterleaveSliceBytes((CUtensorMapInterleave)tensorMap->Interleave, (CUtensorMapDataType)tensorMap->DataType, elemBytes);
        var rowBytes = ComputeSwizzleRowBytes(tensorMap, elemBytes, interleaveBytes);

        TransferTile(
            (byte*)source,
            tensorMap,
            coordinates,
            elemBytes,
            interleaveBytes,
            rowBytes,
            isWrite: true);

        Interlocked.MemoryBarrier();
    }

    /// <summary>
    /// Computes the swizzled byte offset within a row according to PTX ISA 9.5 §5.5.7.
    /// Every mode is an involution, so loads and stores apply the identical mapping.
    /// </summary>
    internal static int SwizzleByteOffset(int row, int colByte, CUtensorMapSwizzle swizzle, byte atomicity)
    {
        var chunk = colByte / ChunkBytes;
        var intra = colByte % ChunkBytes;
        var (swizzledChunk, flip) = SwizzleChunk(row, chunk, swizzle, atomicity);
        var swizzledIntra = flip && (row & 1) != 0 ? intra ^ Flip8Bytes : intra;
        return (swizzledChunk * ChunkBytes) + swizzledIntra;
    }

    private static (int Chunk, bool Flip8B) SwizzleChunk(int row, int chunk, CUtensorMapSwizzle swizzle, byte atomicity) =>
        swizzle switch
        {
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE => (chunk, false),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B => (chunk ^ (row & 1), false),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B => (chunk ^ (row & 3), false),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_96B => (chunk ^ (row & 1), false),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B => Swizzle128ByAtomicity(row, chunk, atomicity),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B => (chunk ^ ((row & 3) << 1), false),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B => (chunk ^ ((row & 3) << 1), true),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B => (chunk ^ ((row & 1) << 2), false),
            _ => throw new ArgumentException($"Unsupported CUtensorMapSwizzle value: {swizzle}.", nameof(swizzle)),
        };

    private static (int Chunk, bool Flip8B) Swizzle128ByAtomicity(int row, int chunk, byte atomicity) =>
        atomicity switch
        {
            Atomicity16B => (chunk ^ (row & 7), false),
            Atomicity32B => (chunk ^ ((row & 3) << 1), false),
            Atomicity32BFlip8B => (chunk ^ ((row & 3) << 1), true),
            Atomicity64B => (chunk ^ ((row & 1) << 2), false),
            _ => throw new ArgumentOutOfRangeException(nameof(atomicity), atomicity, "Swizzle atomicity must be 0, 1, 2, or 3."),
        };

    private static void ValidateEncodeArguments(
        CUtensorMapDataType tensorDataType,
        uint tensorRank,
        void* globalAddress,
        CUtensorMapInterleave interleave,
        CUtensorMapSwizzle swizzle,
        CUtensorMapL2promotion l2,
        CUtensorMapFloatOOBfill fill)
    {
        if (tensorRank is < 1 or > MaxRank)
        {
            throw new ArgumentException($"tensorRank must be between 1 and {MaxRank}, got {tensorRank}.", nameof(tensorRank));
        }

        if (!Enum.IsDefined(tensorDataType))
        {
            throw new ArgumentException($"Invalid CUtensorMapDataType: {tensorDataType}.", nameof(tensorDataType));
        }

        var requiredGlobalAlign = tensorDataType is CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B
            ? Align32
            : Align16;
        if (((nuint)globalAddress % requiredGlobalAlign) != 0)
        {
            throw new ArgumentException($"globalAddress must be {requiredGlobalAlign}-byte aligned.", nameof(globalAddress));
        }

        if (!Enum.IsDefined(interleave))
        {
            throw new ArgumentException($"Invalid CUtensorMapInterleave: {interleave}.", nameof(interleave));
        }

        if (!Enum.IsDefined(swizzle))
        {
            throw new ArgumentException($"Invalid CUtensorMapSwizzle: {swizzle}.", nameof(swizzle));
        }

        if (!Enum.IsDefined(l2))
        {
            throw new ArgumentException($"Invalid CUtensorMapL2promotion: {l2}.", nameof(l2));
        }

        if (!Enum.IsDefined(fill))
        {
            throw new ArgumentException($"Invalid CUtensorMapFloatOOBfill: {fill}.", nameof(fill));
        }

        if (fill == CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA && !IsFloatType(tensorDataType))
        {
            throw new ArgumentException("NaN out-of-bounds fill is only valid for floating-point tensor data types.", nameof(fill));
        }
    }

    private static void ValidateDimensionsAndStrides(
        uint tensorRank,
        ulong* globalDim,
        ulong* globalStrides,
        uint* boxDim,
        uint* elementStrides)
    {
        for (uint d = 0; d < tensorRank; d++)
        {
            if (globalDim[d] == 0)
            {
                throw new ArgumentException($"Global dimension at axis {d} must be at least 1.", nameof(globalDim));
            }

            if (boxDim[d] == 0)
            {
                throw new ArgumentException($"Box dimension at axis {d} must be at least 1.", nameof(boxDim));
            }

            if (elementStrides[d] == 0)
            {
                throw new ArgumentException($"Element stride at axis {d} must be at least 1.", nameof(elementStrides));
            }
        }

        // UGG override: UGG7001
        // Why: CUDA Driver API specifies globalStrides contains tensorRank - 1 entries.
        for (uint d = 0; d < tensorRank - 1; d++)
        {
            if (globalStrides[d] == 0 || (globalStrides[d] % Align16) != 0)
            {
                throw new ArgumentException(
                    $"globalStrides[{d}] must be a positive multiple of 16 bytes, got {globalStrides[d]}.",
                    nameof(globalStrides));
            }
        }
    }

    private static void ValidateBoxAlignment(long boxBytes, int rawRowBytes, int interleaveBytes, CUtensorMapSwizzle swizzle)
    {
        if (boxBytes <= 0 || (boxBytes % (long)Align16) != 0)
        {
            throw new ArgumentException($"Transfer box size must be a positive multiple of 16 bytes, got {boxBytes}.", nameof(boxBytes));
        }

        if (swizzle == CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE)
        {
            return;
        }

        var spanAlign = swizzle switch
        {
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B or CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_96B => (int)Align32,
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B => (int)Align64,
            _ => (int)Align128,
        };

        var effectiveRowBytes = interleaveBytes > 0 ? interleaveBytes : rawRowBytes;
        if (effectiveRowBytes < spanAlign || (effectiveRowBytes % spanAlign) != 0)
        {
            throw new ArgumentException(
                $"Swizzle mode {swizzle} requires a shared row width divisible by {spanAlign} bytes, got {effectiveRowBytes}.",
                nameof(swizzle));
        }
    }

    private static void PopulateTensorMap(
        ref CUtensorMap map,
        CUtensorMapDataType tensorDataType,
        uint tensorRank,
        void* globalAddress,
        ulong* globalDim,
        ulong* globalStrides,
        uint* boxDim,
        uint* elementStrides,
        CUtensorMapInterleave interleave,
        CUtensorMapSwizzle swizzle,
        CUtensorMapL2promotion l2,
        CUtensorMapFloatOOBfill fill)
    {
        map.GlobalAddress = (ulong)globalAddress;
        map.Rank = (byte)tensorRank;
        map.DataType = (byte)tensorDataType;
        map.Interleave = (byte)interleave;
        map.Swizzle = (byte)swizzle;
        map.SwizzleAtomicity = DefaultAtomicity(swizzle);
        map.L2Promotion = (byte)l2;
        map.OobFill = (byte)fill;
        map.Flags = InitializedFlag;

        for (uint d = 0; d < tensorRank; d++)
        {
            map.SetGlobalDim(d, globalDim[d]);
            map.SetBoxDim(d, boxDim[d]);
            map.SetElementStride(d, elementStrides[d]);
            // UGG override: UGG7001
            // Why: CUDA Driver API specifies globalStrides contains tensorRank - 1 entries.
            if (d + 1 < tensorRank)
            {
                map.SetGlobalStride(d, globalStrides[d]);
            }
        }
    }

    private static byte DefaultAtomicity(CUtensorMapSwizzle swizzle) =>
        swizzle switch
        {
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B => Atomicity32B,
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B => Atomicity32BFlip8B,
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B => Atomicity64B,
            _ => Atomicity16B,
        };

    private static void ValidateTransferPointers(void* sharedPtr, CUtensorMap* tensorMap, ReadOnlySpan<int> coordinates, bool isWrite)
    {
        if (tensorMap is null || tensorMap->Flags == 0 || tensorMap->Rank is < 1 or > MaxRank)
        {
            throw new ArgumentException("The tensor map is null or has not been initialized.", nameof(tensorMap));
        }

        if (coordinates.Length < tensorMap->Rank)
        {
            throw new ArgumentException($"Expected {tensorMap->Rank} coordinates, got {coordinates.Length}.", nameof(coordinates));
        }

        if (!SharedMemory.Contains(sharedPtr))
        {
            throw new ArgumentException("The shared memory operand must reside inside shared memory of the running launch.", nameof(sharedPtr));
        }

        var requiredSharedAlign = tensorMap->Rank == MinRank ? Align16 : Align128;
        if (((nuint)sharedPtr % requiredSharedAlign) != 0)
        {
            throw new ArgumentException(
                $"Shared memory pointer for a {tensorMap->Rank}-D TMA {(isWrite ? "store" : "load")} must be {requiredSharedAlign}-byte aligned.",
                nameof(sharedPtr));
        }
    }

    private static void TransferTile(
        byte* sharedBase,
        CUtensorMap* map,
        ReadOnlySpan<int> coords,
        int elemBytes,
        int interleaveBytes,
        int rowBytes,
        bool isWrite)
    {
        var rank = map->Rank;
        Span<uint> box = stackalloc uint[MaxRank];
        Span<int> idx = stackalloc int[MaxRank];
        for (uint d = 0; d < MaxRank; d++)
        {
            box[(int)d] = d < rank ? map->GetBoxDim(d) : 1u;
        }

        var swizzle = (CUtensorMapSwizzle)map->Swizzle;
        var atomicity = map->SwizzleAtomicity;
        var totalElements = (long)box[0] * box[1] * box[2] * box[3] * box[4];

        if (interleaveBytes > 0 && !isWrite)
        {
            var boxBytes = ComputeBoxTransferBytes(map, elemBytes, interleaveBytes);
            new Span<byte>(sharedBase, checked((int)boxBytes)).Clear();
        }

        for (long flat = 0; flat < totalElements; flat++)
        {
            DecomposeFlat(flat, box, idx);
            var sharedLinearBytes = ComputeSharedLinearByteOffset(idx, box, rank, elemBytes, interleaveBytes);
            var row = rowBytes > 0 ? sharedLinearBytes / rowBytes : 0;
            var colByte = rowBytes > 0 ? sharedLinearBytes % rowBytes : 0;
            var sharedOffset = (row * rowBytes) + SwizzleByteOffset(row, colByte, swizzle, atomicity);
            CopySingleElement(sharedBase + sharedOffset, map, coords, idx, elemBytes, isWrite);
        }
    }

    private static void CopySingleElement(
        byte* sharedElem,
        CUtensorMap* map,
        ReadOnlySpan<int> baseCoords,
        ReadOnlySpan<int> boxIdx,
        int elemBytes,
        bool isWrite)
    {
        var inBounds = true;
        var globalOffset = 0L;
        for (uint d = 0; d < map->Rank; d++)
        {
            var gCoord = baseCoords[(int)d] + ((long)boxIdx[(int)d] * map->GetElementStride(d));
            if (gCoord < 0 || (ulong)gCoord >= map->GetGlobalDim(d))
            {
                inBounds = false;
                break;
            }

            globalOffset += d == 0 ? gCoord * elemBytes : gCoord * (long)map->GetGlobalStride(d - 1);
        }

        var globalElem = (byte*)map->GlobalAddress + globalOffset;
        if (isWrite)
        {
            if (inBounds)
            {
                Buffer.MemoryCopy(sharedElem, globalElem, elemBytes, elemBytes);
            }

            return;
        }

        if (inBounds)
        {
            Buffer.MemoryCopy(globalElem, sharedElem, elemBytes, elemBytes);
        }
        else
        {
            WriteOobFill(sharedElem, (CUtensorMapDataType)map->DataType, (CUtensorMapFloatOOBfill)map->OobFill, elemBytes);
        }
    }

    private static void WriteOobFill(byte* target, CUtensorMapDataType dataType, CUtensorMapFloatOOBfill fill, int elemBytes)
    {
        var dest = new Span<byte>(target, elemBytes);
        if (fill != CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA)
        {
            dest.Clear();
            return;
        }

        var written = dataType switch
        {
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT16 => BitConverter.TryWriteBytes(dest, HalfQuietNaN),
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 => BitConverter.TryWriteBytes(dest, BFloat16QuietNaN),
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ => BitConverter.TryWriteBytes(dest, FloatQuietNaN),
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT64 => BitConverter.TryWriteBytes(dest, DoubleQuietNaN),
            _ => ClearAndReturnTrue(dest),
        };
        if (!written)
        {
            throw new InvalidOperationException($"Failed to write out-of-bounds fill for {dataType} ({elemBytes} bytes).");
        }
    }

    private static bool ClearAndReturnTrue(Span<byte> dest)
    {
        dest.Clear();
        return true;
    }

    private static int ComputeSharedLinearByteOffset(
        ReadOnlySpan<int> idx,
        ReadOnlySpan<uint> box,
        int rank,
        int elemBytes,
        int interleaveBytes)
    {
        if (interleaveBytes == 0)
        {
            var offset = (long)idx[0];
            var stride = (long)box[0];
            for (var d = 1; d < rank; d++)
            {
                offset += idx[d] * stride;
                stride *= box[d];
            }

            return checked((int)(offset * elemBytes));
        }

        // PTX ISA 9.5 §5.5.6: NC/8DHWC8 (16B slice) and NC/16HWC16 (32B slice).
        var sliceElems = interleaveBytes / elemBytes;
        var sliceIdx = idx[0] / sliceElems;
        var inSlice = idx[0] % sliceElems;
        var spatialEnd = rank >= MinBatchRank ? rank - 2 : rank - 1;

        var offsetElems = (long)inSlice;
        var mult = (long)sliceElems;
        for (var d = 1; d <= spatialEnd; d++)
        {
            offsetElems += idx[d] * mult;
            mult *= box[d];
        }

        var numSlices = ((long)box[0] + sliceElems - 1) / sliceElems;
        offsetElems += sliceIdx * mult;
        mult *= numSlices;
        if (rank >= MinBatchRank)
        {
            offsetElems += idx[rank - 1] * mult;
        }

        return checked((int)(offsetElems * elemBytes));
    }

    private static void DecomposeFlat(long flat, ReadOnlySpan<uint> box, Span<int> idx)
    {
        var rem = flat;
        for (var d = 0; d < MaxRank; d++)
        {
            idx[d] = (int)(rem % box[d]);
            rem /= box[d];
        }
    }

    private static int ComputeSwizzleRowBytes(CUtensorMap* map, int elemBytes, int interleaveBytes) =>
        interleaveBytes > 0 ? interleaveBytes : checked((int)map->GetBoxDim(0) * elemBytes);

    private static long ComputeBoxTransferBytes(CUtensorMap* map, int elemBytes, int interleaveBytes)
    {
        Span<uint> box = stackalloc uint[MaxRank];
        for (uint d = 0; d < map->Rank; d++)
        {
            box[(int)d] = map->GetBoxDim(d);
        }

        fixed (uint* boxPtr = box)
        {
            return ComputeBoxTransferBytes(map->Rank, boxPtr, elemBytes, interleaveBytes);
        }
    }

    private static long ComputeBoxTransferBytes(uint rank, uint* boxDim, int elemBytes, int interleaveBytes)
    {
        var rawDim0Bytes = (long)boxDim[0] * elemBytes;
        var dim0Bytes = interleaveBytes > 0
            ? (rawDim0Bytes + interleaveBytes - 1) / interleaveBytes * interleaveBytes
            : rawDim0Bytes;
        var total = dim0Bytes;
        for (uint d = 1; d < rank; d++)
        {
            total = checked(total * boxDim[d]);
        }

        return total;
    }

    private static int InterleaveSliceBytes(CUtensorMapInterleave interleave, CUtensorMapDataType dataType, int elemBytes)
    {
        if (interleave == CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE)
        {
            return 0;
        }

        if (dataType is CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B)
        {
            throw new ArgumentException($"Interleave mode {interleave} is not valid for packed data type {dataType}.", nameof(interleave));
        }

        var sliceBytes = interleave switch
        {
            CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_16B => (int)Align16,
            CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_32B => (int)Align32,
            _ => throw new ArgumentException($"Invalid CUtensorMapInterleave value: {interleave}.", nameof(interleave)),
        };

        if (sliceBytes % elemBytes != 0)
        {
            throw new ArgumentException($"Element size {elemBytes} does not divide interleave slice width {sliceBytes}.", nameof(interleave));
        }

        return sliceBytes;
    }

    private static int ElementByteSize(CUtensorMapDataType dataType) =>
        dataType switch
        {
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8 => BytesPerU8,
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT16
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT16
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 => BytesPer16Bit,
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ => BytesPer32Bit,
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT64
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT64
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT64
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B => BytesPer64Bit,
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B => BytesPer128Bit,
            _ => throw new ArgumentException($"Unsupported CUtensorMapDataType value: {dataType}.", nameof(dataType)),
        };

    private static bool IsFloatType(CUtensorMapDataType dataType) =>
        dataType is CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT16
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT64
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ;
}
