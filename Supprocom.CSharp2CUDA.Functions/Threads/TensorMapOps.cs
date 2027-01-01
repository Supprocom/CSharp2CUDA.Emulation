using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Implements validation, sub-byte element packing, the interleave layout, the swizzle patterns and the 1-D through
/// 5-D tiled transfers of <see cref="CUtensorMap"/>, as the PTX ISA document describes them in "Tensors".
/// </summary>
internal static unsafe class TensorMapOps
{
    // UGG override: UGG7001
    // Why: CUDA Driver API and PTX TMA specifications fix rank to 1..5, batch rank to 4, interleaved rank to 3..5, and multi-D shared alignment to 128B.
    private const int
        MaxRank = 5,
        MinRank = 1,
        MinBatchRank = 4,
        MinInterleaveRank = 3,
        ChunkBytes = 16,
        Flip8Bytes = 8,
        BitsPerByte = 8,
        BitsU4 = 4,
        BitsU6 = 6,
        Bits16 = 16,
        Bits32 = 32,
        Bits64 = 64;

    // UGG override: UGG7001
    // Why: CUDA Driver API cuTensorMapEncodeTiled fixes global dimensions to 1..2^31, global strides below 2^40, box dimensions to 1..256 and element strides to 1..8.
    private const ulong
        MaxGlobalDim = 1UL << 31,
        GlobalStrideLimit = 1UL << 40;

    // UGG override: UGG7001
    // Why: CUDA Driver API cuTensorMapEncodeTiled fixes global dimensions to 1..2^31, global strides below 2^40, box dimensions to 1..256 and element strides to 1..8.
    private const uint
        MaxBoxDim = 256,
        MaxElementStride = 8;

    // UGG override: UGG7001
    // Why: PTX ISA, "Padding and alignment of the sub-byte types", pads each 16 elements of the ALIGN16B types to 16 bytes; CUDA fixes their box to 128 elements and globalDim[0] to multiples of 128, and of 2 for ALIGN8B.
    private const int
        PaddedGroupElements = 16,
        PaddedGroupBits = 128,
        PaddedBoxDim = 128,
        Align8BDimMultiple = 2;

    // UGG override: UGG7001
    // Why: CUDA Driver API and PTX TMA specifications fix alignment boundaries to 16, 32, 64, and 128 bytes.
    private const nuint
        Align16 = 16,
        Align32 = 32,
        Align64 = 64,
        Align128 = 128,
        LinesPerPattern = 8;

    private const byte InitializedFlag = 1;

    // UGG override: UGG7001
    // Why: PTX ISA tensormap.replace defines swizzle_mode 0 (none), 1 (32B), 2 (64B), 3 (128B) and 4 (96B).
    internal const byte
        SwizzleNone = 0,
        Swizzle32B = 1,
        Swizzle64B = 2,
        Swizzle128B = 3,
        Swizzle96B = 4;

    // UGG override: UGG7001
    // Why: PTX ISA "Swizzling Modes" / tensormap.replace.tile.swizzle_atomicity defines sub-modes 0 (16B), 1 (32B), 2 (32B+8B-flip), and 3 (64B).
    internal const byte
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
        ValidateEncodeArguments(tensorDataType, tensorRank, interleave, swizzle, l2, fill);
        ValidateGlobalLayout(tensorDataType, tensorRank, globalAddress, globalDim, globalStrides, interleave);
        ValidateBox(tensorDataType, tensorRank, boxDim, elementStrides, interleave, swizzle);

        tensorMap = default;
        PopulateTensorMap(ref tensorMap, tensorDataType, tensorRank, globalAddress, globalDim, globalStrides, boxDim, elementStrides, interleave, swizzle, l2, fill);
        return 0;
    }

    internal static long CopyGlobalToShared(void* destination, CUtensorMap* tensorMap, ReadOnlySpan<int> coordinates)
    {
        ValidateTransfer(destination, tensorMap, coordinates, isWrite: false);
        var bytes = TransferTile((byte*)destination, tensorMap, coordinates, isWrite: false);
        Interlocked.MemoryBarrier();
        return bytes;
    }

    internal static void CopySharedToGlobal(CUtensorMap* tensorMap, ReadOnlySpan<int> coordinates, void* source)
    {
        ValidateTransfer(source, tensorMap, coordinates, isWrite: true);
        for (var d = 0; d < tensorMap->Rank; d++)
        {
            if (coordinates[d] < 0)
            {
                throw new ArgumentException($"Coordinate {d} of a TMA write cannot be negative, got {coordinates[d]}.", nameof(coordinates));
            }
        }

        _ = TransferTile((byte*)source, tensorMap, coordinates, isWrite: true);
        Interlocked.MemoryBarrier();
    }

    /// <summary>
    /// Computes the swizzled byte offset within a 128-byte line of shared memory, by the PTX ISA's "Swizzling Modes".
    /// Every mode is an involution, so loads and stores apply the identical mapping.
    /// </summary>
    internal static int SwizzleByteOffset(int row, int colByte, byte mode, byte atomicity)
    {
        var chunk = colByte / ChunkBytes;
        var intra = colByte % ChunkBytes;
        var (swizzledChunk, flip) = SwizzleChunk(row, chunk, mode, atomicity);
        var swizzledIntra = flip && (row & 1) != 0 ? intra ^ Flip8Bytes : intra;
        return (swizzledChunk * ChunkBytes) + swizzledIntra;
    }

    // The PTX ISA's "Valid combination of swizzle-atomicity with swizzling-mode": only 128B takes one other than 16B.
    private static (int Chunk, bool Flip8B) SwizzleChunk(int row, int chunk, byte mode, byte atomicity) =>
        (mode, atomicity) switch
        {
            (SwizzleNone, _) => (chunk, false),
            (Swizzle32B, Atomicity16B) => (chunk ^ (row & 1), false),
            (Swizzle64B, Atomicity16B) => (chunk ^ (row & 3), false),
            (Swizzle96B, Atomicity16B) => (chunk ^ (row & 1), false),
            (Swizzle128B, Atomicity16B) => (chunk ^ (row & 7), false),
            (Swizzle128B, Atomicity32B) => (chunk ^ ((row & 3) << 1), false),
            (Swizzle128B, Atomicity32BFlip8B) => (chunk ^ ((row & 3) << 1), true),
            (Swizzle128B, Atomicity64B) => (chunk ^ ((row & 1) << 2), false),
            _ => throw new ArgumentException($"Swizzle atomicity {atomicity} is not valid with swizzle mode {mode}.", nameof(atomicity)),
        };

    private static void ValidateEncodeArguments(
        CUtensorMapDataType tensorDataType,
        uint tensorRank,
        CUtensorMapInterleave interleave,
        CUtensorMapSwizzle swizzle,
        CUtensorMapL2promotion l2,
        CUtensorMapFloatOOBfill fill)
    {
        if (tensorRank is < MinRank or > MaxRank)
        {
            throw new ArgumentException($"tensorRank must be between {MinRank} and {MaxRank}, got {tensorRank}.", nameof(tensorRank));
        }

        if (!Enum.IsDefined(tensorDataType))
        {
            throw new ArgumentException($"Invalid CUtensorMapDataType: {tensorDataType}.", nameof(tensorDataType));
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

        ValidateModes(tensorDataType, tensorRank, interleave, swizzle);
    }

    private static void ValidateModes(
        CUtensorMapDataType tensorDataType,
        uint tensorRank,
        CUtensorMapInterleave interleave,
        CUtensorMapSwizzle swizzle)
    {
        // Throws for a packed data type.
        _ = InterleaveSliceBytes(interleave, tensorDataType);

        if (interleave != CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE && tensorRank < MinInterleaveRank)
        {
            throw new ArgumentException($"tensorRank must be at least {MinInterleaveRank} with {interleave}, got {tensorRank}.", nameof(tensorRank));
        }

        if (swizzle == CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_96B
            || (interleave == CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_32B && swizzle != CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B)
            || (IsPadded(tensorDataType) && !IsPaddedTypeSwizzle(tensorDataType, swizzle)))
        {
            throw new ArgumentException($"{swizzle} is not allowed for {tensorDataType} with {interleave}.", nameof(swizzle));
        }
    }

    private static bool IsPaddedTypeSwizzle(CUtensorMapDataType tensorDataType, CUtensorMapSwizzle swizzle) =>
        swizzle is CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE
            or CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B
            or CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B
        || (swizzle == CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B
            && tensorDataType == CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B);

    private static void ValidateGlobalLayout(
        CUtensorMapDataType tensorDataType,
        uint tensorRank,
        void* globalAddress,
        ulong* globalDim,
        ulong* globalStrides,
        CUtensorMapInterleave interleave)
    {
        var align = interleave == CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_32B || IsPadded(tensorDataType) ? Align32 : Align16;
        if (((nuint)globalAddress % align) != 0)
        {
            throw new ArgumentException($"globalAddress must be {align}-byte aligned, got 0x{(nuint)globalAddress:X}.", nameof(globalAddress));
        }

        for (uint d = 0; d < tensorRank; d++)
        {
            if (globalDim[d] is 0 or > MaxGlobalDim)
            {
                throw new ArgumentException($"globalDim[{d}] must be between 1 and {MaxGlobalDim}, got {globalDim[d]}.", nameof(globalDim));
            }
        }

        var multiple = IsPadded(tensorDataType) ? PaddedBoxDim
            : tensorDataType == CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B ? Align8BDimMultiple : 1;
        if (globalDim[0] % (ulong)multiple != 0)
        {
            throw new ArgumentException($"globalDim[0] must be a multiple of {multiple} for {tensorDataType}, got {globalDim[0]}.", nameof(globalDim));
        }

        // UGG override: UGG7001
        // Why: CUDA Driver API specifies globalStrides contains tensorRank - 1 entries.
        for (uint d = 0; d < tensorRank - 1; d++)
        {
            if (globalStrides[d] is 0 or >= GlobalStrideLimit || (globalStrides[d] % align) != 0)
            {
                throw new ArgumentException(
                    $"globalStrides[{d}] must be a positive multiple of {align} bytes below {GlobalStrideLimit}, got {globalStrides[d]}.",
                    nameof(globalStrides));
            }
        }
    }

    private static void ValidateBox(
        CUtensorMapDataType tensorDataType,
        uint tensorRank,
        uint* boxDim,
        uint* elementStrides,
        CUtensorMapInterleave interleave,
        CUtensorMapSwizzle swizzle)
    {
        for (uint d = 0; d < tensorRank; d++)
        {
            if (boxDim[d] is 0 or > MaxBoxDim)
            {
                throw new ArgumentException($"boxDim[{d}] must be between 1 and {MaxBoxDim}, got {boxDim[d]}.", nameof(boxDim));
            }

            if (elementStrides[d] is 0 or > MaxElementStride)
            {
                throw new ArgumentException($"elementStrides[{d}] must be between 1 and {MaxElementStride}, got {elementStrides[d]}.", nameof(elementStrides));
            }
        }

        if (IsPadded(tensorDataType) && boxDim[0] != PaddedBoxDim)
        {
            throw new ArgumentException($"boxDim[0] must be {PaddedBoxDim} for {tensorDataType}, got {boxDim[0]}.", nameof(boxDim));
        }

        if (interleave != CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE)
        {
            return;
        }

        var rowBits = (long)boxDim[0] * ElementBits(tensorDataType);
        if (rowBits % ((long)Align16 * BitsPerByte) != 0)
        {
            throw new ArgumentException($"boxDim[0] times the element size must be a multiple of 16 bytes, got boxDim[0] = {boxDim[0]}.", nameof(boxDim));
        }

        if (swizzle != CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE && rowBits > (long)SwizzleSpan(swizzle) * BitsPerByte)
        {
            throw new ArgumentException($"boxDim[0] times the element size must not exceed the span of {swizzle}, got boxDim[0] = {boxDim[0]}.", nameof(boxDim));
        }
    }

    private static nuint SwizzleSpan(CUtensorMapSwizzle swizzle) =>
        swizzle switch
        {
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B => Align32,
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B => Align64,
            _ => Align128,
        };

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
        (map.Swizzle, map.SwizzleAtomicity) = PtxSwizzle(swizzle);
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

    // The driver API's swizzle as the two fields PTX has: the mode and the atomicity.
    private static (byte Mode, byte Atomicity) PtxSwizzle(CUtensorMapSwizzle swizzle) =>
        swizzle switch
        {
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE => (SwizzleNone, Atomicity16B),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B => (Swizzle32B, Atomicity16B),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B => (Swizzle64B, Atomicity16B),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B => (Swizzle128B, Atomicity16B),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_96B => (Swizzle96B, Atomicity16B),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B => (Swizzle128B, Atomicity32B),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B => (Swizzle128B, Atomicity32BFlip8B),
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B => (Swizzle128B, Atomicity64B),
            _ => throw new ArgumentException($"Unsupported CUtensorMapSwizzle value: {swizzle}.", nameof(swizzle)),
        };

    private static void ValidateTransfer(void* sharedPtr, CUtensorMap* tensorMap, ReadOnlySpan<int> coordinates, bool isWrite)
    {
        if (tensorMap is null || tensorMap->Flags == 0 || tensorMap->Rank is < MinRank or > MaxRank)
        {
            throw new ArgumentException("The tensor map is null or has not been initialized.", nameof(tensorMap));
        }

        var dataType = (CUtensorMapDataType)tensorMap->DataType;
        if (isWrite && dataType == CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B)
        {
            throw new ArgumentException($"{dataType} can only be loaded, not stored.", nameof(tensorMap));
        }

        var swizzle = (tensorMap->Swizzle, tensorMap->SwizzleAtomicity);
        if (!isWrite && dataType == CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B
            && swizzle == (Swizzle128B, Atomicity64B))
        {
            throw new ArgumentException($"{dataType} can be stored but not loaded with 128B swizzling of 64B atomicity.", nameof(tensorMap));
        }

        if (isWrite && swizzle == (Swizzle128B, Atomicity32BFlip8B))
        {
            throw new ArgumentException("A swizzle that flips 8 bytes can only be loaded, not stored.", nameof(tensorMap));
        }

        if (coordinates.Length < tensorMap->Rank)
        {
            throw new ArgumentException($"Expected {tensorMap->Rank} coordinates, got {coordinates.Length}.", nameof(coordinates));
        }

        if (IsPadded(dataType) && coordinates[0] % PaddedBoxDim != 0)
        {
            throw new ArgumentException($"The first coordinate must be a multiple of {PaddedBoxDim} for {dataType}, got {coordinates[0]}.", nameof(coordinates));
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

    // Returns the bytes of shared memory the tile takes, with the padding of interleaved and ALIGN16B layouts.
    private static long TransferTile(byte* sharedBase, CUtensorMap* map, ReadOnlySpan<int> coords, bool isWrite)
    {
        var dataType = (CUtensorMapDataType)map->DataType;
        var bits = ElementBits(dataType);
        var interleaveBytes = InterleaveSliceBytes((CUtensorMapInterleave)map->Interleave, dataType);
        var sliceElems = interleaveBytes * BitsPerByte / bits;
        var padded = IsPadded(dataType);
        // A store from a padded layout takes one element from each byte; a load packs the elements of a group.
        var paddedStep = isWrite ? BitsPerByte : bits;

        Span<uint> box = stackalloc uint[MaxRank];
        Span<int> idx = stackalloc int[MaxRank];
        FillLoadedShape(map, box);
        var channels = box[0];
        if (sliceElems > 0)
        {
            box[0] = (channels + (uint)sliceElems - 1) / (uint)sliceElems * (uint)sliceElems;
        }

        var totalElements = (long)box[0] * box[1] * box[2] * box[3] * box[4];
        for (long flat = 0; flat < totalElements; flat++)
        {
            DecomposeFlat(flat, box, idx);
            var slot = ComputeSharedSlot(idx, box, map->Rank, sliceElems);
            var sharedBit = padded
                ? (slot / PaddedGroupElements * PaddedGroupBits) + (slot % PaddedGroupElements * paddedStep)
                : slot * bits;
            var element = SwizzledByte(sharedBase + (sharedBit / BitsPerByte), map);
            var shift = (int)(sharedBit % BitsPerByte);
            if (idx[0] < channels)
            {
                MoveElement(map, element, shift, GlobalBitOffset(map, coords, idx, bits), bits, isWrite);
            }
            else if (!isWrite)
            {
                // The channels that fill the last interleave slice are zeros.
                FillElement(element, shift, bits, dataType, CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            }
        }

        return totalElements * (padded ? BitsPerByte : bits) / BitsPerByte;
    }

    // A global bit offset of -1 is an element outside the tensor: a load fills it and a store skips it.
    private static void MoveElement(CUtensorMap* map, byte* element, int shift, long globalBit, int bits, bool isWrite)
    {
        var global = (byte*)map->GlobalAddress;
        if (globalBit < 0)
        {
            if (!isWrite)
            {
                FillElement(element, shift, bits, (CUtensorMapDataType)map->DataType, (CUtensorMapFloatOOBfill)map->OobFill);
            }
        }
        else if (isWrite)
        {
            CopyElement(element, shift, global, globalBit, bits);
        }
        else
        {
            CopyElement(global, globalBit, element, shift, bits);
        }
    }

    // The elements TMA moves along each dimension: ceil(boxDim / elementStride).
    private static void FillLoadedShape(CUtensorMap* map, Span<uint> shape)
    {
        shape.Fill(1u);
        for (uint d = 0; d < map->Rank; d++)
        {
            var stride = Stride(map, d);
            shape[(int)d] = (map->GetBoxDim(d) + stride - 1) / stride;
        }
    }

    // Without interleave the element stride of dimension 0 is ignored.
    private static uint Stride(CUtensorMap* map, uint d) =>
        d == 0 && map->Interleave == (byte)CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE ? 1u : map->GetElementStride(d);

    // The element's bit offset from the tensor's global address, or -1 if it lies outside the tensor.
    private static long GlobalBitOffset(CUtensorMap* map, ReadOnlySpan<int> baseCoords, ReadOnlySpan<int> boxIdx, int bits)
    {
        var offset = 0L;
        for (uint d = 0; d < map->Rank; d++)
        {
            var coordinate = baseCoords[(int)d] + ((long)boxIdx[(int)d] * Stride(map, d));
            if (coordinate < 0 || (ulong)coordinate >= map->GetGlobalDim(d))
            {
                return -1;
            }

            offset += d == 0 ? coordinate * bits : coordinate * (long)map->GetGlobalStride(d - 1) * BitsPerByte;
        }

        return offset;
    }

    // Swizzling goes by the 128-byte line of the address, not by the row of the box.
    private static byte* SwizzledByte(byte* linear, CUtensorMap* map)
    {
        var address = (nuint)linear;
        var line = (int)(address / Align128 % LinesPerPattern);
        var column = (int)(address % Align128);
        return linear - column + SwizzleByteOffset(line, column, map->Swizzle, map->SwizzleAtomicity);
    }

    private static void CopyElement(byte* source, long sourceBit, byte* target, long targetBit, int bits)
    {
        if (bits % BitsPerByte == 0)
        {
            Buffer.MemoryCopy(source + (sourceBit / BitsPerByte), target + (targetBit / BitsPerByte), bits / BitsPerByte, bits / BitsPerByte);
            return;
        }

        WriteBits(target, targetBit, bits, ReadBits(source, sourceBit, bits));
    }

    private static int ReadBits(byte* source, long bitOffset, int bits)
    {
        var value = 0;
        for (var i = 0; i < bits; i++)
        {
            var at = bitOffset + i;
            value |= ((source[at / BitsPerByte] >> (int)(at % BitsPerByte)) & 1) << i;
        }

        return value;
    }

    private static void WriteBits(byte* target, long bitOffset, int bits, int value)
    {
        for (var i = 0; i < bits; i++)
        {
            var at = bitOffset + i;
            var mask = 1 << (int)(at % BitsPerByte);
            var current = target[at / BitsPerByte];
            target[at / BitsPerByte] = (byte)(((value >> i) & 1) != 0 ? current | mask : current & ~mask);
        }
    }

    private static void FillElement(byte* target, int shift, int bits, CUtensorMapDataType dataType, CUtensorMapFloatOOBfill fill)
    {
        if (bits % BitsPerByte != 0)
        {
            WriteBits(target, shift, bits, 0);
            return;
        }

        WriteOobFill(target, dataType, fill, bits / BitsPerByte);
    }

    private static void WriteOobFill(byte* target, CUtensorMapDataType dataType, CUtensorMapFloatOOBfill fill, int elemBytes)
    {
        var dest = new Span<byte>(target, elemBytes);
        if (fill != CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA)
        {
            dest.Clear();
            return;
        }

        switch (dataType)
        {
            case CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT16:
                MemoryMarshal.Write(dest, HalfQuietNaN);
                break;
            case CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16:
                MemoryMarshal.Write(dest, BFloat16QuietNaN);
                break;
            case CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32:
            case CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ:
            case CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32:
            case CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ:
                MemoryMarshal.Write(dest, FloatQuietNaN);
                break;
            case CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT64:
                MemoryMarshal.Write(dest, DoubleQuietNaN);
                break;
            default:
                dest.Clear();
                break;
        }
    }

    // The element's place in the shared tile, counted in elements.
    private static long ComputeSharedSlot(
        ReadOnlySpan<int> idx,
        ReadOnlySpan<uint> box,
        int rank,
        int sliceElems)
    {
        if (sliceElems == 0)
        {
            var offset = (long)idx[0];
            var stride = (long)box[0];
            for (var d = 1; d < rank; d++)
            {
                offset += idx[d] * stride;
                stride *= box[d];
            }

            return offset;
        }

        // Interleave layout: NC/8DHWC8 (16B slice) and NC/16HWC16 (32B slice); box[0] is a whole number of slices.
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

        offsetElems += sliceIdx * mult;
        mult *= box[0] / sliceElems;
        if (rank >= MinBatchRank)
        {
            offsetElems += idx[rank - 1] * mult;
        }

        return offsetElems;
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

    private static int InterleaveSliceBytes(CUtensorMapInterleave interleave, CUtensorMapDataType dataType)
    {
        if (interleave == CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE)
        {
            return 0;
        }

        if (ElementBits(dataType) % BitsPerByte != 0)
        {
            throw new ArgumentException($"Interleave mode {interleave} is not valid for packed data type {dataType}.", nameof(interleave));
        }

        return interleave switch
        {
            CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_16B => (int)Align16,
            CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_32B => (int)Align32,
            _ => throw new ArgumentException($"Invalid CUtensorMapInterleave value: {interleave}.", nameof(interleave)),
        };
    }

    private static int ElementBits(CUtensorMapDataType dataType) =>
        dataType switch
        {
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B => BitsU4,
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B => BitsU6,
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8 => BitsPerByte,
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT16
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT16
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 => Bits16,
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ => Bits32,
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT64
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT64
                or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT64 => Bits64,
            _ => throw new ArgumentException($"Unsupported CUtensorMapDataType value: {dataType}.", nameof(dataType)),
        };

    private static bool IsPadded(CUtensorMapDataType dataType) =>
        dataType is CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B;

    private static bool IsFloatType(CUtensorMapDataType dataType) =>
        dataType is CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT16
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT64
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32
            or CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ;
}
