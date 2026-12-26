using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Tracks per-tile residency for sparse CUDA arrays using 64 KiB tiles with Vulkan 1.4 standard block shapes.
/// Reads are lock-free via <see cref="Volatile.Read(ref byte)"/>.
/// </summary>
internal sealed unsafe class SparseResidency
{
    // UGG override: UGG7001
    // Why: sparse tiles are always 65536 bytes (64 KiB), matching Vulkan 1.4 standard sparse image block shapes.
    public const ulong TileSizeBytes = 65536;

    // UGG override: UGG7001
    // Why: Vulkan 1.4 standard 64 KiB sparse block shapes for element sizes 1, 2, 4, 8, and 16 bytes (index = log2(elementSize)).
    private static readonly cudaArraySparseTileExtent[] Standard2DTiles =
    [
        new() { width = 256, height = 256, depth = 1 },
        new() { width = 256, height = 128, depth = 1 },
        new() { width = 128, height = 128, depth = 1 },
        new() { width = 128, height = 64, depth = 1 },
        new() { width = 64, height = 64, depth = 1 },
    ];

    private static readonly cudaArraySparseTileExtent[] Standard3DTiles =
    [
        new() { width = 64, height = 32, depth = 32 },
        new() { width = 32, height = 32, depth = 32 },
        new() { width = 32, height = 32, depth = 16 },
        new() { width = 32, height = 16, depth = 16 },
        new() { width = 16, height = 16, depth = 16 },
    ];

    // UGG override: UGG7001
    // Why: maximum supported element size in bytes for Vulkan standard sparse block shapes (1, 2, 4, 8, 16 bytes).
    private const nuint MaxStandardElementSize = 16;

    private readonly byte[] _mapped;
    private readonly TextureArrayEntry _array;
    private readonly uint _tileW;
    private readonly uint _tileH;
    private readonly uint _tileD;
    private readonly nuint _tilesX;
    private readonly nuint _tilesY;
    private readonly nuint _tilesZ;

    public SparseResidency(TextureArrayEntry array, cudaArraySparseTileExtent tileExtent)
    {
        _array = array;
        _tileW = tileExtent.width;
        _tileH = tileExtent.height;
        _tileD = tileExtent.depth;
        _tilesX = (array.Width + _tileW - 1) / _tileW;
        _tilesY = (array.Height + _tileH - 1) / _tileH;
        _tilesZ = array.Is3D ? (array.Slices + _tileD - 1) / _tileD : array.Slices;
        _mapped = new byte[checked((int)(_tilesX * _tilesY * _tilesZ))];
    }

    public bool IsTexelMapped(nuint x, nuint y, nuint slice)
    {
        if (x >= _array.Width || y >= _array.Height || slice >= _array.Slices)
        {
            return false;
        }

        var tx = x / _tileW;
        var ty = y / _tileH;
        var tz = _array.Is3D ? slice / _tileD : slice;
        var index = (((tz * _tilesY) + ty) * _tilesX) + tx;
        return Volatile.Read(ref _mapped[index]) != 0;
    }

    public bool IsByteRangeMapped(nuint xBytes, nuint sizeBytes, nuint y, nuint slice)
    {
        if (sizeBytes == 0)
        {
            return true;
        }

        var elemSize = _array.ElementSize;
        var firstX = xBytes / elemSize;
        var lastX = (xBytes + sizeBytes - 1) / elemSize;
        for (var x = firstX; x <= lastX; x++)
        {
            if (!IsTexelMapped(x, y, slice))
            {
                return false;
            }
        }

        return true;
    }

    public void SetTileRange(nuint offsetX, nuint offsetY, nuint offsetZ, nuint extentW, nuint extentH, nuint extentD, nuint layer, bool map)
    {
        var tx0 = offsetX / _tileW;
        var tx1 = (offsetX + extentW + _tileW - 1) / _tileW;
        var ty0 = offsetY / _tileH;
        var ty1 = (offsetY + extentH + _tileH - 1) / _tileH;
        var tz0 = _array.Is3D ? offsetZ / _tileD : layer;
        var tz1 = _array.Is3D ? (offsetZ + extentD + _tileD - 1) / _tileD : layer + 1;
        for (var tz = tz0; tz < tz1; tz++)
        {
            for (var ty = ty0; ty < ty1; ty++)
            {
                for (var tx = tx0; tx < tx1; tx++)
                {
                    var index = (((tz * _tilesY) + ty) * _tilesX) + tx;
                    Volatile.Write(ref _mapped[index], map ? (byte)1 : (byte)0);
                    if (!map)
                    {
                        ZeroTile(tx, ty, tz);
                    }
                }
            }
        }
    }

    public void SetAll(bool map)
    {
        for (var i = 0; i < _mapped.Length; i++)
        {
            Volatile.Write(ref _mapped[i], map ? (byte)1 : (byte)0);
        }

        if (!map)
        {
            NativeMemory.Clear(_array.Data, _array.SlicePitchBytes * _array.Slices);
        }
    }

    public static cudaArraySparseTileExtent ComputeTileExtent(in cudaExtent extent, uint flags, nuint elementSize)
    {
        var isLayered = (flags & CudaCalls.cudaArrayLayered) != 0;
        var isCubemap = (flags & CudaCalls.cudaArrayCubemap) != 0;
        var is3D = extent.height > 0 && extent.depth > 0 && !isLayered && !isCubemap;
        if (extent.height == 0)
        {
            return new cudaArraySparseTileExtent { width = (uint)(TileSizeBytes / elementSize), height = 1, depth = 1 };
        }

        if (elementSize == 0 || elementSize > MaxStandardElementSize || !BitOperations.IsPow2(elementSize))
        {
            throw new ArgumentException("Sparse arrays require element sizes of 1, 2, 4, 8, or 16 bytes.", nameof(flags));
        }

        var index = BitOperations.Log2(elementSize);
        return is3D ? Standard3DTiles[index] : Standard2DTiles[index];
    }

    public static cudaArraySparseProperties ComputeSingleArrayProperties(
        in cudaExtent extent,
        uint flags,
        nuint elementSize,
        nuint totalBytes)
    {
        var tile = ComputeTileExtent(in extent, flags, elementSize);
        var hasTail = IsSmallerThanTile(in extent, flags, in tile);
        return new cudaArraySparseProperties
        {
            tileExtent = tile,
            miptailFirstLevel = hasTail ? 0u : 1u,
            miptailSize = hasTail ? RoundUpToTileBytes(totalBytes) : 0ul,
            flags = CudaCalls.cudaArraySparsePropertiesSingleMipTail,
        };
    }

    public static cudaArraySparseProperties ComputeMipmappedProperties(
        cudaExtent[] levelExtents,
        nuint[] levelBytes,
        uint flags,
        nuint elementSize)
    {
        var tile = ComputeTileExtent(in levelExtents[0], flags, elementSize);
        var firstTail = (uint)levelExtents.Length;
        ulong tailBytes = 0;
        for (var i = 0; i < levelExtents.Length; i++)
        {
            if (firstTail == (uint)levelExtents.Length && IsSmallerThanTile(in levelExtents[i], flags, in tile))
            {
                firstTail = (uint)i;
            }

            if ((uint)i >= firstTail)
            {
                tailBytes += levelBytes[i];
            }
        }

        return new cudaArraySparseProperties
        {
            tileExtent = tile,
            miptailFirstLevel = firstTail,
            miptailSize = tailBytes == 0 ? 0ul : RoundUpToTileBytes(tailBytes),
            flags = CudaCalls.cudaArraySparsePropertiesSingleMipTail,
        };
    }

    public static void ApplyMapOperations(CUarrayMapInfo* mapInfoList, uint count, string paramName)
    {
        if (count == 0)
        {
            return;
        }

        if (mapInfoList is null)
        {
            throw new ArgumentException("Map info list cannot be null when count is greater than zero.", paramName);
        }

        var ops = new MapOp[count];
        for (var i = 0; i < count; i++)
        {
            ops[i] = ValidateMapOp(in mapInfoList[i], paramName);
        }

        foreach (var op in ops)
        {
            if (op.IsMipTail)
            {
                for (var level = op.MipTailStart; level < op.Targets.Length; level++)
                {
                    op.Targets[level].Sparse?.SetAll(op.Map);
                }
            }
            else
            {
                op.Targets[0].Sparse?.SetTileRange(
                    op.OffsetX,
                    op.OffsetY,
                    op.OffsetZ,
                    op.ExtentW,
                    op.ExtentH,
                    op.ExtentD,
                    op.Layer,
                    op.Map);
            }
        }
    }

    private static bool IsSmallerThanTile(in cudaExtent extent, uint flags, in cudaArraySparseTileExtent tile)
    {
        var isLayered = (flags & CudaCalls.cudaArrayLayered) != 0;
        var isCubemap = (flags & CudaCalls.cudaArrayCubemap) != 0;
        var is3D = extent.height > 0 && extent.depth > 0 && !isLayered && !isCubemap;
        if (extent.width < tile.width)
        {
            return true;
        }

        if (extent.height > 0 && extent.height < tile.height)
        {
            return true;
        }

        return is3D && extent.depth < tile.depth;
    }

    private static ulong RoundUpToTileBytes(ulong bytes)
    {
        if (bytes == 0)
        {
            return 0;
        }

        return ((bytes + TileSizeBytes - 1) / TileSizeBytes) * TileSizeBytes;
    }

    private static MapOp ValidateMapOp(in CUarrayMapInfo info, string paramName)
    {
        if (info.memOperationType is not (CUmemOperationType.CU_MEM_OPERATION_TYPE_MAP or CUmemOperationType.CU_MEM_OPERATION_TYPE_UNMAP))
        {
            throw new ArgumentException("Invalid memory operation type in map info.", paramName);
        }

        var map = info.memOperationType == CUmemOperationType.CU_MEM_OPERATION_TYPE_MAP;
        TextureArrayEntry[] targets;
        cudaArraySparseProperties props;
        bool isMipmapped;
        switch (info.resourceType)
        {
            case CUresourcetype.CU_RESOURCE_TYPE_ARRAY:
                var arr = TextureRegistry.GetArray(info.resource.array.Handle);
                if (!arr.IsSparse)
                {
                    throw new ArgumentException("Target array was not allocated with cudaArraySparse.", paramName);
                }

                targets = [arr];
                props = arr.SparseProperties;
                isMipmapped = false;
                break;
            case CUresourcetype.CU_RESOURCE_TYPE_MIPMAPPED_ARRAY:
                var mip = TextureRegistry.GetMipmappedArray(info.resource.mipmap.Handle);
                if (!mip.IsSparse)
                {
                    throw new ArgumentException("Target mipmapped array was not allocated with cudaArraySparse.", paramName);
                }

                targets = mip.LevelEntries;
                props = mip.SparseProperties;
                isMipmapped = true;
                break;
            default:
                throw new ArgumentException("Sparse mapping supports only array and mipmapped array resources.", paramName);
        }

        return info.subresourceType switch
        {
            CUarraySparseSubresourceType.CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_MIPTAIL =>
                ValidateMipTailOp(targets, props, in info.subresource.miptail, map, paramName),
            CUarraySparseSubresourceType.CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL =>
                ValidateSparseLevelOp(targets, props, isMipmapped, in info.subresource.sparseLevel, map, paramName),
            _ => throw new ArgumentException("Invalid sparse subresource type.", paramName),
        };
    }

    private static MapOp ValidateMipTailOp(
        TextureArrayEntry[] targets,
        cudaArraySparseProperties props,
        in CUarrayMapInfoMiptail miptail,
        bool map,
        string paramName)
    {
        if (props.miptailFirstLevel >= (uint)targets.Length || miptail.layer != 0)
        {
            throw new ArgumentException("Target resource has no matching single mip tail.", paramName);
        }

        return new MapOp(targets, true, (int)props.miptailFirstLevel, 0, 0, 0, 0, 0, 0, 0, map);
    }

    private static MapOp ValidateSparseLevelOp(
        TextureArrayEntry[] targets,
        cudaArraySparseProperties props,
        bool isMipmapped,
        in CUarrayMapInfoSparseLevel region,
        bool map,
        string paramName)
    {
        if (region.level >= (uint)targets.Length || (isMipmapped && region.level >= props.miptailFirstLevel))
        {
            throw new ArgumentException("Sparse level index is out of range or inside the mip tail.", paramName);
        }

        var level = targets[region.level];
        if (region.extentWidth == 0 || region.extentHeight == 0 || region.extentDepth == 0)
        {
            throw new ArgumentException("Sparse mapping extent must be non-zero.", paramName);
        }

        ValidateAxis(region.offsetX, region.extentWidth, level.Width, props.tileExtent.width, paramName);
        ValidateAxis(region.offsetY, region.extentHeight, level.Height, props.tileExtent.height, paramName);
        if (level.Is3D)
        {
            if (region.layer != 0)
            {
                throw new ArgumentException("Layer must be zero for a 3D sparse array.", paramName);
            }

            ValidateAxis(region.offsetZ, region.extentDepth, level.Slices, props.tileExtent.depth, paramName);
        }
        else
        {
            if (region.offsetZ != 0 || region.extentDepth != 1 || region.layer >= level.Slices)
            {
                throw new ArgumentException("Sparse layer or Z range is out of bounds.", paramName);
            }
        }

        return new MapOp(
            [level],
            false,
            0,
            region.offsetX,
            region.offsetY,
            region.offsetZ,
            region.extentWidth,
            region.extentHeight,
            region.extentDepth,
            region.layer,
            map);
    }

    private static void ValidateAxis(uint offset, uint extent, nuint size, uint tileSize, string paramName)
    {
        if (offset % tileSize != 0 || offset >= size)
        {
            throw new ArgumentException("Sparse mapping offset must be a tile-aligned coordinate inside the level.", paramName);
        }

        if (extent > size - offset)
        {
            throw new ArgumentException("Sparse mapping extent exceeds the level bounds.", paramName);
        }

        if (extent % tileSize != 0 && offset + extent != size)
        {
            throw new ArgumentException("Sparse mapping extent must be a multiple of the tile size or end at the level edge.", paramName);
        }
    }

    private void ZeroTile(nuint tx, nuint ty, nuint tz)
    {
        var x0 = tx * _tileW;
        var x1 = Math.Min(x0 + _tileW, _array.Width);
        var y0 = ty * _tileH;
        var y1 = Math.Min(y0 + _tileH, _array.Height);
        var z0 = _array.Is3D ? tz * _tileD : tz;
        var z1 = _array.Is3D ? Math.Min(z0 + _tileD, _array.Slices) : tz + 1;
        var byteOffset = x0 * _array.ElementSize;
        var byteCount = (x1 - x0) * _array.ElementSize;
        for (var z = z0; z < z1; z++)
        {
            var slicePtr = _array.Data + (z * _array.SlicePitchBytes);
            for (var y = y0; y < y1; y++)
            {
                NativeMemory.Clear(slicePtr + (y * _array.RowPitchBytes) + byteOffset, byteCount);
            }
        }
    }

    private readonly record struct MapOp(
        TextureArrayEntry[] Targets,
        bool IsMipTail,
        int MipTailStart,
        nuint OffsetX,
        nuint OffsetY,
        nuint OffsetZ,
        nuint ExtentW,
        nuint ExtentH,
        nuint ExtentD,
        nuint Layer,
        bool Map);
}
