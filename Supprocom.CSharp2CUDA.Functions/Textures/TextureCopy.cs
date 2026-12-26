using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

internal static unsafe class TextureCopy
{
    public static void Copy2DToArray(
        cudaArray_t dst,
        nuint wOffset,
        nuint hOffset,
        void* src,
        nuint spitch,
        nuint width,
        nuint height,
        cudaMemcpyKind kind,
        string dstParamName,
        string widthParamName,
        string heightParamName,
        string pitchParamName,
        string srcParamName,
        string kindParamName)
    {
        TextureValidation.ValidateMemcpyKind(kind, kindParamName);
        var arrayEntry = TextureRegistry.GetArray(dst.Handle);
        if (!arrayEntry.IsParentCopyAllowed)
        {
            throw new ArgumentException("Copy to this multi-planar parent array must be performed through cudaArrayGetPlane.", dstParamName);
        }

        Validate2DBounds(
            arrayEntry,
            wOffset,
            hOffset,
            src,
            spitch,
            width,
            height,
            widthParamName,
            heightParamName,
            pitchParamName,
            srcParamName);
        if (width == 0 || height == 0)
        {
            return;
        }

        for (nuint row = 0; row < height; row++)
        {
            var srcRow = (byte*)src + (row * spitch);
            WriteArrayRow(arrayEntry, wOffset, hOffset + row, 0, srcRow, width);
        }
    }

    public static void Copy2DFromArray(
        void* dst,
        nuint dpitch,
        cudaArray_t src,
        nuint wOffset,
        nuint hOffset,
        nuint width,
        nuint height,
        cudaMemcpyKind kind,
        string srcArrayParamName,
        string widthParamName,
        string heightParamName,
        string pitchParamName,
        string dstParamName,
        string kindParamName)
    {
        TextureValidation.ValidateMemcpyKind(kind, kindParamName);
        var arrayEntry = TextureRegistry.GetArray(src.Handle);
        if (!arrayEntry.IsParentCopyAllowed)
        {
            throw new ArgumentException("Copy from this multi-planar parent array must be performed through cudaArrayGetPlane.", srcArrayParamName);
        }

        Validate2DBounds(
            arrayEntry,
            wOffset,
            hOffset,
            dst,
            dpitch,
            width,
            height,
            widthParamName,
            heightParamName,
            pitchParamName,
            dstParamName);
        if (width == 0 || height == 0)
        {
            return;
        }

        for (nuint row = 0; row < height; row++)
        {
            var dstRow = (byte*)dst + (row * dpitch);
            ReadArrayRow(arrayEntry, wOffset, hOffset + row, 0, dstRow, width);
        }
    }

    public static void Copy2DArrayToArray(
        cudaArray_t dst,
        nuint wOffsetDst,
        nuint hOffsetDst,
        cudaArray_t src,
        nuint wOffsetSrc,
        nuint hOffsetSrc,
        nuint width,
        nuint height,
        cudaMemcpyKind kind,
        string dstParamName,
        string srcParamName,
        string widthParamName,
        string heightParamName,
        string kindParamName)
    {
        TextureValidation.ValidateMemcpyKind(kind, kindParamName);
        var dstEntry = TextureRegistry.GetArray(dst.Handle);
        var srcEntry = TextureRegistry.GetArray(src.Handle);
        if (!dstEntry.IsParentCopyAllowed)
        {
            throw new ArgumentException("Copy to this multi-planar parent array must be performed through cudaArrayGetPlane.", dstParamName);
        }

        if (!srcEntry.IsParentCopyAllowed)
        {
            throw new ArgumentException("Copy from this multi-planar parent array must be performed through cudaArrayGetPlane.", srcParamName);
        }

        Validate2DArrayBounds(dstEntry, wOffsetDst, hOffsetDst, width, height, widthParamName, heightParamName);
        Validate2DArrayBounds(srcEntry, wOffsetSrc, hOffsetSrc, width, height, widthParamName, heightParamName);
        if (width != 0 && height != 0)
        {
            var bufferBytes = MultiplyChecked(width, height, widthParamName);
            var temp = (byte*)NativeMemory.Alloc(bufferBytes);
            try
            {
                for (nuint row = 0; row < height; row++)
                {
                    ReadArrayRow(srcEntry, wOffsetSrc, hOffsetSrc + row, 0, temp + (row * width), width);
                }

                for (nuint row = 0; row < height; row++)
                {
                    WriteArrayRow(dstEntry, wOffsetDst, hOffsetDst + row, 0, temp + (row * width), width);
                }
            }
            finally
            {
                NativeMemory.Free(temp);
            }
        }
    }

    public static void Copy3D(cudaMemcpy3DParms p, string paramName)
    {
        TextureValidation.ValidateMemcpyKind(p.kind, paramName);
        var src = ResolveEndpoint(p.srcArray, p.srcPtr, paramName);
        var dst = ResolveEndpoint(p.dstArray, p.dstPtr, paramName);
        var hasArray = src.Array is not null || dst.Array is not null;
        if (src.Array is not null && dst.Array is not null && src.Array.ElementSize != dst.Array.ElementSize)
        {
            throw new ArgumentException("Source and destination arrays must have the same element size.", paramName);
        }

        // UGG override: UGG7001
        // Why: pointer-to-pointer 3D copies measure width in bytes (element size of 1 byte).
        var elementSize = src.Array?.ElementSize ?? dst.Array?.ElementSize ?? 1;
        var widthBytes = hasArray ? MultiplyChecked(p.extent.width, elementSize, paramName) : p.extent.width;
        var srcXBytes = src.Array is not null ? MultiplyChecked(p.srcPos.x, src.Array.ElementSize, paramName) : p.srcPos.x;
        var dstXBytes = dst.Array is not null ? MultiplyChecked(p.dstPos.x, dst.Array.ElementSize, paramName) : p.dstPos.x;
        Validate3DEndpoint(in src, srcXBytes, p.srcPos.y, p.srcPos.z, widthBytes, p.extent.height, p.extent.depth, paramName);
        Validate3DEndpoint(in dst, dstXBytes, p.dstPos.y, p.dstPos.z, widthBytes, p.extent.height, p.extent.depth, paramName);
        if (widthBytes == 0 || p.extent.height == 0 || p.extent.depth == 0)
        {
            return;
        }

        Copy3DBox(in src, srcXBytes, p.srcPos, in dst, dstXBytes, p.dstPos, widthBytes, p.extent, paramName);
    }

    private static void WriteArrayRow(TextureArrayEntry dst, nuint wOffset, nuint row, nuint slice, byte* srcRow, nuint width)
    {
        var dstRow = dst.Data + (slice * dst.SlicePitchBytes) + (row * dst.RowPitchBytes) + wOffset;
        if (!dst.IsSparse || dst.Sparse is null)
        {
            NativeMemory.Copy(srcRow, dstRow, width);
            return;
        }

        var elemSize = dst.ElementSize;
        for (nuint b = 0; b < width; b++)
        {
            var x = (wOffset + b) / elemSize;
            if (dst.Sparse.IsTexelMapped(x, row, slice))
            {
                dstRow[b] = srcRow[b];
            }
        }
    }

    private static void ReadArrayRow(TextureArrayEntry src, nuint wOffset, nuint row, nuint slice, byte* dstRow, nuint width)
    {
        var srcRow = src.Data + (slice * src.SlicePitchBytes) + (row * src.RowPitchBytes) + wOffset;
        if (!src.IsSparse || src.Sparse is null)
        {
            NativeMemory.Copy(srcRow, dstRow, width);
            return;
        }

        var elemSize = src.ElementSize;
        for (nuint b = 0; b < width; b++)
        {
            var x = (wOffset + b) / elemSize;
            dstRow[b] = src.Sparse.IsTexelMapped(x, row, slice) ? srcRow[b] : (byte)0;
        }
    }

    private static void Validate2DArrayBounds(
        TextureArrayEntry arrayEntry,
        nuint wOffset,
        nuint hOffset,
        nuint width,
        nuint height,
        string widthParamName,
        string heightParamName)
    {
        if (wOffset > arrayEntry.RowPitchBytes || width > arrayEntry.RowPitchBytes - wOffset)
        {
            throw new ArgumentException("Copy width exceeds the array row bounds.", widthParamName);
        }

        if (hOffset > arrayEntry.StorageRows || height > arrayEntry.StorageRows - hOffset)
        {
            throw new ArgumentException("Copy height exceeds the array height bounds.", heightParamName);
        }
    }

    private static void Validate2DBounds(
        TextureArrayEntry arrayEntry,
        nuint wOffset,
        nuint hOffset,
        void* buffer,
        nuint pitch,
        nuint width,
        nuint height,
        string widthParamName,
        string heightParamName,
        string pitchParamName,
        string bufferParamName)
    {
        Validate2DArrayBounds(arrayEntry, wOffset, hOffset, width, height, widthParamName, heightParamName);
        if (width != 0 && height != 0)
        {
            if ((nuint)buffer == 0)
            {
                throw new ArgumentException("Host or device buffer pointer cannot be null.", bufferParamName);
            }

            if (width > pitch)
            {
                throw new ArgumentException("Buffer pitch is smaller than the copy width in bytes.", pitchParamName);
            }
        }
    }

    private static CopyEndpoint ResolveEndpoint(cudaArray_t array, cudaPitchedPtr pitchedPtr, string paramName)
    {
        var hasArray = array.Handle != 0;
        var hasPtr = pitchedPtr.ptr is not null;
        if (hasArray == hasPtr)
        {
            throw new ArgumentException("Specify exactly one of array or pitched pointer for each copy endpoint.", paramName);
        }

        if (hasArray)
        {
            var entry = TextureRegistry.GetArray(array.Handle);
            if (!entry.IsParentCopyAllowed)
            {
                throw new ArgumentException("Copy on this multi-planar parent array must be performed through cudaArrayGetPlane.", paramName);
            }

            return new CopyEndpoint(entry, entry.Data, entry.RowPitchBytes, entry.StorageRows, entry.Slices);
        }

        return new CopyEndpoint(null, (byte*)pitchedPtr.ptr, pitchedPtr.pitch, pitchedPtr.ysize, 0);
    }

    private static void Validate3DEndpoint(
        in CopyEndpoint endpoint,
        nuint xBytes,
        nuint y,
        nuint z,
        nuint widthBytes,
        nuint height,
        nuint depth,
        string paramName)
    {
        if (xBytes > endpoint.RowPitchBytes || widthBytes > endpoint.RowPitchBytes - xBytes)
        {
            throw new ArgumentException("Copy width exceeds endpoint row bounds.", paramName);
        }

        if (y > endpoint.SliceRows || height > endpoint.SliceRows - y)
        {
            throw new ArgumentException("Copy height exceeds endpoint slice bounds.", paramName);
        }

        if (endpoint.Array is not null && (z > endpoint.Depth || depth > endpoint.Depth - z))
        {
            throw new ArgumentException("Copy depth exceeds array depth bounds.", paramName);
        }

        _ = MultiplyChecked(endpoint.RowPitchBytes, endpoint.SliceRows, paramName);
    }

    private static void Copy3DBox(
        in CopyEndpoint src,
        nuint srcXBytes,
        cudaPos srcPos,
        in CopyEndpoint dst,
        nuint dstXBytes,
        cudaPos dstPos,
        nuint widthBytes,
        cudaExtent extent,
        string paramName)
    {
        var needsTemp = (src.Array is not null && src.Array.IsSparse)
            || (dst.Array is not null && dst.Array.IsSparse)
            || src.BasePointer == dst.BasePointer;
        if (!needsTemp)
        {
            Copy3DDirect(in src, srcXBytes, srcPos, in dst, dstXBytes, dstPos, widthBytes, extent);
            return;
        }

        Copy3DBuffered(in src, srcXBytes, srcPos, in dst, dstXBytes, dstPos, widthBytes, extent, paramName);
    }

    private static void Copy3DDirect(
        in CopyEndpoint src,
        nuint srcXBytes,
        cudaPos srcPos,
        in CopyEndpoint dst,
        nuint dstXBytes,
        cudaPos dstPos,
        nuint widthBytes,
        cudaExtent extent)
    {
        var srcSliceBytes = src.RowPitchBytes * src.SliceRows;
        var dstSliceBytes = dst.RowPitchBytes * dst.SliceRows;
        for (nuint z = 0; z < extent.depth; z++)
        {
            var srcSlice = src.BasePointer + ((srcPos.z + z) * srcSliceBytes);
            var dstSlice = dst.BasePointer + ((dstPos.z + z) * dstSliceBytes);
            for (nuint y = 0; y < extent.height; y++)
            {
                NativeMemory.Copy(
                    srcSlice + ((srcPos.y + y) * src.RowPitchBytes) + srcXBytes,
                    dstSlice + ((dstPos.y + y) * dst.RowPitchBytes) + dstXBytes,
                    widthBytes);
            }
        }
    }

    private static void Copy3DBuffered(
        in CopyEndpoint src,
        nuint srcXBytes,
        cudaPos srcPos,
        in CopyEndpoint dst,
        nuint dstXBytes,
        cudaPos dstPos,
        nuint widthBytes,
        cudaExtent extent,
        string paramName)
    {
        var sliceBytes = MultiplyChecked(widthBytes, extent.height, paramName);
        var totalBytes = MultiplyChecked(sliceBytes, extent.depth, paramName);
        var boxBuf = (byte*)NativeMemory.Alloc(totalBytes);
        try
        {
            var srcSliceBytes = src.RowPitchBytes * src.SliceRows;
            var dstSliceBytes = dst.RowPitchBytes * dst.SliceRows;
            for (nuint z = 0; z < extent.depth; z++)
            {
                for (nuint y = 0; y < extent.height; y++)
                {
                    var dstBuf = boxBuf + (z * sliceBytes) + (y * widthBytes);
                    if (src.Array is not null)
                    {
                        ReadArrayRow(src.Array, srcXBytes, srcPos.y + y, srcPos.z + z, dstBuf, widthBytes);
                    }
                    else
                    {
                        NativeMemory.Copy(src.BasePointer + ((srcPos.z + z) * srcSliceBytes) + ((srcPos.y + y) * src.RowPitchBytes) + srcXBytes, dstBuf, widthBytes);
                    }
                }
            }

            for (nuint z = 0; z < extent.depth; z++)
            {
                for (nuint y = 0; y < extent.height; y++)
                {
                    var srcBuf = boxBuf + (z * sliceBytes) + (y * widthBytes);
                    if (dst.Array is not null)
                    {
                        WriteArrayRow(dst.Array, dstXBytes, dstPos.y + y, dstPos.z + z, srcBuf, widthBytes);
                    }
                    else
                    {
                        NativeMemory.Copy(srcBuf, dst.BasePointer + ((dstPos.z + z) * dstSliceBytes) + ((dstPos.y + y) * dst.RowPitchBytes) + dstXBytes, widthBytes);
                    }
                }
            }
        }
        finally
        {
            NativeMemory.Free(boxBuf);
        }
    }

    private static nuint MultiplyChecked(nuint left, nuint right, string paramName)
    {
        if (left != 0 && right > nuint.MaxValue / left)
        {
            throw new ArgumentException("Copy dimensions overflow addressable memory.", paramName);
        }

        return left * right;
    }

    private readonly struct CopyEndpoint
    {
        public CopyEndpoint(TextureArrayEntry? array, byte* basePointer, nuint rowPitchBytes, nuint sliceRows, nuint depth)
        {
            Array = array;
            BasePointer = basePointer;
            RowPitchBytes = rowPitchBytes;
            SliceRows = sliceRows;
            Depth = depth;
        }

        public TextureArrayEntry? Array { get; }

        public byte* BasePointer { get; }

        public nuint RowPitchBytes { get; }

        public nuint SliceRows { get; }

        public nuint Depth { get; }
    }
}
