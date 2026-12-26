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
        string widthParamName,
        string heightParamName,
        string pitchParamName,
        string srcParamName,
        string kindParamName)
    {
        TextureValidation.ValidateMemcpyKind(kind, kindParamName);
        var arrayEntry = TextureRegistry.GetArray(dst.Handle);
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
            var dstRow = arrayEntry.Data + ((hOffset + row) * arrayEntry.RowPitchBytes) + wOffset;
            var srcRow = (byte*)src + (row * spitch);
            NativeMemory.Copy(srcRow, dstRow, width);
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
        string widthParamName,
        string heightParamName,
        string pitchParamName,
        string dstParamName,
        string kindParamName)
    {
        TextureValidation.ValidateMemcpyKind(kind, kindParamName);
        var arrayEntry = TextureRegistry.GetArray(src.Handle);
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
            var srcRow = arrayEntry.Data + ((hOffset + row) * arrayEntry.RowPitchBytes) + wOffset;
            var dstRow = (byte*)dst + (row * dpitch);
            NativeMemory.Copy(srcRow, dstRow, width);
        }
    }

    public static void Copy3D(in cudaMemcpy3DParms p, string paramName)
    {
        TextureValidation.ValidateMemcpyKind(p.kind, paramName);
        var src = ResolveEndpoint(p.srcArray, p.srcPtr, paramName);
        var dst = ResolveEndpoint(p.dstArray, p.dstPtr, paramName);
        var hasArray = src.Array is not null || dst.Array is not null;
        if (src.Array is not null && dst.Array is not null && src.Array.ElementSize != dst.Array.ElementSize)
        {
            throw new ArgumentException("Source and destination arrays must have the same element size.", paramName);
        }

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

        Copy3DBox(in src, srcXBytes, p.srcPos, in dst, dstXBytes, p.dstPos, widthBytes, p.extent);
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
        if (wOffset > arrayEntry.RowPitchBytes || width > arrayEntry.RowPitchBytes - wOffset)
        {
            throw new ArgumentException("Copy width exceeds the array row bounds.", widthParamName);
        }

        if (hOffset > arrayEntry.Height || height > arrayEntry.Height - hOffset)
        {
            throw new ArgumentException("Copy height exceeds the array height bounds.", heightParamName);
        }

        if (width != 0 && height != 0)
        {
            if (buffer is null)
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
            return new CopyEndpoint(entry, entry.Data, entry.RowPitchBytes, entry.Height, entry.Slices);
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
                var srcRow = srcSlice + ((srcPos.y + y) * src.RowPitchBytes) + srcXBytes;
                var dstRow = dstSlice + ((dstPos.y + y) * dst.RowPitchBytes) + dstXBytes;
                NativeMemory.Copy(srcRow, dstRow, widthBytes);
            }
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
