namespace Supprocom.CSharp2CUDA.Functions;

internal sealed unsafe class TextureArrayEntry : TextureHandleEntry
{
    public TextureArrayEntry(
        byte* data,
        bool ownsMemory,
        cudaChannelFormatDesc desc,
        cudaExtent extent,
        uint flags,
        nuint elementSize,
        int componentCount,
        nuint rowPitchBytes = 0,
        nuint storageRows = 0,
        nuint blockBytes = 0)
    {
        Data = data;
        OwnsMemory = ownsMemory;
        Desc = desc;
        Extent = extent;
        Flags = flags;
        ElementSize = elementSize;
        ComponentCount = componentCount;
        Width = extent.width;
        Height = extent.height == 0 ? 1 : extent.height;
        Slices = extent.depth == 0 ? 1 : extent.depth;
        BlockBytes = blockBytes;
        IsBlockCompressed = TextureValidation.IsBlockCompressed(desc.f);
        IsMultiPlanar = TextureValidation.IsMultiPlanar(desc.f);
        IsParentCopyAllowed = !IsMultiPlanar || TextureValidation.IsParentCopyAllowed(desc.f);
        RowPitchBytes = rowPitchBytes != 0 ? rowPitchBytes : Width * elementSize;
        StorageRows = storageRows != 0 ? storageRows : Height;
        SlicePitchBytes = RowPitchBytes * StorageRows;
        IsLayered = (flags & CudaCalls.cudaArrayLayered) != 0;
        IsCubemap = (flags & CudaCalls.cudaArrayCubemap) != 0;
        IsSparse = (flags & CudaCalls.cudaArraySparse) != 0;
        Is1D = extent.height == 0;
        Is1DOnly = extent.height == 0 && !IsLayered && !IsCubemap;
        Is2D = extent.height > 0 && extent.depth == 0 && !IsLayered && !IsCubemap;
        Is3D = extent.height > 0 && extent.depth > 0 && !IsLayered && !IsCubemap;
        Is1DLayered = extent.height == 0 && IsLayered && !IsCubemap;
        Is2DLayered = extent.height > 0 && IsLayered && !IsCubemap;
        IsCubemapOnly = IsCubemap && !IsLayered;
        IsCubemapLayered = IsCubemap && IsLayered;
    }

    public byte* Data { get; }

    public bool OwnsMemory { get; }

    public cudaChannelFormatDesc Desc { get; }

    public cudaExtent Extent { get; }

    public uint Flags { get; }

    public nuint ElementSize { get; }

    public int ComponentCount { get; }

    public nuint Width { get; }

    public nuint Height { get; }

    public nuint Slices { get; }

    public nuint BlockBytes { get; }

    public nuint RowPitchBytes { get; }

    public nuint StorageRows { get; }

    public nuint SlicePitchBytes { get; }

    public bool IsBlockCompressed { get; }

    public bool IsMultiPlanar { get; }

    public bool IsParentCopyAllowed { get; }

    public bool IsLayered { get; }

    public bool IsCubemap { get; }

    public bool IsSparse { get; }

    public bool Is1D { get; }

    public bool Is1DOnly { get; }

    public bool Is2D { get; }

    public bool Is3D { get; }

    public bool Is1DLayered { get; }

    public bool Is2DLayered { get; }

    public bool IsCubemapOnly { get; }

    public bool IsCubemapLayered { get; }

    public cudaArray_t[] Planes { get; set; } = [];

    public SparseResidency? Sparse { get; set; }

    public cudaArraySparseProperties SparseProperties { get; set; }

    /// <summary>Returns whether texel (x, y) in slice/layer/face <paramref name="slice"/> is currently mapped.</summary>
    public bool IsTexelMapped(int x, int y, int slice) =>
        Sparse is null
        || (x >= 0 && y >= 0 && slice >= 0 && Sparse.IsTexelMapped((nuint)x, (nuint)y, (nuint)slice));

    /// <summary>Returns whether every element covered by [xBytes, xBytes + sizeBytes) at (y, slice) is currently mapped.</summary>
    public bool IsByteRangeMapped(nuint xBytes, nuint sizeBytes, nuint y, nuint slice) =>
        Sparse is null || Sparse.IsByteRangeMapped(xBytes, sizeBytes, y, slice);
}
