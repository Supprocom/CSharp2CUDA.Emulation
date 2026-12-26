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
        int componentCount)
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
        RowPitchBytes = Width * elementSize;
        SlicePitchBytes = RowPitchBytes * Height;
        IsLayered = (flags & CudaCalls.cudaArrayLayered) != 0;
        IsCubemap = (flags & CudaCalls.cudaArrayCubemap) != 0;
        Is1D = extent.height == 0;
        Is3D = extent.height > 0 && extent.depth > 0 && !IsLayered && !IsCubemap;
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

    public nuint RowPitchBytes { get; }

    public nuint SlicePitchBytes { get; }

    public bool IsLayered { get; }

    public bool IsCubemap { get; }

    public bool Is1D { get; }

    public bool Is3D { get; }
}
