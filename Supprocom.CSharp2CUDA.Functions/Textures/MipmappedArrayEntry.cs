namespace Supprocom.CSharp2CUDA.Functions;

internal sealed unsafe class MipmappedArrayEntry : TextureHandleEntry
{
    public MipmappedArrayEntry(
        byte* data,
        cudaChannelFormatDesc desc,
        cudaExtent extent,
        uint flags,
        nuint elementSize,
        int componentCount,
        TextureArrayEntry[] levelEntries,
        cudaArray_t[] levels,
        cudaArraySparseProperties sparseProperties = default)
    {
        Data = data;
        Desc = desc;
        Extent = extent;
        Flags = flags;
        ElementSize = elementSize;
        ComponentCount = componentCount;
        LevelEntries = levelEntries;
        Levels = levels;
        IsSparse = (flags & CudaCalls.cudaArraySparse) != 0;
        SparseProperties = sparseProperties;
    }

    public byte* Data { get; }

    public cudaChannelFormatDesc Desc { get; }

    public cudaExtent Extent { get; }

    public uint Flags { get; }

    public nuint ElementSize { get; }

    public int ComponentCount { get; }

    public TextureArrayEntry[] LevelEntries { get; }

    public cudaArray_t[] Levels { get; }

    public uint LevelCount => (uint)Levels.Length;

    public bool IsSparse { get; }

    public cudaArraySparseProperties SparseProperties { get; }
}
