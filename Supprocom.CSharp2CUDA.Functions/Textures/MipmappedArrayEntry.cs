namespace Supprocom.CSharp2CUDA.Functions;

internal sealed unsafe class MipmappedArrayEntry(
    byte* data,
    bool isSparse,
    TextureArrayEntry[] levelEntries,
    cudaArray_t[] levels,
    cudaArraySparseProperties sparseProperties) : TextureHandleEntry
{
    public byte* Data { get; } = data;

    public TextureArrayEntry[] LevelEntries { get; } = levelEntries;

    public cudaArray_t[] Levels { get; } = levels;

    public uint LevelCount => (uint)Levels.Length;

    public bool IsSparse { get; } = isSparse;

    public cudaArraySparseProperties SparseProperties { get; } = sparseProperties;
}
