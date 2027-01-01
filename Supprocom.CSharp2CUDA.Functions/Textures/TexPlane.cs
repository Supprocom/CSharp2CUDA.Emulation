namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>What a texture object reads at one mipmap level: a buffer, or an array as the resource view shows it.</summary>
internal sealed unsafe class TexPlane
{
    private readonly byte* _data;
    private readonly nuint _slicePitchBytes;
    private readonly nuint _elementSize;
    private readonly int _firstSlice;
    private readonly int _texelsPerElement = 1;

    /// <summary>A linear or pitched buffer.</summary>
    public TexPlane(
        byte* data, nuint width, nuint height, nuint rowPitchBytes, nuint elementSize, int componentCount, cudaChannelFormatDesc channelDesc)
    {
        _data = data;
        Width = width;
        Height = height;
        Slices = 1;
        RowPitchBytes = rowPitchBytes;
        _elementSize = elementSize;
        ComponentCount = componentCount;
        ChannelDesc = channelDesc;
    }

    /// <summary>A whole array.</summary>
    public TexPlane(TextureArrayEntry array)
        : this(array, array.Desc, array.ElementSize, array.ComponentCount, texelsPerElement: 1, firstSlice: 0, array.Slices)
    {
    }

    /// <summary>
    /// <paramref name="slices"/> slices of an array, read in another format. <paramref name="texelsPerElement"/> is 4 per
    /// axis where that format takes an element for a compressed block.
    /// </summary>
    public TexPlane(
        TextureArrayEntry array,
        cudaChannelFormatDesc channelDesc,
        nuint elementSize,
        int componentCount,
        int texelsPerElement,
        uint firstSlice,
        nuint slices)
        : this(
            array.Data + (firstSlice * array.SlicePitchBytes),
            array.Width * (nuint)texelsPerElement,
            array.Height * (nuint)texelsPerElement,
            array.RowPitchBytes,
            elementSize,
            componentCount,
            channelDesc)
    {
        Array = array;
        Slices = slices;
        _slicePitchBytes = array.SlicePitchBytes;
        _texelsPerElement = texelsPerElement;
        _firstSlice = (int)firstSlice;
    }

    /// <summary>The array behind it; null for a buffer.</summary>
    public TextureArrayEntry? Array { get; }

    public nuint Width { get; }

    public nuint Height { get; }

    public nuint Slices { get; }

    public nuint RowPitchBytes { get; }

    public int ComponentCount { get; }

    public cudaChannelFormatDesc ChannelDesc { get; }

    /// <summary>False only for a texel of a sparse array whose tile isn't mapped.</summary>
    public bool IsMapped(int x, int y, int z) =>
        Array?.Sparse is null || Array.IsTexelMapped(x / _texelsPerElement, y / _texelsPerElement, _firstSlice + z);

    public byte* SliceAddress(int z) => _data + ((nuint)z * _slicePitchBytes);

    public byte* TexelAddress(int x, int y, int z) =>
        SliceAddress(z) + ((nuint)y * RowPitchBytes) + ((nuint)x * _elementSize);
}
