namespace Supprocom.CSharp2CUDA.Functions;

internal sealed class TextureObjectEntry : TextureHandleEntry
{
    public TextureObjectEntry(
        cudaResourceDesc resourceDesc,
        cudaTextureDesc textureDesc,
        cudaChannelFormatDesc channelDesc,
        TextureArrayEntry? arrayEntry,
        MipmappedArrayEntry? mipmappedEntry,
        nuint elementSize,
        int componentCount,
        bool hasResourceViewDesc = false,
        cudaResourceViewDesc resourceViewDesc = default,
        bool isBlockCompressedView = false)
    {
        ResourceDesc = resourceDesc;
        TextureDesc = textureDesc;
        ChannelDesc = channelDesc;
        ArrayEntry = arrayEntry;
        MipmappedEntry = mipmappedEntry;
        ElementSize = elementSize;
        ComponentCount = componentCount;
        HasResourceViewDesc = hasResourceViewDesc;
        ResourceViewDesc = resourceViewDesc;
        IsBlockCompressedView = isBlockCompressedView;
        FirstMipmapLevel = hasResourceViewDesc ? resourceViewDesc.firstMipmapLevel : 0u;
        LastMipmapLevel = hasResourceViewDesc
            ? resourceViewDesc.lastMipmapLevel
            : mipmappedEntry is not null ? mipmappedEntry.LevelCount - 1 : 0u;
        FirstLayer = hasResourceViewDesc ? resourceViewDesc.firstLayer : 0u;
        if (hasResourceViewDesc)
        {
            LastLayer = resourceViewDesc.lastLayer;
            ViewWidth = resourceViewDesc.width;
            ViewHeight = resourceViewDesc.height;
            ViewDepth = resourceViewDesc.depth;
        }
        else if (mipmappedEntry is not null)
        {
            LastLayer = mipmappedEntry.Extent.depth == 0 ? 0u : (uint)mipmappedEntry.Extent.depth - 1;
            ViewWidth = mipmappedEntry.Extent.width;
            ViewHeight = mipmappedEntry.Extent.height;
            ViewDepth = mipmappedEntry.Extent.depth;
        }
        else if (arrayEntry is not null)
        {
            LastLayer = arrayEntry.Extent.depth == 0 ? 0u : (uint)arrayEntry.Extent.depth - 1;
            ViewWidth = arrayEntry.Extent.width;
            ViewHeight = arrayEntry.Extent.height;
            ViewDepth = arrayEntry.Extent.depth;
        }
    }

    public cudaResourceDesc ResourceDesc { get; }

    public cudaTextureDesc TextureDesc { get; }

    public cudaChannelFormatDesc ChannelDesc { get; }

    public TextureArrayEntry? ArrayEntry { get; }

    public MipmappedArrayEntry? MipmappedEntry { get; }

    public nuint ElementSize { get; }

    public int ComponentCount { get; }

    public bool HasResourceViewDesc { get; }

    public cudaResourceViewDesc ResourceViewDesc { get; }

    public bool IsBlockCompressedView { get; }

    public uint FirstMipmapLevel { get; }

    public uint LastMipmapLevel { get; }

    public uint FirstLayer { get; }

    public uint LastLayer { get; }

    public nuint ViewWidth { get; }

    public nuint ViewHeight { get; }

    public nuint ViewDepth { get; }
}
