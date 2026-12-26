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
        int componentCount)
    {
        ResourceDesc = resourceDesc;
        TextureDesc = textureDesc;
        ChannelDesc = channelDesc;
        ArrayEntry = arrayEntry;
        MipmappedEntry = mipmappedEntry;
        ElementSize = elementSize;
        ComponentCount = componentCount;
    }

    public cudaResourceDesc ResourceDesc { get; }

    public cudaTextureDesc TextureDesc { get; }

    public cudaChannelFormatDesc ChannelDesc { get; }

    public TextureArrayEntry? ArrayEntry { get; }

    public MipmappedArrayEntry? MipmappedEntry { get; }

    public nuint ElementSize { get; }

    public int ComponentCount { get; }
}
