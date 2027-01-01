namespace Supprocom.CSharp2CUDA.Functions;

internal sealed class TextureObjectEntry(cudaResourceDesc resourceDesc, cudaTextureDesc textureDesc, TexPlane[] levels) : TextureHandleEntry
{
    public cudaResourceDesc ResourceDesc { get; } = resourceDesc;

    public cudaTextureDesc TextureDesc { get; } = textureDesc;

    /// <summary>The mipmap levels from the view's level zero on; one for a resource without mipmaps.</summary>
    public TexPlane[] Levels { get; } = levels;

    public cudaChannelFormatDesc ChannelDesc => Levels[0].ChannelDesc;

    public int ComponentCount => Levels[0].ComponentCount;
}
