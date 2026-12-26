namespace Supprocom.CSharp2CUDA.Functions;

internal sealed class SurfaceObjectEntry : TextureHandleEntry
{
    public SurfaceObjectEntry(cudaResourceDesc resourceDesc, TextureArrayEntry arrayEntry)
    {
        ResourceDesc = resourceDesc;
        ArrayEntry = arrayEntry;
    }

    public cudaResourceDesc ResourceDesc { get; }

    public TextureArrayEntry ArrayEntry { get; }
}
