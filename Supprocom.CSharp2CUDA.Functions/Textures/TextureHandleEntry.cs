namespace Supprocom.CSharp2CUDA.Functions;

internal abstract class TextureHandleEntry
{
    public ulong Handle { get; internal set; }

    internal int Disposed;
}
