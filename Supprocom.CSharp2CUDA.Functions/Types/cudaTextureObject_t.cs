using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Opaque 64-bit device handle for a CUDA texture object. <see langword="default"/> represents no object.</summary>
/// <remarks>
/// <para>Result: exact 8-byte value type compared by handle value.</para>
/// <para>Source: CUDA Runtime API, "Texture Object Management", <c>cudaTextureObject_t</c>.</para>
/// </remarks>
[CudaName("cudaTextureObject_t")]
[StructLayout(LayoutKind.Sequential)]
public readonly record struct cudaTextureObject_t
{
    private readonly ulong _handle;

    internal cudaTextureObject_t(ulong handle) => _handle = handle;

    internal ulong Handle => _handle;
}
