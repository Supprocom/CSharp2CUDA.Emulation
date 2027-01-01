using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Mipmapped array arm of <see cref="cudaResourceDesc.res"/>.</summary>
/// <remarks>
/// <para>Result: exact field name matching CUDA's <c>cudaResourceDesc::res.mipmap</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceDesc</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public struct cudaResourceMipmap
{
    /// <summary>The CUDA mipmapped array handle.</summary>
    public cudaMipmappedArray_t mipmap;
}
