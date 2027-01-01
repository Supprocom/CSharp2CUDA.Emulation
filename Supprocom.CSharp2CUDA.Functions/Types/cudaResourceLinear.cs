using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Linear memory arm of <see cref="cudaResourceDesc.res"/>.</summary>
/// <remarks>
/// <para>Result: exact field names matching CUDA's <c>cudaResourceDesc::res.linear</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceDesc</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public unsafe struct cudaResourceLinear
{
    /// <summary>Pointer to linear device memory.</summary>
    public void* devPtr;

    /// <summary>Channel format description of each element.</summary>
    public cudaChannelFormatDesc desc;

    /// <summary>Size of the linear memory buffer in bytes.</summary>
    public nuint sizeInBytes;
}
