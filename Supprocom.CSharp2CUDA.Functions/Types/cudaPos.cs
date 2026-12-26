using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Three-dimensional offset used by <see cref="CudaCalls.cudaMemcpy3D"/>.</summary>
/// <remarks>
/// <para>Result: exact field layout and names matching CUDA's <c>cudaPos</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaPos</c>.</para>
/// </remarks>
[CudaName("cudaPos")]
[StructLayout(LayoutKind.Sequential)]
public record struct cudaPos
{
    /// <summary>Horizontal offset in elements for arrays or bytes for pitched pointers.</summary>
    public nuint x;

    /// <summary>Vertical row offset.</summary>
    public nuint y;

    /// <summary>Slice or layer offset.</summary>
    public nuint z;
}
