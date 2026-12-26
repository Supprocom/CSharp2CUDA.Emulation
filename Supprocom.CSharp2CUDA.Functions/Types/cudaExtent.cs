using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Three-dimensional extent used when allocating and copying CUDA arrays.</summary>
/// <remarks>
/// <para>Result: exact field layout and names matching CUDA's <c>cudaExtent</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaExtent</c>.</para>
/// </remarks>
[CudaName("cudaExtent")]
[StructLayout(LayoutKind.Sequential)]
public record struct cudaExtent
{
    /// <summary>Width in elements (or bytes for pointer-only 3D copies).</summary>
    public nuint width;

    /// <summary>Height in rows; zero denotes a one-dimensional array.</summary>
    public nuint height;

    /// <summary>Depth in slices, layers, or cubemap faces; zero denotes a non-3D, non-layered array.</summary>
    public nuint depth;
}
