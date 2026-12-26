using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Sparse tile and mip-tail properties returned for a sparse CUDA array or mipmapped array.</summary>
/// <remarks>
/// <para>Result: exact field names matching CUDA's <c>cudaArraySparseProperties</c>; tile shapes follow Vulkan 1.4 standard 64 KiB sparse block shapes.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaArraySparseProperties</c>; Khronos Vulkan 1.4 Specification, "Standard Sparse Image Block Shapes".</para>
/// </remarks>
[CudaName("cudaArraySparseProperties")]
[StructLayout(LayoutKind.Sequential)]
public record struct cudaArraySparseProperties
{
    /// <summary>Tile dimensions in elements.</summary>
    public cudaArraySparseTileExtent tileExtent;

    /// <summary>First mipmap level belonging to the mip tail (equals level count when no mip tail exists).</summary>
    public uint miptailFirstLevel;

    /// <summary>Size in bytes of the mip tail rounded up to 65536 bytes.</summary>
    public ulong miptailSize;

    /// <summary>Sparse property flags (for example <see cref="CudaCalls.cudaArraySparsePropertiesSingleMipTail"/>).</summary>
    public uint flags;
}
