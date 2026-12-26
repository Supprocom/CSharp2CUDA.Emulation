namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Sparse subresource kinds used by <see cref="CUarrayMapInfo.subresourceType"/>.</summary>
/// <remarks>
/// <para>Result: exact enum values matching CUDA's <c>CUarraySparseSubresourceType</c>.</para>
/// <para>Source: CUDA Driver API, "Data types used by CUDA Driver", <c>CUarraySparseSubresourceType</c>.</para>
/// </remarks>
[CudaName("CUarraySparseSubresourceType")]
public enum CUarraySparseSubresourceType
{
    /// <summary>Individual sparse mipmap or array level.</summary>
    [CudaName("CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL")]
    CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL = 0,

    /// <summary>Combined mip-tail region.</summary>
    [CudaName("CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_MIPTAIL")]
    CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_MIPTAIL = 1,
}
