namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Driver API resource types used by <see cref="CUarrayMapInfo.resourceType"/>.</summary>
/// <remarks>
/// <para>Result: exact enum values matching CUDA's <c>CUresourcetype</c>.</para>
/// <para>Source: CUDA Driver API, "Data types used by CUDA Driver", <c>CUresourcetype</c>.</para>
/// </remarks>
[CudaName("CUresourcetype")]
public enum CUresourcetype
{
    /// <summary>CUDA array resource.</summary>
    [CudaName("CU_RESOURCE_TYPE_ARRAY")]
    CU_RESOURCE_TYPE_ARRAY = 0,

    /// <summary>CUDA mipmapped array resource.</summary>
    [CudaName("CU_RESOURCE_TYPE_MIPMAPPED_ARRAY")]
    CU_RESOURCE_TYPE_MIPMAPPED_ARRAY = 1,

    /// <summary>Linear memory resource.</summary>
    [CudaName("CU_RESOURCE_TYPE_LINEAR")]
    CU_RESOURCE_TYPE_LINEAR = 2,

    /// <summary>Pitched 2D memory resource.</summary>
    [CudaName("CU_RESOURCE_TYPE_PITCH2D")]
    CU_RESOURCE_TYPE_PITCH2D = 3,
}
