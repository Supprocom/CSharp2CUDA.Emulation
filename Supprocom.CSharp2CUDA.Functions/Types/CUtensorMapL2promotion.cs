namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA Driver API <c>CUtensorMapL2promotion</c> L2 fetch promotion granularities for TMA descriptors.</summary>
/// <remarks>
/// <para>Result: exact enum member set matching CUDA Driver API.</para>
/// <para>Source: CUDA Driver API, Tensor Map Object Management, <c>CUtensorMapL2promotion_enum</c>.</para>
/// </remarks>
[CudaName("CUtensorMapL2promotion")]
public enum CUtensorMapL2promotion
{
    /// <summary>No L2 cache promotion.</summary>
    [CudaName("CU_TENSOR_MAP_L2_PROMOTION_NONE")]
    CU_TENSOR_MAP_L2_PROMOTION_NONE = 0,

    /// <summary>Promote L2 requests to 64 bytes.</summary>
    [CudaName("CU_TENSOR_MAP_L2_PROMOTION_L2_64B")]
    CU_TENSOR_MAP_L2_PROMOTION_L2_64B = 1,

    /// <summary>Promote L2 requests to 128 bytes.</summary>
    [CudaName("CU_TENSOR_MAP_L2_PROMOTION_L2_128B")]
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2,

    /// <summary>Promote L2 requests to 256 bytes.</summary>
    [CudaName("CU_TENSOR_MAP_L2_PROMOTION_L2_256B")]
    CU_TENSOR_MAP_L2_PROMOTION_L2_256B = 3,
}
