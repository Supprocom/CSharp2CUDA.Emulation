namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA Driver API <c>CUtensorMapFloatOOBfill</c> out-of-bounds fill behavior for floating-point TMA reads.</summary>
/// <remarks>
/// <para>Result: exact enum member set matching CUDA Driver API.</para>
/// <para>Source: CUDA Driver API, Tensor Map Object Management, <c>CUtensorMapFloatOOBfill_enum</c>.</para>
/// </remarks>
[CudaName("CUtensorMapFloatOOBfill")]
public enum CUtensorMapFloatOOBfill
{
    /// <summary>Fill out-of-bounds elements with zero.</summary>
    [CudaName("CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE")]
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0,

    /// <summary>Fill out-of-bounds floating-point elements with quiet NaN requesting zero FMA contribution.</summary>
    [CudaName("CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA")]
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA = 1,
}
