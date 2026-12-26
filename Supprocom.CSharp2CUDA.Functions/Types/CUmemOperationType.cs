namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Memory mapping operation types used by <see cref="CUarrayMapInfo.memOperationType"/>.</summary>
/// <remarks>
/// <para>Result: exact enum values matching CUDA's <c>CUmemOperationType</c> (1 = map, 2 = unmap; CUDA defines no zero enumerator).</para>
/// <para>Source: CUDA Driver API, "Data types used by CUDA Driver", <c>CUmemOperationType</c>.</para>
/// </remarks>
[CudaName("CUmemOperationType")]
public enum CUmemOperationType
{
    /// <summary>Map backing memory to a sparse subresource region.</summary>
    [CudaName("CU_MEM_OPERATION_TYPE_MAP")]
    CU_MEM_OPERATION_TYPE_MAP = 1,

    /// <summary>Unmap backing memory from a sparse subresource region.</summary>
    [CudaName("CU_MEM_OPERATION_TYPE_UNMAP")]
    CU_MEM_OPERATION_TYPE_UNMAP = 2,
}
