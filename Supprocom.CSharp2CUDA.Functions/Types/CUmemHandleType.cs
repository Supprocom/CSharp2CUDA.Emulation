namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Memory handle types used by <see cref="CUarrayMapInfo.memHandleType"/>.</summary>
/// <remarks>
/// <para>Result: exact enum value matching CUDA's <c>CUmemHandleType</c>.</para>
/// <para>Source: CUDA Driver API, "Data types used by CUDA Driver", <c>CUmemHandleType</c>.</para>
/// </remarks>
[CudaName("CUmemHandleType")]
public enum CUmemHandleType
{
    /// <summary>Generic allocation handle.</summary>
    [CudaName("CU_MEM_HANDLE_TYPE_GENERIC")]
    CU_MEM_HANDLE_TYPE_GENERIC = 0,
}
