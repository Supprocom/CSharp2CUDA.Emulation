namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Shared memory and L1 cache preference modes returned by <see cref="CudaCalls.cudaDeviceGetCacheConfig"/>.</summary>
/// <remarks>
/// <para>Result: exact numeric values for the subset defined by CUDA's <c>cudaFuncCache</c>.</para>
/// <para>Source: CUDA Runtime API 13.5, "Data types used by CUDA Runtime", <c>cudaFuncCache</c>.</para>
/// </remarks>
[CudaName("cudaFuncCache")]
public enum cudaFuncCache
{
    /// <summary>No preference for shared memory or L1 cache.</summary>
    [CudaName("cudaFuncCachePreferNone")]
    cudaFuncCachePreferNone = 0,
}
