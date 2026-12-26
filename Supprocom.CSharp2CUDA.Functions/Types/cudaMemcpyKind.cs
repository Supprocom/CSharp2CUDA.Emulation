namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Direction kinds for CUDA memory copy calls.</summary>
/// <remarks>
/// <para>Result: exact enum values.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaMemcpyKind</c>.</para>
/// </remarks>
[CudaName("cudaMemcpyKind")]
public enum cudaMemcpyKind
{
    /// <summary>Host-to-host transfer.</summary>
    [CudaName("cudaMemcpyHostToHost")]
    cudaMemcpyHostToHost = 0,

    /// <summary>Host-to-device transfer.</summary>
    [CudaName("cudaMemcpyHostToDevice")]
    cudaMemcpyHostToDevice = 1,

    /// <summary>Device-to-host transfer.</summary>
    [CudaName("cudaMemcpyDeviceToHost")]
    cudaMemcpyDeviceToHost = 2,

    /// <summary>Device-to-device transfer.</summary>
    [CudaName("cudaMemcpyDeviceToDevice")]
    cudaMemcpyDeviceToDevice = 3,

    /// <summary>Infer direction from the memory pointers.</summary>
    [CudaName("cudaMemcpyDefault")]
    cudaMemcpyDefault = 4,
}
