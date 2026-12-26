namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Resource backing types for <see cref="cudaResourceDesc"/>.</summary>
/// <remarks>
/// <para>Result: exact enum values.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceType</c>.</para>
/// </remarks>
[CudaName("cudaResourceType")]
public enum cudaResourceType
{
    /// <summary>CUDA array resource.</summary>
    [CudaName("cudaResourceTypeArray")]
    cudaResourceTypeArray = 0,

    /// <summary>CUDA mipmapped array resource.</summary>
    [CudaName("cudaResourceTypeMipmappedArray")]
    cudaResourceTypeMipmappedArray = 1,

    /// <summary>Linear device-memory buffer resource.</summary>
    [CudaName("cudaResourceTypeLinear")]
    cudaResourceTypeLinear = 2,

    /// <summary>Pitched 2D memory resource.</summary>
    [CudaName("cudaResourceTypePitch2D")]
    cudaResourceTypePitch2D = 3,
}
