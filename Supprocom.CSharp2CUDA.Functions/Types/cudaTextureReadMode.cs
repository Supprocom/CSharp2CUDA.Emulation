namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Texture read conversion modes.</summary>
/// <remarks>
/// <para>Result: exact enum values.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaTextureReadMode</c>.</para>
/// </remarks>
[CudaName("cudaTextureReadMode")]
public enum cudaTextureReadMode
{
    /// <summary>Return values in the underlying element type.</summary>
    [CudaName("cudaReadModeElementType")]
    cudaReadModeElementType = 0,

    /// <summary>Convert 8- and 16-bit integer elements to normalized floating-point values.</summary>
    [CudaName("cudaReadModeNormalizedFloat")]
    cudaReadModeNormalizedFloat = 1,
}
