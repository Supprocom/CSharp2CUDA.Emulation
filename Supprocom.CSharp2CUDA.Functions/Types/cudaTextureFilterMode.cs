namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Texture filtering modes.</summary>
/// <remarks>
/// <para>Result: exact enum values.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaTextureFilterMode</c>.</para>
/// </remarks>
[CudaName("cudaTextureFilterMode")]
public enum cudaTextureFilterMode
{
    /// <summary>Nearest-texel point filtering.</summary>
    [CudaName("cudaFilterModePoint")]
    cudaFilterModePoint = 0,

    /// <summary>Linear interpolation filtering.</summary>
    [CudaName("cudaFilterModeLinear")]
    cudaFilterModeLinear = 1,
}
