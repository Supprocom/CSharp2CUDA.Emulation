namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Addressing modes for out-of-range texture coordinates.</summary>
/// <remarks>
/// <para>Result: exact enum values.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaTextureAddressMode</c>.</para>
/// </remarks>
[CudaName("cudaTextureAddressMode")]
public enum cudaTextureAddressMode
{
    /// <summary>Wrap coordinates periodically.</summary>
    [CudaName("cudaAddressModeWrap")]
    cudaAddressModeWrap = 0,

    /// <summary>Clamp coordinates to the nearest edge.</summary>
    [CudaName("cudaAddressModeClamp")]
    cudaAddressModeClamp = 1,

    /// <summary>Mirror coordinates at boundaries.</summary>
    [CudaName("cudaAddressModeMirror")]
    cudaAddressModeMirror = 2,

    /// <summary>Use the border color outside the valid range.</summary>
    [CudaName("cudaAddressModeBorder")]
    cudaAddressModeBorder = 3,
}
