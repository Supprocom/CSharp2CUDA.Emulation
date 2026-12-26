namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Channel format kinds supported by CUDA array and texture channel descriptors.</summary>
/// <remarks>
/// <para>Result: exact enum values matching CUDA's <c>cudaChannelFormatKind</c> for kinds 0 to 3 and 5 to 16.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaChannelFormatKind</c>.</para>
/// </remarks>
[CudaName("cudaChannelFormatKind")]
public enum cudaChannelFormatKind
{
    /// <summary>Signed integer channel format.</summary>
    [CudaName("cudaChannelFormatKindSigned")]
    cudaChannelFormatKindSigned = 0,

    /// <summary>Unsigned integer channel format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned")]
    cudaChannelFormatKindUnsigned = 1,

    /// <summary>Floating-point channel format.</summary>
    [CudaName("cudaChannelFormatKindFloat")]
    cudaChannelFormatKindFloat = 2,

    /// <summary>No channel format.</summary>
    [CudaName("cudaChannelFormatKindNone")]
    cudaChannelFormatKindNone = 3,

    /// <summary>Single 8-bit unsigned normalized channel.</summary>
    [CudaName("cudaChannelFormatKindUnsignedNormalized8X1")]
    cudaChannelFormatKindUnsignedNormalized8X1 = 5,

    /// <summary>Two 8-bit unsigned normalized channels.</summary>
    [CudaName("cudaChannelFormatKindUnsignedNormalized8X2")]
    cudaChannelFormatKindUnsignedNormalized8X2 = 6,

    /// <summary>Four 8-bit unsigned normalized channels.</summary>
    [CudaName("cudaChannelFormatKindUnsignedNormalized8X4")]
    cudaChannelFormatKindUnsignedNormalized8X4 = 7,

    /// <summary>Single 16-bit unsigned normalized channel.</summary>
    [CudaName("cudaChannelFormatKindUnsignedNormalized16X1")]
    cudaChannelFormatKindUnsignedNormalized16X1 = 8,

    /// <summary>Two 16-bit unsigned normalized channels.</summary>
    [CudaName("cudaChannelFormatKindUnsignedNormalized16X2")]
    cudaChannelFormatKindUnsignedNormalized16X2 = 9,

    /// <summary>Four 16-bit unsigned normalized channels.</summary>
    [CudaName("cudaChannelFormatKindUnsignedNormalized16X4")]
    cudaChannelFormatKindUnsignedNormalized16X4 = 10,

    /// <summary>Single 8-bit signed normalized channel.</summary>
    [CudaName("cudaChannelFormatKindSignedNormalized8X1")]
    cudaChannelFormatKindSignedNormalized8X1 = 11,

    /// <summary>Two 8-bit signed normalized channels.</summary>
    [CudaName("cudaChannelFormatKindSignedNormalized8X2")]
    cudaChannelFormatKindSignedNormalized8X2 = 12,

    /// <summary>Four 8-bit signed normalized channels.</summary>
    [CudaName("cudaChannelFormatKindSignedNormalized8X4")]
    cudaChannelFormatKindSignedNormalized8X4 = 13,

    /// <summary>Single 16-bit signed normalized channel.</summary>
    [CudaName("cudaChannelFormatKindSignedNormalized16X1")]
    cudaChannelFormatKindSignedNormalized16X1 = 14,

    /// <summary>Two 16-bit signed normalized channels.</summary>
    [CudaName("cudaChannelFormatKindSignedNormalized16X2")]
    cudaChannelFormatKindSignedNormalized16X2 = 15,

    /// <summary>Four 16-bit signed normalized channels.</summary>
    [CudaName("cudaChannelFormatKindSignedNormalized16X4")]
    cudaChannelFormatKindSignedNormalized16X4 = 16,
}
