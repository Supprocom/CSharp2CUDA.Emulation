namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Channel format kinds supported by CUDA array and texture channel descriptors.</summary>
/// <remarks>
/// <para>Result: exact enum values matching CUDA's <c>cudaChannelFormatKind</c> for kinds 0 to 45.</para>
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

    /// <summary>NV12 8-bit 4:2:0 semi-planar YUV format.</summary>
    [CudaName("cudaChannelFormatKindNV12")]
    cudaChannelFormatKindNV12 = 4,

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

    /// <summary>Unsigned block-compressed BC1 format.</summary>
    [CudaName("cudaChannelFormatKindUnsignedBlockCompressed1")]
    cudaChannelFormatKindUnsignedBlockCompressed1 = 17,

    /// <summary>Unsigned block-compressed BC1 sRGB format.</summary>
    [CudaName("cudaChannelFormatKindUnsignedBlockCompressed1SRGB")]
    cudaChannelFormatKindUnsignedBlockCompressed1SRGB = 18,

    /// <summary>Unsigned block-compressed BC2 format.</summary>
    [CudaName("cudaChannelFormatKindUnsignedBlockCompressed2")]
    cudaChannelFormatKindUnsignedBlockCompressed2 = 19,

    /// <summary>Unsigned block-compressed BC2 sRGB format.</summary>
    [CudaName("cudaChannelFormatKindUnsignedBlockCompressed2SRGB")]
    cudaChannelFormatKindUnsignedBlockCompressed2SRGB = 20,

    /// <summary>Unsigned block-compressed BC3 format.</summary>
    [CudaName("cudaChannelFormatKindUnsignedBlockCompressed3")]
    cudaChannelFormatKindUnsignedBlockCompressed3 = 21,

    /// <summary>Unsigned block-compressed BC3 sRGB format.</summary>
    [CudaName("cudaChannelFormatKindUnsignedBlockCompressed3SRGB")]
    cudaChannelFormatKindUnsignedBlockCompressed3SRGB = 22,

    /// <summary>Unsigned block-compressed BC4 format.</summary>
    [CudaName("cudaChannelFormatKindUnsignedBlockCompressed4")]
    cudaChannelFormatKindUnsignedBlockCompressed4 = 23,

    /// <summary>Signed block-compressed BC4 format.</summary>
    [CudaName("cudaChannelFormatKindSignedBlockCompressed4")]
    cudaChannelFormatKindSignedBlockCompressed4 = 24,

    /// <summary>Unsigned block-compressed BC5 format.</summary>
    [CudaName("cudaChannelFormatKindUnsignedBlockCompressed5")]
    cudaChannelFormatKindUnsignedBlockCompressed5 = 25,

    /// <summary>Signed block-compressed BC5 format.</summary>
    [CudaName("cudaChannelFormatKindSignedBlockCompressed5")]
    cudaChannelFormatKindSignedBlockCompressed5 = 26,

    /// <summary>Unsigned block-compressed BC6H format.</summary>
    [CudaName("cudaChannelFormatKindUnsignedBlockCompressed6H")]
    cudaChannelFormatKindUnsignedBlockCompressed6H = 27,

    /// <summary>Signed block-compressed BC6H format.</summary>
    [CudaName("cudaChannelFormatKindSignedBlockCompressed6H")]
    cudaChannelFormatKindSignedBlockCompressed6H = 28,

    /// <summary>Unsigned block-compressed BC7 format.</summary>
    [CudaName("cudaChannelFormatKindUnsignedBlockCompressed7")]
    cudaChannelFormatKindUnsignedBlockCompressed7 = 29,

    /// <summary>Unsigned block-compressed BC7 sRGB format.</summary>
    [CudaName("cudaChannelFormatKindUnsignedBlockCompressed7SRGB")]
    cudaChannelFormatKindUnsignedBlockCompressed7SRGB = 30,

    /// <summary>Packed 32-bit unsigned normalized 10:10:10:2 format.</summary>
    [CudaName("cudaChannelFormatKindUnsignedNormalized1010102")]
    cudaChannelFormatKindUnsignedNormalized1010102 = 31,

    /// <summary>Packed 8-bit 4:2:2 format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned8Packed422")]
    cudaChannelFormatKindUnsigned8Packed422 = 32,

    /// <summary>Packed 8-bit 4:4:4 format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned8Packed444")]
    cudaChannelFormatKindUnsigned8Packed444 = 33,

    /// <summary>8-bit 4:2:0 semi-planar YUV format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned8SemiPlanar420")]
    cudaChannelFormatKindUnsigned8SemiPlanar420 = 34,

    /// <summary>16-bit 4:2:0 semi-planar YUV format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned16SemiPlanar420")]
    cudaChannelFormatKindUnsigned16SemiPlanar420 = 35,

    /// <summary>8-bit 4:2:2 semi-planar YUV format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned8SemiPlanar422")]
    cudaChannelFormatKindUnsigned8SemiPlanar422 = 36,

    /// <summary>16-bit 4:2:2 semi-planar YUV format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned16SemiPlanar422")]
    cudaChannelFormatKindUnsigned16SemiPlanar422 = 37,

    /// <summary>8-bit 4:4:4 semi-planar YUV format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned8SemiPlanar444")]
    cudaChannelFormatKindUnsigned8SemiPlanar444 = 38,

    /// <summary>16-bit 4:4:4 semi-planar YUV format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned16SemiPlanar444")]
    cudaChannelFormatKindUnsigned16SemiPlanar444 = 39,

    /// <summary>8-bit 4:2:0 planar YUV format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned8Planar420")]
    cudaChannelFormatKindUnsigned8Planar420 = 40,

    /// <summary>16-bit 4:2:0 planar YUV format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned16Planar420")]
    cudaChannelFormatKindUnsigned16Planar420 = 41,

    /// <summary>8-bit 4:2:2 planar YUV format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned8Planar422")]
    cudaChannelFormatKindUnsigned8Planar422 = 42,

    /// <summary>16-bit 4:2:2 planar YUV format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned16Planar422")]
    cudaChannelFormatKindUnsigned16Planar422 = 43,

    /// <summary>8-bit 4:4:4 planar YUV format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned8Planar444")]
    cudaChannelFormatKindUnsigned8Planar444 = 44,

    /// <summary>16-bit 4:4:4 planar YUV format.</summary>
    [CudaName("cudaChannelFormatKindUnsigned16Planar444")]
    cudaChannelFormatKindUnsigned16Planar444 = 45,
}
