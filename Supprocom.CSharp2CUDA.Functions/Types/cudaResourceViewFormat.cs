namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Resource view formats accepted by <see cref="cudaResourceViewDesc.format"/>.</summary>
/// <remarks>
/// <para>Result: exact enum values 0 to 34 matching CUDA's <c>cudaResourceViewFormat</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceViewFormat</c>.</para>
/// </remarks>
[CudaName("cudaResourceViewFormat")]
public enum cudaResourceViewFormat
{
    /// <summary>No resource view format change (keep underlying format).</summary>
    [CudaName("cudaResViewFormatNone")]
    cudaResViewFormatNone = 0,

    /// <summary>Single 8-bit unsigned integer channel.</summary>
    [CudaName("cudaResViewFormatUnsignedChar1")]
    cudaResViewFormatUnsignedChar1 = 1,

    /// <summary>Two 8-bit unsigned integer channels.</summary>
    [CudaName("cudaResViewFormatUnsignedChar2")]
    cudaResViewFormatUnsignedChar2 = 2,

    /// <summary>Four 8-bit unsigned integer channels.</summary>
    [CudaName("cudaResViewFormatUnsignedChar4")]
    cudaResViewFormatUnsignedChar4 = 3,

    /// <summary>Single 8-bit signed integer channel.</summary>
    [CudaName("cudaResViewFormatSignedChar1")]
    cudaResViewFormatSignedChar1 = 4,

    /// <summary>Two 8-bit signed integer channels.</summary>
    [CudaName("cudaResViewFormatSignedChar2")]
    cudaResViewFormatSignedChar2 = 5,

    /// <summary>Four 8-bit signed integer channels.</summary>
    [CudaName("cudaResViewFormatSignedChar4")]
    cudaResViewFormatSignedChar4 = 6,

    /// <summary>Single 16-bit unsigned integer channel.</summary>
    [CudaName("cudaResViewFormatUnsignedShort1")]
    cudaResViewFormatUnsignedShort1 = 7,

    /// <summary>Two 16-bit unsigned integer channels.</summary>
    [CudaName("cudaResViewFormatUnsignedShort2")]
    cudaResViewFormatUnsignedShort2 = 8,

    /// <summary>Four 16-bit unsigned integer channels.</summary>
    [CudaName("cudaResViewFormatUnsignedShort4")]
    cudaResViewFormatUnsignedShort4 = 9,

    /// <summary>Single 16-bit signed integer channel.</summary>
    [CudaName("cudaResViewFormatSignedShort1")]
    cudaResViewFormatSignedShort1 = 10,

    /// <summary>Two 16-bit signed integer channels.</summary>
    [CudaName("cudaResViewFormatSignedShort2")]
    cudaResViewFormatSignedShort2 = 11,

    /// <summary>Four 16-bit signed integer channels.</summary>
    [CudaName("cudaResViewFormatSignedShort4")]
    cudaResViewFormatSignedShort4 = 12,

    /// <summary>Single 32-bit unsigned integer channel.</summary>
    [CudaName("cudaResViewFormatUnsignedInt1")]
    cudaResViewFormatUnsignedInt1 = 13,

    /// <summary>Two 32-bit unsigned integer channels.</summary>
    [CudaName("cudaResViewFormatUnsignedInt2")]
    cudaResViewFormatUnsignedInt2 = 14,

    /// <summary>Four 32-bit unsigned integer channels.</summary>
    [CudaName("cudaResViewFormatUnsignedInt4")]
    cudaResViewFormatUnsignedInt4 = 15,

    /// <summary>Single 32-bit signed integer channel.</summary>
    [CudaName("cudaResViewFormatSignedInt1")]
    cudaResViewFormatSignedInt1 = 16,

    /// <summary>Two 32-bit signed integer channels.</summary>
    [CudaName("cudaResViewFormatSignedInt2")]
    cudaResViewFormatSignedInt2 = 17,

    /// <summary>Four 32-bit signed integer channels.</summary>
    [CudaName("cudaResViewFormatSignedInt4")]
    cudaResViewFormatSignedInt4 = 18,

    /// <summary>Single 16-bit floating-point channel.</summary>
    [CudaName("cudaResViewFormatHalf1")]
    cudaResViewFormatHalf1 = 19,

    /// <summary>Two 16-bit floating-point channels.</summary>
    [CudaName("cudaResViewFormatHalf2")]
    cudaResViewFormatHalf2 = 20,

    /// <summary>Four 16-bit floating-point channels.</summary>
    [CudaName("cudaResViewFormatHalf4")]
    cudaResViewFormatHalf4 = 21,

    /// <summary>Single 32-bit floating-point channel.</summary>
    [CudaName("cudaResViewFormatFloat1")]
    cudaResViewFormatFloat1 = 22,

    /// <summary>Two 32-bit floating-point channels.</summary>
    [CudaName("cudaResViewFormatFloat2")]
    cudaResViewFormatFloat2 = 23,

    /// <summary>Four 32-bit floating-point channels.</summary>
    [CudaName("cudaResViewFormatFloat4")]
    cudaResViewFormatFloat4 = 24,

    /// <summary>Unsigned block-compressed BC1 format.</summary>
    [CudaName("cudaResViewFormatUnsignedBlockCompressed1")]
    cudaResViewFormatUnsignedBlockCompressed1 = 25,

    /// <summary>Unsigned block-compressed BC2 format.</summary>
    [CudaName("cudaResViewFormatUnsignedBlockCompressed2")]
    cudaResViewFormatUnsignedBlockCompressed2 = 26,

    /// <summary>Unsigned block-compressed BC3 format.</summary>
    [CudaName("cudaResViewFormatUnsignedBlockCompressed3")]
    cudaResViewFormatUnsignedBlockCompressed3 = 27,

    /// <summary>Unsigned block-compressed BC4 format.</summary>
    [CudaName("cudaResViewFormatUnsignedBlockCompressed4")]
    cudaResViewFormatUnsignedBlockCompressed4 = 28,

    /// <summary>Signed block-compressed BC4 format.</summary>
    [CudaName("cudaResViewFormatSignedBlockCompressed4")]
    cudaResViewFormatSignedBlockCompressed4 = 29,

    /// <summary>Unsigned block-compressed BC5 format.</summary>
    [CudaName("cudaResViewFormatUnsignedBlockCompressed5")]
    cudaResViewFormatUnsignedBlockCompressed5 = 30,

    /// <summary>Signed block-compressed BC5 format.</summary>
    [CudaName("cudaResViewFormatSignedBlockCompressed5")]
    cudaResViewFormatSignedBlockCompressed5 = 31,

    /// <summary>Unsigned block-compressed BC6H format.</summary>
    [CudaName("cudaResViewFormatUnsignedBlockCompressed6H")]
    cudaResViewFormatUnsignedBlockCompressed6H = 32,

    /// <summary>Signed block-compressed BC6H format.</summary>
    [CudaName("cudaResViewFormatSignedBlockCompressed6H")]
    cudaResViewFormatSignedBlockCompressed6H = 33,

    /// <summary>Unsigned block-compressed BC7 format.</summary>
    [CudaName("cudaResViewFormatUnsignedBlockCompressed7")]
    cudaResViewFormatUnsignedBlockCompressed7 = 34,
}
