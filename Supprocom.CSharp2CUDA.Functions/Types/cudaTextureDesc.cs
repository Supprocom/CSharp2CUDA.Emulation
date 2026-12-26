using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Texture sampling descriptor passed to <see cref="CudaCalls.cudaCreateTextureObject"/>.</summary>
/// <remarks>
/// <para>All fields default to zero.</para>
/// <para>Result: exact field names matching CUDA's <c>cudaTextureDesc</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaTextureDesc</c>.</para>
/// </remarks>
[CudaName("cudaTextureDesc")]
[StructLayout(LayoutKind.Sequential)]
public record struct cudaTextureDesc
{
    /// <summary>Addressing modes for up to three dimensions.</summary>
    public cudaTextureAddressMode3 addressMode;

    /// <summary>Texel filter mode.</summary>
    public cudaTextureFilterMode filterMode;

    /// <summary>Read conversion mode.</summary>
    public cudaTextureReadMode readMode;

    /// <summary>Non-zero to enable sRGB-to-linear conversion where supported.</summary>
    public int sRGB;

    /// <summary>Border color returned for <see cref="cudaTextureAddressMode.cudaAddressModeBorder"/>.</summary>
    public cudaTextureBorderColor4 borderColor;

    /// <summary>Non-zero when coordinates are normalized to [0, 1].</summary>
    public int normalizedCoords;

    /// <summary>Maximum anisotropy ratio (clamped to 1..16 on object creation).</summary>
    public uint maxAnisotropy;

    /// <summary>Filter mode between mipmap levels.</summary>
    public cudaTextureFilterMode mipmapFilterMode;

    /// <summary>Offset applied to the computed mipmap level.</summary>
    public float mipmapLevelBias;

    /// <summary>Lower bound for the mipmap level clamp.</summary>
    public float minMipmapLevelClamp;

    /// <summary>Upper bound for the mipmap level clamp.</summary>
    public float maxMipmapLevelClamp;

    /// <summary>Non-zero to disable trilinear filtering optimization.</summary>
    public int disableTrilinearOptimization;

    /// <summary>Non-zero to enable seamless cubemap filtering.</summary>
    public int seamlessCubemap;
}
