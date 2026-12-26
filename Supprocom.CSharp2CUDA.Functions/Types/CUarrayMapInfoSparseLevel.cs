using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Sparse-level arm of <see cref="CUarrayMapInfoSubresource"/>.</summary>
/// <remarks>
/// <para>Result: exact field names matching CUDA's <c>CUarrayMapInfo::subresource.sparseLevel</c>.</para>
/// <para>Source: CUDA Driver API, "Data types used by CUDA Driver", <c>CUarrayMapInfo</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public record struct CUarrayMapInfoSparseLevel
{
    /// <summary>Mipmap level index.</summary>
    public uint level;

    /// <summary>Array layer or cubemap face index.</summary>
    public uint layer;

    /// <summary>Starting X coordinate in elements.</summary>
    public uint offsetX;

    /// <summary>Starting Y coordinate in elements.</summary>
    public uint offsetY;

    /// <summary>Starting Z coordinate in elements.</summary>
    public uint offsetZ;

    /// <summary>Width of the region in elements.</summary>
    public uint extentWidth;

    /// <summary>Height of the region in elements.</summary>
    public uint extentHeight;

    /// <summary>Depth of the region in elements.</summary>
    public uint extentDepth;
}
