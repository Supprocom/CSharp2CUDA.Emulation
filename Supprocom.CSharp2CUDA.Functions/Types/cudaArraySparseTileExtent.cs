using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Tile extent in elements stored in <see cref="cudaArraySparseProperties.tileExtent"/>.</summary>
/// <remarks>
/// <para>Result: exact field names matching CUDA's <c>cudaArraySparseProperties::tileExtent</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaArraySparseProperties</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public record struct cudaArraySparseTileExtent
{
    /// <summary>Tile width in elements.</summary>
    public uint width;

    /// <summary>Tile height in elements.</summary>
    public uint height;

    /// <summary>Tile depth in elements.</summary>
    public uint depth;
}
