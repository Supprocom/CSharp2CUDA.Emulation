using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Descriptor that reinterprets or narrows an array or mipmapped array texture resource.</summary>
/// <remarks>
/// <para>Result: exact field names matching CUDA's <c>cudaResourceViewDesc</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceViewDesc</c>.</para>
/// </remarks>
[CudaName("cudaResourceViewDesc")]
[StructLayout(LayoutKind.Sequential)]
public struct cudaResourceViewDesc
{
    /// <summary>Format used to interpret the underlying resource bytes.</summary>
    public cudaResourceViewFormat format;

    /// <summary>Width of the resource view in elements (or texels for block-compressed views).</summary>
    public nuint width;

    /// <summary>Height of the resource view in elements (or texels for block-compressed views).</summary>
    public nuint height;

    /// <summary>Depth of the resource view in elements (0 for non-3D/non-layered arrays).</summary>
    public nuint depth;

    /// <summary>First mipmap level visible through the view (0 for non-mipmapped resources).</summary>
    public uint firstMipmapLevel;

    /// <summary>Last mipmap level visible through the view (0 for non-mipmapped resources).</summary>
    public uint lastMipmapLevel;

    /// <summary>First layer visible through the view (0 for non-layered resources). CUDA doesn't say how a layered cubemap's layers count; here each face is one, so this is a multiple of 6.</summary>
    public uint firstLayer;

    /// <summary>Last layer visible through the view (0 for non-layered resources). In a layered cubemap it is the last face of a cube, as in <see cref="firstLayer"/>.</summary>
    public uint lastLayer;
}
