using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Container holding the resource-specific fields of <see cref="cudaResourceDesc.res"/> without union overlap.</summary>
/// <remarks>
/// <para>Result: exposes <c>array</c>, <c>mipmap</c>, <c>linear</c>, and <c>pitch2D</c> matching CUDA's field paths.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceDesc</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public struct cudaResourceDescRes
{
    /// <summary>CUDA array resource fields.</summary>
    public cudaResourceArray array;

    /// <summary>CUDA mipmapped array resource fields.</summary>
    public cudaResourceMipmap mipmap;

    /// <summary>Linear memory resource fields.</summary>
    public cudaResourceLinear linear;

    /// <summary>Pitched 2D memory resource fields.</summary>
    public cudaResourcePitch2D pitch2D;
}
