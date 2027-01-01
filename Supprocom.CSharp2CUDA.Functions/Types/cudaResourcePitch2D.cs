using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Pitched 2D memory arm of <see cref="cudaResourceDesc.res"/>.</summary>
/// <remarks>
/// <para>Result: exact field names matching CUDA's <c>cudaResourceDesc::res.pitch2D</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceDesc</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public unsafe struct cudaResourcePitch2D
{
    /// <summary>Pointer to pitched 2D memory.</summary>
    public void* devPtr;

    /// <summary>Channel format description of each element.</summary>
    public cudaChannelFormatDesc desc;

    /// <summary>Width of the 2D region in elements.</summary>
    public nuint width;

    /// <summary>Height of the 2D region in rows.</summary>
    public nuint height;

    /// <summary>Row pitch in bytes.</summary>
    public nuint pitchInBytes;
}
