using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Bit widths and format kind of a CUDA array or texture texel.</summary>
/// <remarks>
/// <para>Result: exact field layout and names matching CUDA's <c>cudaChannelFormatDesc</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaChannelFormatDesc</c>.</para>
/// </remarks>
[CudaName("cudaChannelFormatDesc")]
[StructLayout(LayoutKind.Sequential)]
public record struct cudaChannelFormatDesc
{
    /// <summary>Bit width of the x component.</summary>
    public int x;

    /// <summary>Bit width of the y component.</summary>
    public int y;

    /// <summary>Bit width of the z component.</summary>
    public int z;

    /// <summary>Bit width of the w component.</summary>
    public int w;

    /// <summary>Channel format kind.</summary>
    public cudaChannelFormatKind f;
}
