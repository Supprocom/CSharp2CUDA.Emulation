using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation;

/// <summary>CUDA's uint2: two components of C++ type <c>unsigned int</c>, 8 bytes aligned to 8.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
/// </remarks>
[CudaName("uint2")]
[StructLayout(LayoutKind.Explicit)]
public record struct uint2
{
    /// <summary>The x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(0)]
    public uint x;

    /// <summary>The y component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(4)]
    public uint y;

    [FieldOffset(0)]
    private readonly Alignment<long> _alignment;
}
