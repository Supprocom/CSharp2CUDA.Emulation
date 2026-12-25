using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation;

/// <summary>CUDA's float2: two components of C++ type <c>float</c>, 8 bytes aligned to 8.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
/// </remarks>
[CudaName("float2")]
[StructLayout(LayoutKind.Explicit)]
public record struct float2
{
    /// <summary>The x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(0)]
    public float x;

    /// <summary>The y component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(4)]
    public float y;

    [FieldOffset(0)]
    private readonly Alignment<long> _alignment;
}
