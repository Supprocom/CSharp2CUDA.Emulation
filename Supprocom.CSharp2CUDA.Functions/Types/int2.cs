using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's int2: two components of C++ type <c>signed int</c>, 8 bytes aligned to 8.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
/// </remarks>
[CudaName("int2")]
[StructLayout(LayoutKind.Explicit)]
public record struct int2
{
    /// <summary>The x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(0)]
    public int x;

    /// <summary>The y component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(4)]
    public int y;

    [FieldOffset(0)]
    private readonly Alignment<long> _alignment;
}
