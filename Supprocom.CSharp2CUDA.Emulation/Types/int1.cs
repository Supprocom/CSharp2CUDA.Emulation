using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation;

/// <summary>CUDA's int1: one component of C++ type <c>signed int</c>, 4 bytes aligned to 4.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
/// </remarks>
[CudaName("int1")]
[StructLayout(LayoutKind.Sequential)]
public record struct int1
{
    /// <summary>The x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    public int x;
}
