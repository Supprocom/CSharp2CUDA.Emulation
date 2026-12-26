using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's ulong1: one component of C's <c>unsigned long</c> (<see cref="CULong"/>), L bytes aligned to L (L = 8 on Linux, 4 on Windows).</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
/// </remarks>
[CudaName("ulong1")]
[StructLayout(LayoutKind.Sequential)]
public record struct ulong1
{
    /// <summary>The x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    public CULong x;
}
