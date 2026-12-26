using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's longlong4_16a: four components of C++ type <c>signed long long</c>, 32 bytes aligned to 16.</summary>
/// <remarks>
/// <para>Only size and offsets are guaranteed; a value on the stack or in an array may start at a less aligned address.</para>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
/// </remarks>
[CudaName("longlong4_16a")]
[StructLayout(LayoutKind.Explicit)]
public record struct longlong4_16a
{
    /// <summary>The x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(0)]
    public long x;

    /// <summary>The y component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(8)]
    public long y;

    /// <summary>The z component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(16)]
    public long z;

    /// <summary>The w component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(24)]
    public long w;

    [FieldOffset(0)]
    private readonly Alignment<Vector128<byte>> _alignment;
}
