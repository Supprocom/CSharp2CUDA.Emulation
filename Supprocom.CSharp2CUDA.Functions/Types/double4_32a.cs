using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's double4_32a: four components of C++ type <c>double</c>, 32 bytes aligned to 32.</summary>
/// <remarks>
/// <para>Only size and offsets are guaranteed; a value on the stack or in an array may start at a less aligned address.</para>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
/// </remarks>
[CudaName("double4_32a")]
[StructLayout(LayoutKind.Explicit)]
public record struct double4_32a
{
    /// <summary>The x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(0)]
    public double x;

    /// <summary>The y component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(8)]
    public double y;

    /// <summary>The z component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(16)]
    public double z;

    /// <summary>The w component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [FieldOffset(24)]
    public double w;

    [FieldOffset(0)]
    private readonly Alignment<Vector256<byte>> _alignment;
}
