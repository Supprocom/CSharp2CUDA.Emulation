using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's long4 (deprecated in CUDA 13): four components of C's <c>long</c> (<see cref="CLong"/>), 4L bytes aligned to 16.</summary>
/// <remarks>
/// <para>Only size and offsets are guaranteed; a value on the stack or in an array may start at a less aligned address.</para>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
/// </remarks>
[CudaName("long4")]
[StructLayout(LayoutKind.Explicit)]
public record struct long4
{
    [FieldOffset(0)]
    private Components _c;

    [FieldOffset(0)]
    private readonly Alignment<Vector128<byte>> _alignment;

    /// <summary>The x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("x")]
    [UnscopedRef]
    public ref CLong x => ref _c.x;

    /// <summary>The y component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("y")]
    [UnscopedRef]
    public ref CLong y => ref _c.y;

    /// <summary>The z component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("z")]
    [UnscopedRef]
    public ref CLong z => ref _c.z;

    /// <summary>The w component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("w")]
    [UnscopedRef]
    public ref CLong w => ref _c.w;

    [StructLayout(LayoutKind.Sequential)]
    private record struct Components
    {
        public CLong x;
        public CLong y;
        public CLong z;
        public CLong w;
    }
}
