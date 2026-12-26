using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's ulong4_32a: four components of C's <c>unsigned long</c> (<see cref="CULong"/>), 32 bytes aligned to 32.</summary>
/// <remarks>
/// <para>
/// Where C's <c>unsigned long</c> is 4 bytes, the guide's table lists 16 bytes with alignment 32, but a C# or C++
/// struct's size must be a multiple of its alignment, so this type has 32 bytes there. On Linux it is 32 bytes either way.
/// Only size and offsets are guaranteed; a value on the stack or in an array may start at a less aligned address.
/// </para>
/// <para>Result: exact for size on Linux, offsets, and alignment.</para>
/// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
/// </remarks>
[CudaName("ulong4_32a")]
[StructLayout(LayoutKind.Explicit)]
public record struct ulong4_32a
{
    [FieldOffset(0)]
    private Components _c;

    [FieldOffset(0)]
    private readonly Alignment<Vector256<byte>> _alignment;

    /// <summary>The x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("x")]
    [UnscopedRef]
    public ref CULong x => ref _c.x;

    /// <summary>The y component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("y")]
    [UnscopedRef]
    public ref CULong y => ref _c.y;

    /// <summary>The z component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("z")]
    [UnscopedRef]
    public ref CULong z => ref _c.z;

    /// <summary>The w component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("w")]
    [UnscopedRef]
    public ref CULong w => ref _c.w;

    [StructLayout(LayoutKind.Sequential)]
    private record struct Components
    {
        public CULong x;
        public CULong y;
        public CULong z;
        public CULong w;
    }
}
