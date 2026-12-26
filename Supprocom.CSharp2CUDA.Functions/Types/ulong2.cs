using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's ulong2: two components of C's <c>unsigned long</c> (<see cref="CULong"/>), 16 bytes aligned to 16.</summary>
/// <remarks>
/// <para>
/// Size and alignment are 16 and 16 on every platform because one build cannot give Windows its 8 and 8;
/// the components stay at offsets 0 and <c>sizeof(CULong)</c>.
/// </para>
/// <para>Result: exact for size, offsets, and Linux alignment.</para>
/// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
/// </remarks>
[CudaName("ulong2")]
[StructLayout(LayoutKind.Explicit)]
public record struct ulong2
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
    public ref CULong x => ref _c.x;

    /// <summary>The y component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("y")]
    [UnscopedRef]
    public ref CULong y => ref _c.y;

    [StructLayout(LayoutKind.Sequential)]
    private record struct Components
    {
        public CULong x;
        public CULong y;
    }
}
