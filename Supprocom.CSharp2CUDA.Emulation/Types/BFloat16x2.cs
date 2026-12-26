using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation;

/// <summary>CUDA's __nv_bfloat162: two components of C++ type <c>__nv_bfloat16</c>, 4 bytes aligned to 4.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API, "Bfloat16 Precision Types and Intrinsics".</para>
/// </remarks>
[CudaName("__nv_bfloat162")]
[StructLayout(LayoutKind.Explicit)]
public record struct BFloat16x2
{
    /// <summary>The x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, "Bfloat16 Precision Types and Intrinsics".</para>
    /// </remarks>
    [FieldOffset(0)]
    public BFloat16 x;

    /// <summary>The y component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, "Bfloat16 Precision Types and Intrinsics".</para>
    /// </remarks>
    [FieldOffset(2)]
    public BFloat16 y;

    [FieldOffset(0)]
    private readonly Alignment<uint> _alignment;
}
