using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation;

/// <summary>CUDA's __half2: two components of C++ type <c>__half</c>, 4 bytes aligned to 4.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API, "Half Precision Types and Intrinsics".</para>
/// </remarks>
[CudaName("__half2")]
[StructLayout(LayoutKind.Explicit)]
public record struct Half2
{
    /// <summary>The x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, "Half Precision Types and Intrinsics".</para>
    /// </remarks>
    [FieldOffset(0)]
    public Half x;

    /// <summary>The y component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, "Half Precision Types and Intrinsics".</para>
    /// </remarks>
    [FieldOffset(2)]
    public Half y;

    [FieldOffset(0)]
    private readonly Alignment<uint> _alignment;
}
