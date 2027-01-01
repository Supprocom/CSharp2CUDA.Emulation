using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __half2_raw: raw storage of two <see cref="Half"/> components, 4 bytes aligned to 4.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API, group__CUDA__MATH____HALF__MISC.html.</para>
/// </remarks>
[CudaName("__half2_raw")]
[StructLayout(LayoutKind.Explicit)]
public struct __half2_raw
{
    /// <summary>The raw 16-bit pattern of the x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [FieldOffset(0)]
    public ushort x;

    /// <summary>The raw 16-bit pattern of the y component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [FieldOffset(2)]
    public ushort y;

    [FieldOffset(0)]
    private readonly Alignment<uint> _alignment;
}
