using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_bfloat162_raw: raw storage of two <see cref="BFloat16"/> components, 4 bytes aligned to 4.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
/// </remarks>
[CudaName("__nv_bfloat162_raw")]
[StructLayout(LayoutKind.Explicit)]
public struct __nv_bfloat162_raw : IEquatable<__nv_bfloat162_raw>
{
    /// <summary>The raw 16-bit pattern of the x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [FieldOffset(0)]
    public ushort x;

    /// <summary>The raw 16-bit pattern of the y component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [FieldOffset(2)]
    public ushort y;

    [FieldOffset(0)]
    private readonly Alignment<uint> _alignment;

    /// <summary>Checks whether two raw pairs have the same bit patterns.</summary>
    public static bool operator ==(__nv_bfloat162_raw left, __nv_bfloat162_raw right) => left.x == right.x && left.y == right.y;

    /// <summary>Checks whether two raw pairs have different bit patterns.</summary>
    public static bool operator !=(__nv_bfloat162_raw left, __nv_bfloat162_raw right) => !(left == right);

    /// <summary>Checks whether another raw pair has the same bit patterns.</summary>
    public bool Equals(__nv_bfloat162_raw other) => x == other.x && y == other.y;

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is __nv_bfloat162_raw other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode() => HashCode.Combine(x, y);
}
