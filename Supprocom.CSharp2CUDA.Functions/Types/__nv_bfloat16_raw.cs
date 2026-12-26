using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_bfloat16_raw: raw 16-bit storage of a <see cref="BFloat16"/>, 2 bytes aligned to 2.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
/// </remarks>
[CudaName("__nv_bfloat16_raw")]
[StructLayout(LayoutKind.Sequential)]
public struct __nv_bfloat16_raw : IEquatable<__nv_bfloat16_raw>
{
    /// <summary>The raw 16-bit pattern.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    public ushort x;

    /// <summary>Checks whether two raw values have the same bit pattern.</summary>
    public static bool operator ==(__nv_bfloat16_raw left, __nv_bfloat16_raw right) => left.x == right.x;

    /// <summary>Checks whether two raw values have different bit patterns.</summary>
    public static bool operator !=(__nv_bfloat16_raw left, __nv_bfloat16_raw right) => left.x != right.x;

    /// <summary>Checks whether another raw value has the same bit pattern.</summary>
    public bool Equals(__nv_bfloat16_raw other) => x == other.x;

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is __nv_bfloat16_raw other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode() => x.GetHashCode();
}
