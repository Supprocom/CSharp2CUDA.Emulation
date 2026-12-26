using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __half_raw: raw 16-bit storage of a <see cref="Half"/>, 2 bytes aligned to 2.</summary>
/// <remarks>
/// <para>Result: exact; conversions preserve all 16 bits, including NaN payloads and negative zero.</para>
/// <para>Source: CUDA Math API, group__CUDA__MATH____HALF__MISC.html.</para>
/// </remarks>
[CudaName("__half_raw")]
[StructLayout(LayoutKind.Sequential)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public struct __half_raw : IEquatable<__half_raw>
{
    /// <summary>The raw 16-bit pattern.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    public ushort x;

    /// <summary>Reinterprets a raw 16-bit pattern as a <see cref="Half"/>, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    public static explicit operator Half(__half_raw value) => BitConverter.UInt16BitsToHalf(value.x);

    /// <summary>Reinterprets a <see cref="Half"/> as its raw 16-bit pattern, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    public static explicit operator __half_raw(Half value) => new() { x = BitConverter.HalfToUInt16Bits(value) };

    /// <summary>Checks whether two raw values have the same bit pattern.</summary>
    public static bool operator ==(__half_raw left, __half_raw right) => left.x == right.x;

    /// <summary>Checks whether two raw values have different bit patterns.</summary>
    public static bool operator !=(__half_raw left, __half_raw right) => left.x != right.x;

    /// <summary>Checks whether another raw value has the same bit pattern.</summary>
    public bool Equals(__half_raw other) => x == other.x;

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is __half_raw other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode() => x.GetHashCode();
}
