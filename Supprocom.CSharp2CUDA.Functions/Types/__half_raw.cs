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
public struct __half_raw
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
}
