using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>__mbarrier_t</c>: an 8-byte, 8-byte-aligned asynchronous barrier object in shared memory.</summary>
/// <remarks>
/// <para>Result: exact size (8 bytes) and alignment (8 bytes); internal bit layout is opaque.</para>
/// <para>Source: CUDA C++ Programming Guide, asynchronous barrier primitives (<c>&lt;cuda_awbarrier_primitives.h&gt;</c>); PTX ISA 9.5, <c>mbarrier</c> <c>.layout::v0</c>.</para>
/// </remarks>
[CudaName("__mbarrier_t")]
[StructLayout(LayoutKind.Sequential, Size = 8)]
public struct __mbarrier_t : IEquatable<__mbarrier_t>
{
    internal ulong _bits;

    /// <summary>Compares two barrier values for bitwise equality.</summary>
    public static bool operator ==(__mbarrier_t left, __mbarrier_t right) => left._bits == right._bits;

    /// <summary>Compares two barrier values for bitwise inequality.</summary>
    public static bool operator !=(__mbarrier_t left, __mbarrier_t right) => left._bits != right._bits;

    /// <summary>Compares this barrier value with another for bitwise equality.</summary>
    public bool Equals(__mbarrier_t other) => _bits == other._bits;

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is __mbarrier_t other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode() => _bits.GetHashCode();
}
