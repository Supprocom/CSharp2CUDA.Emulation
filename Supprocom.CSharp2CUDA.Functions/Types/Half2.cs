using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __half2: two components of C++ type <c>__half</c>, 4 bytes aligned to 4.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API, "Half Precision Types and Intrinsics".</para>
/// </remarks>
[CudaName("__half2")]
[StructLayout(LayoutKind.Explicit)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public struct Half2 : IEquatable<Half2>
{
    private const ushort SignBitMask = 0x8000;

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

    /// <summary>Constructs a pair from its x and y components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    public Half2(Half x, Half y)
    {
        _alignment = default;
        this.x = x;
        this.y = y;
    }

    /// <summary>Constructs a pair from its raw storage, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    public Half2(__half2_raw value)
        : this(BitConverter.UInt16BitsToHalf(value.x), BitConverter.UInt16BitsToHalf(value.y))
    {
    }

    /// <summary>Converts raw storage to a pair, keeping all bits.</summary>
    public static explicit operator Half2(__half2_raw value) => new(value);

    /// <summary>Converts a pair to its raw storage, keeping all bits.</summary>
    public static explicit operator __half2_raw(Half2 value) =>
        new() { x = BitConverter.HalfToUInt16Bits(value.x), y = BitConverter.HalfToUInt16Bits(value.y) };

    /// <summary>Returns the pair unchanged.</summary>
    public static Half2 operator +(Half2 value) => value;

    /// <summary>Flips the sign bit of each component without altering the remaining bits.</summary>
    public static Half2 operator -(Half2 value) =>
        new(
            BitConverter.UInt16BitsToHalf((ushort)(BitConverter.HalfToUInt16Bits(value.x) ^ SignBitMask)),
            BitConverter.UInt16BitsToHalf((ushort)(BitConverter.HalfToUInt16Bits(value.y) ^ SignBitMask)));

    /// <summary>Adds 1.0 to each component, rounded to nearest even.</summary>
    public static Half2 operator ++(Half2 value) => new(value.x + Half.One, value.y + Half.One);

    /// <summary>Subtracts 1.0 from each component, rounded to nearest even.</summary>
    public static Half2 operator --(Half2 value) => new(value.x - Half.One, value.y - Half.One);

    /// <summary>Adds each component pair, rounded to nearest even.</summary>
    public static Half2 operator +(Half2 left, Half2 right) => new(left.x + right.x, left.y + right.y);

    /// <summary>Subtracts each component pair, rounded to nearest even.</summary>
    public static Half2 operator -(Half2 left, Half2 right) => new(left.x - right.x, left.y - right.y);

    /// <summary>Multiplies each component pair, rounded to nearest even.</summary>
    public static Half2 operator *(Half2 left, Half2 right) => new(left.x * right.x, left.y * right.y);

    /// <summary>Divides each component pair, rounded to nearest even.</summary>
    public static Half2 operator /(Half2 left, Half2 right) => new(left.x / right.x, left.y / right.y);

    /// <summary>Returns true only if both components are ordered and equal.</summary>
    public static bool operator ==(Half2 left, Half2 right) => left.x == right.x && left.y == right.y;

    /// <summary>Returns true only if both components are unordered-not-equal (matching CUDA's __hbneu2).</summary>
    public static bool operator !=(Half2 left, Half2 right) => left.x != right.x && left.y != right.y;

    /// <summary>Returns true only if both components are ordered and left is less than right.</summary>
    public static bool operator <(Half2 left, Half2 right) => left.x < right.x && left.y < right.y;

    /// <summary>Returns true only if both components are ordered and left is less than or equal to right.</summary>
    public static bool operator <=(Half2 left, Half2 right) => left.x <= right.x && left.y <= right.y;

    /// <summary>Returns true only if both components are ordered and left is greater than right.</summary>
    public static bool operator >(Half2 left, Half2 right) => left.x > right.x && left.y > right.y;

    /// <summary>Returns true only if both components are ordered and left is greater than or equal to right.</summary>
    public static bool operator >=(Half2 left, Half2 right) => left.x >= right.x && left.y >= right.y;

    /// <summary>Value equality following <see cref="Half"/> per component: NaN equals NaN and -0 equals +0.</summary>
    public bool Equals(Half2 other) => x.Equals(other.x) && y.Equals(other.y);

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is Half2 other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode() => HashCode.Combine(x, y);

    /// <inheritdoc/>
    public override string ToString() => $"Half2 {{ x = {x}, y = {y} }}";
}
