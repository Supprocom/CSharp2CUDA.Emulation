using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_bfloat162: two components of C++ type <c>__nv_bfloat16</c>, 4 bytes aligned to 4.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API, "Bfloat16 Precision Types and Intrinsics".</para>
/// </remarks>
[CudaName("__nv_bfloat162")]
[StructLayout(LayoutKind.Explicit)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public struct BFloat16x2 : IEquatable<BFloat16x2>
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

    /// <summary>Constructs a pair from its x and y components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    public BFloat16x2(BFloat16 x, BFloat16 y)
    {
        _alignment = default;
        this.x = x;
        this.y = y;
    }

    /// <summary>Constructs a pair from its raw storage, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    public BFloat16x2(__nv_bfloat162_raw value)
        : this(new BFloat16(value.x), new BFloat16(value.y))
    {
    }

    /// <summary>Converts raw storage to a pair, keeping all bits.</summary>
    public static explicit operator BFloat16x2(__nv_bfloat162_raw value) => new(value);

    /// <summary>Converts a pair to its raw storage, keeping all bits.</summary>
    public static explicit operator __nv_bfloat162_raw(BFloat16x2 value) =>
        new() { x = value.x.Bits, y = value.y.Bits };

    /// <summary>Returns the pair unchanged.</summary>
    public static BFloat16x2 operator +(BFloat16x2 value) => value;

    /// <summary>Flips the sign bit of each component without altering the remaining bits.</summary>
    public static BFloat16x2 operator -(BFloat16x2 value) => new(-value.x, -value.y);

    /// <summary>Adds 1.0 to each component, rounded to nearest even.</summary>
    public static BFloat16x2 operator ++(BFloat16x2 value) =>
        new(value.x + new BFloat16(SmallFloatConversion.BFloat16OneBits), value.y + new BFloat16(SmallFloatConversion.BFloat16OneBits));

    /// <summary>Subtracts 1.0 from each component, rounded to nearest even.</summary>
    public static BFloat16x2 operator --(BFloat16x2 value) =>
        new(value.x - new BFloat16(SmallFloatConversion.BFloat16OneBits), value.y - new BFloat16(SmallFloatConversion.BFloat16OneBits));

    /// <summary>Adds each component pair, rounded to nearest even.</summary>
    public static BFloat16x2 operator +(BFloat16x2 left, BFloat16x2 right) => new(left.x + right.x, left.y + right.y);

    /// <summary>Subtracts each component pair, rounded to nearest even.</summary>
    public static BFloat16x2 operator -(BFloat16x2 left, BFloat16x2 right) => new(left.x - right.x, left.y - right.y);

    /// <summary>Multiplies each component pair, rounded to nearest even.</summary>
    public static BFloat16x2 operator *(BFloat16x2 left, BFloat16x2 right) => new(left.x * right.x, left.y * right.y);

    /// <summary>Divides each component pair, rounded to nearest even.</summary>
    public static BFloat16x2 operator /(BFloat16x2 left, BFloat16x2 right) => new(left.x / right.x, left.y / right.y);

    /// <summary>Returns true only if both components are ordered and equal.</summary>
    public static bool operator ==(BFloat16x2 left, BFloat16x2 right) => left.x == right.x && left.y == right.y;

    /// <summary>Returns true only if both components are unordered-not-equal (matching CUDA's __hbneu2).</summary>
    public static bool operator !=(BFloat16x2 left, BFloat16x2 right) => left.x != right.x && left.y != right.y;

    /// <summary>Returns true only if both components are ordered and left is less than right.</summary>
    public static bool operator <(BFloat16x2 left, BFloat16x2 right) => left.x < right.x && left.y < right.y;

    /// <summary>Returns true only if both components are ordered and left is less than or equal to right.</summary>
    public static bool operator <=(BFloat16x2 left, BFloat16x2 right) => left.x <= right.x && left.y <= right.y;

    /// <summary>Returns true only if both components are ordered and left is greater than right.</summary>
    public static bool operator >(BFloat16x2 left, BFloat16x2 right) => left.x > right.x && left.y > right.y;

    /// <summary>Returns true only if both components are ordered and left is greater than or equal to right.</summary>
    public static bool operator >=(BFloat16x2 left, BFloat16x2 right) => left.x >= right.x && left.y >= right.y;

    /// <summary>Value equality following <see cref="Half"/> per component: NaN equals NaN and -0 equals +0.</summary>
    public bool Equals(BFloat16x2 other) => x.Equals(other.x) && y.Equals(other.y);

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is BFloat16x2 other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode() => HashCode.Combine(x, y);

    /// <inheritdoc/>
    public override string ToString() => $"BFloat16x2 {{ x = {x}, y = {y} }}";
}
