using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>__float128</c> (also <c>_Float128</c>): IEEE 754 binary128, 16 bytes aligned to 16.</summary>
/// <remarks>
/// <para>
/// Result: arithmetic operators (<c>+</c>, <c>-</c>, <c>*</c>, <c>/</c>, <c>++</c>, <c>--</c>) and narrowing
/// conversions to <see cref="double"/>, <see cref="float"/>, <see cref="Half"/>, and <see cref="BFloat16"/> are
/// exact values rounded once with ties to even; subnormals are preserved and overflow yields infinity.
/// Unary <c>-</c> flips bit 127 only, including on NaN. Comparisons follow IEEE 754 (any comparison with NaN is
/// <c>false</c> except <c>!=</c>; <c>-0 == +0</c>). <see cref="Equals(__float128)"/> and <see cref="GetHashCode"/>
/// follow the .NET floating-point convention (NaN equals NaN and <c>-0</c> equals <c>+0</c>). Conversions to integers
/// truncate toward zero; <see cref="bool"/> returns <c>x != 0</c> (NaN yields <c>true</c>). C++ leaves NaN and
/// out-of-range integer conversions undefined; this type saturates and returns <c>0</c> for NaN, which is not
/// promised. Which NaN bit pattern is returned is not promised.
/// </para>
/// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
/// </remarks>
[CudaName("__float128")]
[StructLayout(LayoutKind.Explicit)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public readonly struct __float128 : IEquatable<__float128>
{
    [FieldOffset(0)]
    private readonly UInt128 _bits;

    [FieldOffset(0)]
    private readonly Alignment<Vector128<byte>> _alignment;

    private __float128(UInt128 bits)
    {
        _alignment = default;
        _bits = bits;
    }

    /// <summary>Creates a <see cref="__float128"/> from its raw 128-bit IEEE 754 binary128 encoding (host helper).</summary>
    /// <param name="bits">The raw binary128 bit pattern.</param>
    /// <returns>The value holding <paramref name="bits"/> unchanged.</returns>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: IEEE 754-2019 binary128 interchange format.</para>
    /// </remarks>
    public static __float128 FromBits(UInt128 bits) => new(bits);

    /// <summary>Returns the raw 128-bit IEEE 754 binary128 encoding (host helper).</summary>
    /// <returns>The raw binary128 bit pattern.</returns>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: IEEE 754-2019 binary128 interchange format.</para>
    /// </remarks>
    public UInt128 ToBits() => _bits;

    /// <summary>Implicitly converts an <see cref="sbyte"/> to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(sbyte value) => new(Float128Operations.FromInt64(value));

    /// <summary>Implicitly converts a <see cref="byte"/> to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(byte value) => new(Float128Operations.FromUInt64(value));

    /// <summary>Implicitly converts a <see cref="short"/> to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(short value) => new(Float128Operations.FromInt64(value));

    /// <summary>Implicitly converts a <see cref="ushort"/> to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(ushort value) => new(Float128Operations.FromUInt64(value));

    /// <summary>Implicitly converts an <see cref="int"/> to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(int value) => new(Float128Operations.FromInt64(value));

    /// <summary>Implicitly converts a <see cref="uint"/> to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(uint value) => new(Float128Operations.FromUInt64(value));

    /// <summary>Implicitly converts a <see cref="long"/> to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(long value) => new(Float128Operations.FromInt64(value));

    /// <summary>Implicitly converts a <see cref="ulong"/> to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(ulong value) => new(Float128Operations.FromUInt64(value));

    /// <summary>Implicitly converts C's signed <c>long</c> (<see cref="CLong"/>) to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(CLong value) => new(Float128Operations.FromInt64(value.Value));

    /// <summary>Implicitly converts C's unsigned <c>long</c> (<see cref="CULong"/>) to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(CULong value) => new(Float128Operations.FromUInt64(value.Value));

    /// <summary>Implicitly converts a <see cref="Half"/> to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(Half value) => new(Float128Operations.FromDouble((double)value));

    /// <summary>Implicitly converts a <see cref="BFloat16"/> to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(BFloat16 value) => new(Float128Operations.FromDouble(value.ToSingle()));

    /// <summary>Implicitly converts a <see cref="float"/> to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(float value) => new(Float128Operations.FromDouble(value));

    /// <summary>Implicitly converts a <see cref="double"/> to <see cref="__float128"/> exactly.</summary>
    /// <param name="value">The value to convert.</param>
    public static implicit operator __float128(double value) => new(Float128Operations.FromDouble(value));

    /// <summary>Explicitly converts an <see cref="Int128"/> to <see cref="__float128"/>, rounded once with ties to even.</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator __float128(Int128 value) => new(Float128Operations.FromInt128(value));

    /// <summary>Explicitly converts a <see cref="UInt128"/> to <see cref="__float128"/>, rounded once with ties to even.</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator __float128(UInt128 value) => new(Float128Operations.FromUInt128(negative: false, value));

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="bool"/> (<c>false</c> for <c>±0</c>, <c>true</c> otherwise including NaN).</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator bool(__float128 value) => !Float128Operations.IsZero(value._bits);

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="sbyte"/>, truncating toward zero; out-of-range saturates and NaN yields <c>0</c> (not promised).</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator sbyte(__float128 value) =>
        (sbyte)Float128Operations.ToSignedClamped(value._bits, sbyte.MinValue, sbyte.MaxValue);

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="byte"/>, truncating toward zero; out-of-range saturates and NaN yields <c>0</c> (not promised).</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator byte(__float128 value) =>
        (byte)Float128Operations.ToUnsignedClamped(value._bits, byte.MaxValue);

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="short"/>, truncating toward zero; out-of-range saturates and NaN yields <c>0</c> (not promised).</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator short(__float128 value) =>
        (short)Float128Operations.ToSignedClamped(value._bits, short.MinValue, short.MaxValue);

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="ushort"/>, truncating toward zero; out-of-range saturates and NaN yields <c>0</c> (not promised).</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator ushort(__float128 value) =>
        (ushort)Float128Operations.ToUnsignedClamped(value._bits, ushort.MaxValue);

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="int"/>, truncating toward zero; out-of-range saturates and NaN yields <c>0</c> (not promised).</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator int(__float128 value) =>
        (int)Float128Operations.ToSignedClamped(value._bits, int.MinValue, int.MaxValue);

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="uint"/>, truncating toward zero; out-of-range saturates and NaN yields <c>0</c> (not promised).</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator uint(__float128 value) =>
        (uint)Float128Operations.ToUnsignedClamped(value._bits, uint.MaxValue);

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="long"/>, truncating toward zero; out-of-range saturates and NaN yields <c>0</c> (not promised).</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator long(__float128 value) =>
        Float128Operations.ToSignedClamped(value._bits, long.MinValue, long.MaxValue);

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="ulong"/>, truncating toward zero; out-of-range saturates and NaN yields <c>0</c> (not promised).</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator ulong(__float128 value) =>
        Float128Operations.ToUnsignedClamped(value._bits, ulong.MaxValue);

    /// <summary>Explicitly converts a <see cref="__float128"/> to C's signed <c>long</c> (<see cref="CLong"/>), truncating toward zero; out-of-range saturates and NaN yields <c>0</c> (not promised).</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator CLong(__float128 value) =>
        Unsafe.SizeOf<CLong>() == sizeof(int)
            ? new CLong((int)Float128Operations.ToSignedClamped(value._bits, int.MinValue, int.MaxValue))
            : new CLong((nint)Float128Operations.ToSignedClamped(value._bits, long.MinValue, long.MaxValue));

    /// <summary>Explicitly converts a <see cref="__float128"/> to C's unsigned <c>long</c> (<see cref="CULong"/>), truncating toward zero; out-of-range saturates and NaN yields <c>0</c> (not promised).</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator CULong(__float128 value) =>
        Unsafe.SizeOf<CULong>() == sizeof(int)
            ? new CULong((uint)Float128Operations.ToUnsignedClamped(value._bits, uint.MaxValue))
            : new CULong((nuint)Float128Operations.ToUnsignedClamped(value._bits, ulong.MaxValue));

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="Int128"/>, truncating toward zero; out-of-range saturates and NaN yields <c>0</c> (not promised).</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator Int128(__float128 value) => Float128Operations.ToInt128(value._bits);

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="UInt128"/>, truncating toward zero; out-of-range saturates and NaN yields <c>0</c> (not promised).</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator UInt128(__float128 value) => Float128Operations.ToUInt128(value._bits);

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="Half"/> with a single round-to-nearest-even rounding.</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator Half(__float128 value) => Float128Operations.ToHalf(value._bits);

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="BFloat16"/> with a single round-to-nearest-even rounding.</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator BFloat16(__float128 value) => Float128Operations.ToBFloat16(value._bits);

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="float"/> with a single round-to-nearest-even rounding.</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator float(__float128 value) => Float128Operations.ToSingle(value._bits);

    /// <summary>Explicitly converts a <see cref="__float128"/> to <see cref="double"/> with a single round-to-nearest-even rounding.</summary>
    /// <param name="value">The value to convert.</param>
    public static explicit operator double(__float128 value) => Float128Operations.ToDouble(value._bits);

    /// <summary>Returns the operand unchanged.</summary>
    /// <param name="value">The operand.</param>
    public static __float128 operator +(__float128 value) => value;

    /// <summary>Flips bit 127 (the sign bit) only, including on NaN.</summary>
    /// <param name="value">The operand.</param>
    public static __float128 operator -(__float128 value) => new(Float128Operations.Negate(value._bits));

    /// <summary>Adds <c>1.0</c>, rounded once with ties to even.</summary>
    /// <param name="value">The operand.</param>
    public static __float128 operator ++(__float128 value) => new(Float128Operations.Add(value._bits, Float128Operations.One));

    /// <summary>Subtracts <c>1.0</c>, rounded once with ties to even.</summary>
    /// <param name="value">The operand.</param>
    public static __float128 operator --(__float128 value) => new(Float128Operations.Sub(value._bits, Float128Operations.One));

    /// <summary>Adds two <see cref="__float128"/> values, rounded once with ties to even.</summary>
    /// <param name="left">The left operand.</param>
    /// <param name="right">The right operand.</param>
    public static __float128 operator +(__float128 left, __float128 right) =>
        new(Float128Operations.Add(left._bits, right._bits));

    /// <summary>Subtracts two <see cref="__float128"/> values, rounded once with ties to even.</summary>
    /// <param name="left">The left operand.</param>
    /// <param name="right">The right operand.</param>
    public static __float128 operator -(__float128 left, __float128 right) =>
        new(Float128Operations.Sub(left._bits, right._bits));

    /// <summary>Multiplies two <see cref="__float128"/> values, rounded once with ties to even.</summary>
    /// <param name="left">The left operand.</param>
    /// <param name="right">The right operand.</param>
    public static __float128 operator *(__float128 left, __float128 right) =>
        new(Float128Operations.Mul(left._bits, right._bits));

    /// <summary>Divides two <see cref="__float128"/> values, rounded once with ties to even.</summary>
    /// <param name="left">The left operand.</param>
    /// <param name="right">The right operand.</param>
    public static __float128 operator /(__float128 left, __float128 right) =>
        new(Float128Operations.Div(left._bits, right._bits));

    /// <summary>IEEE 754 ordered equality comparison (<c>-0 == +0</c>; NaN returns <c>false</c>).</summary>
    /// <param name="left">The left operand.</param>
    /// <param name="right">The right operand.</param>
    public static bool operator ==(__float128 left, __float128 right) =>
        !Float128Operations.IsNan(left._bits)
        && !Float128Operations.IsNan(right._bits)
        && Float128Operations.CompareOrdered(left._bits, right._bits) == 0;

    /// <summary>IEEE 754 unordered inequality comparison (<c>-0 != +0</c> is <c>false</c>; NaN returns <c>true</c>).</summary>
    /// <param name="left">The left operand.</param>
    /// <param name="right">The right operand.</param>
    public static bool operator !=(__float128 left, __float128 right) =>
        Float128Operations.IsNan(left._bits)
        || Float128Operations.IsNan(right._bits)
        || Float128Operations.CompareOrdered(left._bits, right._bits) != 0;

    /// <summary>IEEE 754 ordered less-than comparison (NaN returns <c>false</c>).</summary>
    /// <param name="left">The left operand.</param>
    /// <param name="right">The right operand.</param>
    public static bool operator <(__float128 left, __float128 right) =>
        !Float128Operations.IsNan(left._bits)
        && !Float128Operations.IsNan(right._bits)
        && Float128Operations.CompareOrdered(left._bits, right._bits) < 0;

    /// <summary>IEEE 754 ordered less-than-or-equal comparison (NaN returns <c>false</c>).</summary>
    /// <param name="left">The left operand.</param>
    /// <param name="right">The right operand.</param>
    public static bool operator <=(__float128 left, __float128 right) =>
        !Float128Operations.IsNan(left._bits)
        && !Float128Operations.IsNan(right._bits)
        && Float128Operations.CompareOrdered(left._bits, right._bits) <= 0;

    /// <summary>IEEE 754 ordered greater-than comparison (NaN returns <c>false</c>).</summary>
    /// <param name="left">The left operand.</param>
    /// <param name="right">The right operand.</param>
    public static bool operator >(__float128 left, __float128 right) =>
        !Float128Operations.IsNan(left._bits)
        && !Float128Operations.IsNan(right._bits)
        && Float128Operations.CompareOrdered(left._bits, right._bits) > 0;

    /// <summary>IEEE 754 ordered greater-than-or-equal comparison (NaN returns <c>false</c>).</summary>
    /// <param name="left">The left operand.</param>
    /// <param name="right">The right operand.</param>
    public static bool operator >=(__float128 left, __float128 right) =>
        !Float128Operations.IsNan(left._bits)
        && !Float128Operations.IsNan(right._bits)
        && Float128Operations.CompareOrdered(left._bits, right._bits) >= 0;

    /// <summary>Value equality following .NET floating-point conventions: NaN equals NaN and <c>-0</c> equals <c>+0</c>.</summary>
    /// <param name="other">The value to compare against.</param>
    public bool Equals(__float128 other) => Float128Operations.EqualsDotNet(_bits, other._bits);

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is __float128 other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode() => Float128Operations.GetHashCodeDotNet(_bits);

    /// <inheritdoc/>
    public override string ToString() => string.Concat("0x", _bits.ToString("x32", CultureInfo.InvariantCulture));
}
