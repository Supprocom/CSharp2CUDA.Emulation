using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_bfloat16: a 16-bit brain floating-point value (1 sign, 8 exponent, 7 fraction bits).</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API, "Bfloat16 Precision Types and Intrinsics".</para>
/// </remarks>
[CudaName("__nv_bfloat16")]
[StructLayout(LayoutKind.Sequential)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public readonly struct BFloat16 : IEquatable<BFloat16>
{
    private const int FloatToBFloat16Shift = sizeof(ushort) * 8;
    private const uint RoundBias = (1u << (FloatToBFloat16Shift - 1)) - 1u;

    /// <summary>Constructs a bfloat16 from its raw 16-bit representation, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    public BFloat16(__nv_bfloat16_raw value) => Bits = value.x;

    internal BFloat16(ushort bits) => Bits = bits;

    internal ushort Bits { get; }

    /// <summary>Converts a raw 16-bit representation to a bfloat16, keeping all bits.</summary>
    public static explicit operator BFloat16(__nv_bfloat16_raw value) => new(value);

    /// <summary>Converts a bfloat16 to its raw 16-bit representation, keeping all bits.</summary>
    public static explicit operator __nv_bfloat16_raw(BFloat16 value) => new() { x = value.Bits };

    /// <summary>Converts a bfloat16 to single-precision float without loss.</summary>
    public static implicit operator float(BFloat16 value) => value.ToSingle();

    /// <summary>Converts a single-precision float to bfloat16 with one nearest-even rounding.</summary>
    public static explicit operator BFloat16(float value) => FromSingle(value);

    /// <summary>Converts a double-precision float to bfloat16 with one nearest-even rounding.</summary>
    public static explicit operator BFloat16(double value) => SmallFloatConversion.DoubleToBFloat16(value);

    /// <summary>Converts an IEEE 754 binary16 value to bfloat16 with one nearest-even rounding.</summary>
    public static explicit operator BFloat16(Half value) => FromSingle((float)value);

    /// <summary>Converts a bfloat16 to IEEE 754 binary16 with one nearest-even rounding.</summary>
    public static explicit operator Half(BFloat16 value) => (Half)value.ToSingle();

    /// <summary>Converts a signed 8-bit integer to bfloat16 with one nearest-even rounding.</summary>
    public static explicit operator BFloat16(sbyte value) => SmallFloatConversion.Int64ToBFloat16(value);

    /// <summary>Converts an unsigned 8-bit integer to bfloat16 with one nearest-even rounding.</summary>
    public static explicit operator BFloat16(byte value) => SmallFloatConversion.UInt64ToBFloat16(value);

    /// <summary>Converts a signed 16-bit integer to bfloat16 with one nearest-even rounding.</summary>
    public static explicit operator BFloat16(short value) => SmallFloatConversion.Int64ToBFloat16(value);

    /// <summary>Converts an unsigned 16-bit integer to bfloat16 with one nearest-even rounding.</summary>
    public static explicit operator BFloat16(ushort value) => SmallFloatConversion.UInt64ToBFloat16(value);

    /// <summary>Converts a signed 32-bit integer to bfloat16 with one nearest-even rounding.</summary>
    public static explicit operator BFloat16(int value) => SmallFloatConversion.Int64ToBFloat16(value);

    /// <summary>Converts an unsigned 32-bit integer to bfloat16 with one nearest-even rounding.</summary>
    public static explicit operator BFloat16(uint value) => SmallFloatConversion.UInt64ToBFloat16(value);

    /// <summary>Converts a signed 64-bit integer to bfloat16 with one nearest-even rounding.</summary>
    public static explicit operator BFloat16(long value) => SmallFloatConversion.Int64ToBFloat16(value);

    /// <summary>Converts an unsigned 64-bit integer to bfloat16 with one nearest-even rounding.</summary>
    public static explicit operator BFloat16(ulong value) => SmallFloatConversion.UInt64ToBFloat16(value);

    /// <summary>Converts C's signed long to bfloat16 with one nearest-even rounding.</summary>
    public static explicit operator BFloat16(CLong value) => SmallFloatConversion.Int64ToBFloat16(value.Value);

    /// <summary>Converts C's unsigned long to bfloat16 with one nearest-even rounding.</summary>
    public static explicit operator BFloat16(CULong value) => SmallFloatConversion.UInt64ToBFloat16(value.Value);

    /// <summary>Returns false for positive or negative zero, and true for all other values including NaN.</summary>
    public static explicit operator bool(BFloat16 value) => (value.Bits & ~SmallFloatConversion.BFloat16SignMask) != 0;

    /// <summary>Truncates and saturates to sbyte (NaN yields 0).</summary>
    public static explicit operator sbyte(BFloat16 value) => SmallFloatConversion.ToSByte(value.ToSingle(), ExactRounding.Mode.TowardZero);

    /// <summary>Truncates and saturates to byte (NaN yields 0).</summary>
    public static explicit operator byte(BFloat16 value) => SmallFloatConversion.ToByte(value.ToSingle(), ExactRounding.Mode.TowardZero);

    /// <summary>Truncates and saturates to short (NaN yields 0).</summary>
    public static explicit operator short(BFloat16 value) => SmallFloatConversion.ToInt16(value.ToSingle(), ExactRounding.Mode.TowardZero);

    /// <summary>Truncates and saturates to ushort (NaN yields 0).</summary>
    public static explicit operator ushort(BFloat16 value) => SmallFloatConversion.ToUInt16(value.ToSingle(), ExactRounding.Mode.TowardZero);

    /// <summary>Truncates and saturates to int (NaN yields 0).</summary>
    public static explicit operator int(BFloat16 value) => SmallFloatConversion.ToInt32(value.ToSingle(), ExactRounding.Mode.TowardZero);

    /// <summary>Truncates and saturates to uint (NaN yields 0).</summary>
    public static explicit operator uint(BFloat16 value) => SmallFloatConversion.ToUInt32(value.ToSingle(), ExactRounding.Mode.TowardZero);

    /// <summary>Truncates and saturates to long (NaN yields <see cref="long.MinValue"/>).</summary>
    public static explicit operator long(BFloat16 value) => CudaCalls.__double2ll_rz(value.ToSingle());

    /// <summary>Truncates and saturates to ulong (NaN yields 0x8000000000000000).</summary>
    public static explicit operator ulong(BFloat16 value) => CudaCalls.__double2ull_rz(value.ToSingle());

    /// <summary>Truncates and saturates to C's signed long, matching int on 4-byte platforms and long on 8-byte platforms.</summary>
    public static explicit operator CLong(BFloat16 value) => SmallFloatConversion.ToCLongRz(value.ToSingle());

    /// <summary>Truncates and saturates to C's unsigned long, matching uint on 4-byte platforms and ulong on 8-byte platforms.</summary>
    public static explicit operator CULong(BFloat16 value) => SmallFloatConversion.ToCULongRz(value.ToSingle());

    /// <summary>Returns the value unchanged.</summary>
    public static BFloat16 operator +(BFloat16 value) => value;

    /// <summary>Flips the sign bit without altering the remaining bits.</summary>
    public static BFloat16 operator -(BFloat16 value) => new((ushort)(value.Bits ^ SmallFloatConversion.BFloat16SignMask));

    /// <summary>Adds 1.0 rounded to nearest even.</summary>
    public static BFloat16 operator ++(BFloat16 value) => value + new BFloat16(SmallFloatConversion.BFloat16OneBits);

    /// <summary>Subtracts 1.0 rounded to nearest even.</summary>
    public static BFloat16 operator --(BFloat16 value) => value - new BFloat16(SmallFloatConversion.BFloat16OneBits);

    /// <summary>Adds two bfloat16 values rounded to nearest even.</summary>
    public static BFloat16 operator +(BFloat16 left, BFloat16 right) => FromSingle(left.ToSingle() + right.ToSingle());

    /// <summary>Subtracts two bfloat16 values rounded to nearest even.</summary>
    public static BFloat16 operator -(BFloat16 left, BFloat16 right) => FromSingle(left.ToSingle() - right.ToSingle());

    /// <summary>Multiplies two bfloat16 values rounded to nearest even.</summary>
    public static BFloat16 operator *(BFloat16 left, BFloat16 right) => FromSingle(left.ToSingle() * right.ToSingle());

    /// <summary>Divides two bfloat16 values rounded to nearest even.</summary>
    public static BFloat16 operator /(BFloat16 left, BFloat16 right) => FromSingle(left.ToSingle() / right.ToSingle());

    /// <summary>Ordered equality comparison: -0 equals +0 and NaN compares false.</summary>
    public static bool operator ==(BFloat16 left, BFloat16 right) => left.ToSingle() == right.ToSingle();

    /// <summary>Unordered inequality comparison: -0 equals +0 and NaN compares true.</summary>
    public static bool operator !=(BFloat16 left, BFloat16 right) => left.ToSingle() != right.ToSingle();

    /// <summary>Ordered less-than comparison.</summary>
    public static bool operator <(BFloat16 left, BFloat16 right) => left.ToSingle() < right.ToSingle();

    /// <summary>Ordered less-than-or-equal comparison.</summary>
    public static bool operator <=(BFloat16 left, BFloat16 right) => left.ToSingle() <= right.ToSingle();

    /// <summary>Ordered greater-than comparison.</summary>
    public static bool operator >(BFloat16 left, BFloat16 right) => left.ToSingle() > right.ToSingle();

    /// <summary>Ordered greater-than-or-equal comparison.</summary>
    public static bool operator >=(BFloat16 left, BFloat16 right) => left.ToSingle() >= right.ToSingle();

    /// <summary>Value equality following <see cref="Half"/>: NaN equals NaN and -0 equals +0.</summary>
    public bool Equals(BFloat16 other) => ToSingle().Equals(other.ToSingle());

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is BFloat16 other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode() => ToSingle().GetHashCode();

    /// <inheritdoc/>
    public override string ToString() => ToSingle().ToString(CultureInfo.CurrentCulture);

    internal static BFloat16 FromSingle(float value)
    {
        if (float.IsNaN(value))
        {
            return new BFloat16(SmallFloatConversion.BFloat16CanonicalNan);
        }

        var bits = BitConverter.SingleToUInt32Bits(value);
        var rounding = RoundBias + ((bits >> FloatToBFloat16Shift) & 1u);
        return new BFloat16((ushort)((bits + rounding) >> FloatToBFloat16Shift));
    }

    internal float ToSingle() => BitConverter.UInt32BitsToSingle((uint)Bits << FloatToBFloat16Shift);
}
