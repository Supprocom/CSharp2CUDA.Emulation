using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_tf32: 4 bytes aligned to 4, with the converting constructors and operators documented in CUDA Math API 13.5.</summary>
/// <remarks>
/// <para>
/// The internal 32-bit layout of TF32 is implementation-defined in CUDA (PTX ISA 9.5 §5.2.3; CUDA Programming Guide
/// 13.5 §5.4.11.2). This type stores a single-precision bit pattern with the low 13 fraction bits zero for finite
/// values (1 sign, 8 exponent, 10 fraction bits), and rounds ties to even (matching PTX <c>cvt.rn.tf32.f32</c> on
/// <c>sm_90+</c> and <c>struct __nv_tf32(float)</c>). It exposes no public data member.
/// </para>
/// <para>
/// Result: exact layout (4 bytes aligned to 4). Converting constructors perform a single round-to-nearest-even rounding
/// to 10 TF32 fraction bits without double rounding through <c>float</c>. Conversions to <c>float</c> and <c>double</c>
/// are exact; <c>Half</c> and <c>BFloat16</c> round nearest-even; <c>bool</c> returns <c>false</c> only for
/// <c>±0</c> (non-zero values including NaN return <c>true</c>). Integer conversions truncate finite values toward zero
/// and clamp out-of-range values to the target minimum/maximum; NaN yields <c>0</c> for 8/16/32-bit integer targets
/// and <c>0x8000000000000000</c> for 64-bit integer targets (undefined in CUDA; chosen to match PTX <c>cvt</c> and
/// <see cref="BFloat16"/>).
/// </para>
/// <para>
/// Source: CUDA Math API 13.5 §15.30 (<c>struct __nv_tf32</c>); PTX ISA 9.5 §§5.2.3, 9.7.10.24; CUDA Programming Guide
/// 13.5 §5.4.11.2; IEEE 754-2019.
/// </para>
/// </remarks>
[CudaName("__nv_tf32")]
[StructLayout(LayoutKind.Sequential, Size = 4)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public readonly record struct Tf32
{
    // UGG override: UGG7001
    // Why: these are the fixed exponent and fraction bit bounds of the TF32 format (1 sign, 8 exponent, 10 fraction bits); .NET has no TF32 type to read them from.
    private const int
        Tf32FractionBits = 10,
        Tf32PrecisionBits = Tf32FractionBits + 1,
        Tf32ExponentBias = 127,
        Tf32MinNormalExp = -126,
        Tf32MaxNormalExp = 127;

    private const int DiscardedBits = 13;
    private const int Tf32MinSubnormalExp = Tf32MinNormalExp - Tf32FractionBits;
    private const int FloatExponentShift = 23;
    private const uint SignMask = 1U << 31;
    private const uint MagnitudeMask = SignMask - 1U;
    private const uint InfinityBits = ((1U << 8) - 1U) << FloatExponentShift;
    private const uint QuietNanBits = InfinityBits | (1U << (FloatExponentShift - 1));

    internal readonly uint _bits;

    /// <summary>Initializes a TF32 value to positive zero.</summary>
    /// <remarks>
    /// <para>Result: exact (<c>+0</c>).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>__nv_tf32()</c>).</para>
    /// </remarks>
    public Tf32() => _bits = 0U;

    /// <summary>Converts a <see cref="Half"/> value to TF32 using round-to-nearest-even.</summary>
    /// <remarks>
    /// <para>Result: exact (every binary16 value fits TF32's 10 fraction bits and exponent range).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>__nv_tf32(__half)</c>).</para>
    /// </remarks>
    public Tf32(Half value) => _bits = BitConverter.SingleToUInt32Bits(CudaCalls.__float_to_tf32((float)value));

    /// <summary>Converts a <see cref="BFloat16"/> value to TF32 using round-to-nearest-even.</summary>
    /// <remarks>
    /// <para>Result: exact (every bfloat16 value fits TF32's 10 fraction bits and exponent range).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>__nv_tf32(__nv_bfloat16)</c>).</para>
    /// </remarks>
    public Tf32(BFloat16 value) => _bits = BitConverter.SingleToUInt32Bits(CudaCalls.__float_to_tf32(value.ToSingle()));

    /// <summary>Converts a <see cref="double"/> value to TF32 with a single round-to-nearest-even rounding.</summary>
    /// <remarks>
    /// <para>Result: within 1 ulp of TF32 (10 fraction bits, single RNE rounding); internal 32-bit layout is implementation-defined in CUDA.</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>__nv_tf32(double)</c>); PTX ISA 9.5 §§5.2.3, 9.7.10.24.</para>
    /// </remarks>
    public Tf32(double value) => _bits = RoundDoubleToTf32Bits(value);

    /// <summary>Converts a <see cref="float"/> value to TF32 using round-to-nearest-even.</summary>
    /// <remarks>
    /// <para>Result: within 1 ulp of TF32 (10 fraction bits, RNE per <c>sm_90+</c> <c>cvt.rn.tf32.f32</c>); internal 32-bit layout is implementation-defined in CUDA.</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>__nv_tf32(float)</c>); PTX ISA 9.5 §§5.2.3, 9.7.10.24.</para>
    /// </remarks>
    public Tf32(float value) => _bits = BitConverter.SingleToUInt32Bits(CudaCalls.__float_to_tf32(value));

    /// <summary>Converts a <see cref="short"/> value to TF32 using round-to-nearest-even.</summary>
    /// <remarks>
    /// <para>Result: single RNE rounding to 10 TF32 fraction bits.</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>__nv_tf32(short int)</c>).</para>
    /// </remarks>
    public Tf32(short value) => _bits = RoundInt64ToTf32Bits(value);

    /// <summary>Converts a <see cref="ushort"/> value to TF32 using round-to-nearest-even.</summary>
    /// <remarks>
    /// <para>Result: single RNE rounding to 10 TF32 fraction bits.</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>__nv_tf32(unsigned short int)</c>).</para>
    /// </remarks>
    public Tf32(ushort value) => _bits = RoundUInt64ToTf32Bits(0U, value);

    /// <summary>Converts an <see cref="int"/> value to TF32 with a single round-to-nearest-even rounding.</summary>
    /// <remarks>
    /// <para>Result: single RNE rounding to 10 TF32 fraction bits (no double rounding through <c>float</c>).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>__nv_tf32(int)</c>).</para>
    /// </remarks>
    public Tf32(int value) => _bits = RoundInt64ToTf32Bits(value);

    /// <summary>Converts a <see cref="uint"/> value to TF32 with a single round-to-nearest-even rounding.</summary>
    /// <remarks>
    /// <para>Result: single RNE rounding to 10 TF32 fraction bits (no double rounding through <c>float</c>).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>__nv_tf32(unsigned int)</c>).</para>
    /// </remarks>
    public Tf32(uint value) => _bits = RoundUInt64ToTf32Bits(0U, value);

    /// <summary>Converts a C <c>long</c> (<see cref="CLong"/>) value to TF32 with a single round-to-nearest-even rounding.</summary>
    /// <remarks>
    /// <para>Result: single RNE rounding to 10 TF32 fraction bits (no double rounding through <c>float</c>).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>__nv_tf32(long int)</c>).</para>
    /// </remarks>
    public Tf32(CLong value) => _bits = RoundInt64ToTf32Bits(value.Value);

    /// <summary>Converts a C <c>unsigned long</c> (<see cref="CULong"/>) value to TF32 with a single round-to-nearest-even rounding.</summary>
    /// <remarks>
    /// <para>Result: single RNE rounding to 10 TF32 fraction bits (no double rounding through <c>float</c>).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>__nv_tf32(unsigned long int)</c>).</para>
    /// </remarks>
    public Tf32(CULong value) => _bits = RoundUInt64ToTf32Bits(0U, value.Value);

    /// <summary>Converts a <see cref="long"/> value to TF32 with a single round-to-nearest-even rounding.</summary>
    /// <remarks>
    /// <para>Result: single RNE rounding to 10 TF32 fraction bits (no double rounding through <c>float</c>).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>__nv_tf32(long long int)</c>).</para>
    /// </remarks>
    public Tf32(long value) => _bits = RoundInt64ToTf32Bits(value);

    /// <summary>Converts a <see cref="ulong"/> value to TF32 with a single round-to-nearest-even rounding.</summary>
    /// <remarks>
    /// <para>Result: single RNE rounding to 10 TF32 fraction bits (no double rounding through <c>float</c>).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>__nv_tf32(unsigned long long int)</c>).</para>
    /// </remarks>
    public Tf32(ulong value) => _bits = RoundUInt64ToTf32Bits(0U, value);

    /// <summary>Converts a TF32 value to <see cref="Half"/> using round-to-nearest-even.</summary>
    /// <remarks>
    /// <para>Result: exact IEEE 754 conversion of the represented value to binary16 (RNE).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator __half()</c>).</para>
    /// </remarks>
    [CudaName("operator __half")]
    public static explicit operator Half(Tf32 value) => (Half)(float)value;

    /// <summary>Converts a TF32 value to <see cref="BFloat16"/> using round-to-nearest-even.</summary>
    /// <remarks>
    /// <para>Result: exact IEEE 754-style RNE conversion of the represented value to bfloat16.</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator __nv_bfloat16()</c>).</para>
    /// </remarks>
    [CudaName("operator __nv_bfloat16")]
    public static explicit operator BFloat16(Tf32 value) => BFloat16.FromSingle((float)value);

    /// <summary>Converts a TF32 value to <see cref="bool"/> (<c>false</c> for <c>±0</c>, <c>true</c> otherwise including NaN).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator bool()</c>).</para>
    /// </remarks>
    [CudaName("operator bool")]
    public static explicit operator bool(Tf32 value) => (value._bits & MagnitudeMask) != 0U;

    /// <summary>Converts a TF32 value to <see cref="double"/> exactly.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator double()</c>).</para>
    /// </remarks>
    [CudaName("operator double")]
    public static explicit operator double(Tf32 value) => BitConverter.UInt32BitsToSingle(value._bits);

    /// <summary>Converts a TF32 value to <see cref="float"/> exactly.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator float()</c>).</para>
    /// </remarks>
    [CudaName("operator float")]
    public static explicit operator float(Tf32 value) => BitConverter.UInt32BitsToSingle(value._bits);

    /// <summary>Converts a TF32 value to <see cref="sbyte"/>, truncating toward zero.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values in range; clamps out-of-range values; NaN yields <c>0</c> (undefined in CUDA).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator signed char()</c>).</para>
    /// </remarks>
    [CudaName("operator signed char")]
    public static explicit operator sbyte(Tf32 value) => (sbyte)ConvertToInt32(value, sbyte.MinValue, sbyte.MaxValue);

    /// <summary>Converts a TF32 value to <see cref="byte"/>, truncating toward zero.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values in range; clamps out-of-range values; NaN yields <c>0</c> (undefined in CUDA).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator unsigned char()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned char")]
    public static explicit operator byte(Tf32 value) => (byte)ConvertToUInt32(value, byte.MaxValue);

    /// <summary>Converts a TF32 value to <see cref="short"/>, truncating toward zero.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values in range; clamps out-of-range values; NaN yields <c>0</c> (undefined in CUDA).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator short int()</c>).</para>
    /// </remarks>
    [CudaName("operator short")]
    public static explicit operator short(Tf32 value) => (short)ConvertToInt32(value, short.MinValue, short.MaxValue);

    /// <summary>Converts a TF32 value to <see cref="ushort"/>, truncating toward zero.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values in range; clamps out-of-range values; NaN yields <c>0</c> (undefined in CUDA).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator unsigned short int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned short")]
    public static explicit operator ushort(Tf32 value) => (ushort)ConvertToUInt32(value, ushort.MaxValue);

    /// <summary>Converts a TF32 value to <see cref="int"/>, truncating toward zero.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values in range; clamps out-of-range values; NaN yields <c>0</c> (undefined in CUDA).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator int()</c>).</para>
    /// </remarks>
    [CudaName("operator int")]
    public static explicit operator int(Tf32 value) => ConvertToInt32(value, int.MinValue, int.MaxValue);

    /// <summary>Converts a TF32 value to <see cref="uint"/>, truncating toward zero.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values in range; clamps out-of-range values; NaN yields <c>0</c> (undefined in CUDA).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator unsigned int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned int")]
    public static explicit operator uint(Tf32 value) => ConvertToUInt32(value, uint.MaxValue);

    /// <summary>Converts a TF32 value to C <c>long</c> (<see cref="CLong"/>), truncating toward zero.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values in range; clamps out-of-range values; NaN yields <c>0</c> on 32-bit platforms and <c>0x8000000000000000</c> on 64-bit platforms (undefined in CUDA).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator long int()</c>).</para>
    /// </remarks>
    [CudaName("operator long")]
    public static explicit operator CLong(Tf32 value) =>
        Unsafe.SizeOf<CLong>() == sizeof(int)
            ? new CLong(ConvertToInt32(value, int.MinValue, int.MaxValue))
            : new CLong((nint)CudaCalls.__double2ll_rz((double)value));

    /// <summary>Converts a TF32 value to C <c>unsigned long</c> (<see cref="CULong"/>), truncating toward zero.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values in range; clamps out-of-range values; NaN yields <c>0</c> on 32-bit platforms and <c>0x8000000000000000</c> on 64-bit platforms (undefined in CUDA).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator unsigned long int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned long")]
    public static explicit operator CULong(Tf32 value) =>
        Unsafe.SizeOf<CULong>() == sizeof(int)
            ? new CULong(ConvertToUInt32(value, uint.MaxValue))
            : new CULong((nuint)CudaCalls.__double2ull_rz((double)value));

    /// <summary>Converts a TF32 value to <see cref="long"/>, truncating toward zero.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values in range; clamps out-of-range values; NaN yields <c>0x8000000000000000</c> (undefined in CUDA).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator long long int()</c>).</para>
    /// </remarks>
    [CudaName("operator long long")]
    public static explicit operator long(Tf32 value) => CudaCalls.__double2ll_rz((double)value);

    /// <summary>Converts a TF32 value to <see cref="ulong"/>, truncating toward zero.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values in range; clamps out-of-range values; NaN yields <c>0x8000000000000000</c> (undefined in CUDA).</para>
    /// <para>Source: CUDA Math API 13.5 §15.30 (<c>operator unsigned long long int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned long long")]
    public static explicit operator ulong(Tf32 value) => CudaCalls.__double2ull_rz((double)value);

    private static uint RoundDoubleToTf32Bits(double value)
    {
        if (!double.IsFinite(value))
        {
            return double.IsNaN(value) ? QuietNanBits : (double.IsNegative(value) ? SignMask : 0U) | InfinityBits;
        }

        var (negative, sig, exp) = ExactRounding.Split(value);
        var sign = negative ? SignMask : 0U;
        if (sig == 0UL)
        {
            return sign;
        }

        var bitLength = 64 - BitOperations.LeadingZeroCount(sig);
        var msbExp = exp + bitLength - 1;
        if (msbExp > Tf32MaxNormalExp)
        {
            return sign | InfinityBits;
        }

        var quantum = Math.Max(msbExp - Tf32FractionBits, Tf32MinSubnormalExp);
        var shift = quantum - exp;
        if (shift > bitLength)
        {
            // Strictly below half the smallest TF32 subnormal (2^-137).
            return sign;
        }

        var kept = sig >> shift;
        var half = ((sig >> (shift - 1)) & 1UL) != 0UL;
        var rest = (sig & ((1UL << (shift - 1)) - 1UL)) != 0UL;
        return PackRounded(sign, msbExp, kept, half, rest);
    }

    private static uint RoundInt64ToTf32Bits(long value)
    {
        if (value < 0)
        {
            return RoundUInt64ToTf32Bits(SignMask, unchecked((ulong)-value));
        }

        return RoundUInt64ToTf32Bits(0U, (ulong)value);
    }

    private static uint RoundUInt64ToTf32Bits(uint sign, ulong magnitude)
    {
        if (magnitude == 0UL)
        {
            return sign;
        }

        var bitLength = 64 - BitOperations.LeadingZeroCount(magnitude);
        var exp = bitLength - 1;
        if (bitLength <= Tf32PrecisionBits)
        {
            return PackRounded(sign, exp, magnitude << (Tf32PrecisionBits - bitLength), half: false, rest: false);
        }

        var shift = bitLength - Tf32PrecisionBits;
        var kept = magnitude >> shift;
        var half = ((magnitude >> (shift - 1)) & 1UL) != 0UL;
        var rest = (magnitude & ((1UL << (shift - 1)) - 1UL)) != 0UL;
        return PackRounded(sign, exp, kept, half, rest);
    }

    private static uint PackRounded(uint sign, int exp, ulong kept, bool half, bool rest)
    {
        if (half && (rest || (kept & 1UL) != 0UL))
        {
            kept++;
        }

        if (exp < Tf32MinNormalExp)
        {
            // A carry from the largest subnormal produces (1 << 10) << 13, which is the smallest normal encoding.
            return sign | ((uint)kept << DiscardedBits);
        }

        var normalCarry = 1UL << Tf32PrecisionBits;
        var hiddenBit = 1UL << Tf32FractionBits;
        if (kept == normalCarry)
        {
            exp++;
            kept = hiddenBit;
        }

        if (exp > Tf32MaxNormalExp)
        {
            return sign | InfinityBits;
        }

        return sign | ((uint)(exp + Tf32ExponentBias) << FloatExponentShift) | ((uint)(kept - hiddenBit) << DiscardedBits);
    }

    private static int ConvertToInt32(Tf32 value, int min, int max) =>
        Math.Clamp(CudaFloat.__float2int_rz((float)value), min, max);

    private static uint ConvertToUInt32(Tf32 value, uint max) =>
        Math.Min(CudaFloat.__float2uint_rz((float)value), max);
}
