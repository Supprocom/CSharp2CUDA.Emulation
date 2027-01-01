using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_fp8_e8m0: unsigned 8-bit scale format (8 exponent bits, 0 fraction bits, bias 127, no zero), 1 byte aligned to 1.</summary>
/// <remarks>
/// <para>Result: exact layout (1 byte aligned to 1). Converting constructors discard sign, round up toward the next power of two (<c>cudaRoundPosInf</c>), map zero to <c>0x00</c> (<c>2^-127</c>), saturate above <c>2^127</c> to <c>0xFE</c>, and encode NaN as <c>0xFF</c>. Integer conversions truncate toward zero and clamp out-of-range values; NaN yields 0 for 8/16/32-bit targets and 0x8000000000000000 for 64-bit targets.</para>
/// <para>Source: CUDA Math API 13.5 §15.17 (<c>struct __nv_fp8_e8m0</c>); PTX ISA 9.5 §§5.2.3, 9.7.10.24; OCP MX v1.0 §5.4.1.</para>
/// </remarks>
[CudaName("__nv_fp8_e8m0")]
[StructLayout(LayoutKind.Sequential, Size = 1)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public readonly struct Fp8E8M0
{
    internal readonly byte _bits;

    /// <summary>Initializes an E8M0 value to <c>0x00</c> (<c>2^-127</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>__nv_fp8_e8m0()</c>).</para>
    /// </remarks>
    public Fp8E8M0() => _bits = 0;

    /// <summary>Converts a <see cref="BFloat16"/> value to E8M0 rounding magnitude up to a power of two with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>__nv_fp8_e8m0(__nv_bfloat16)</c>).</para>
    /// </remarks>
    public Fp8E8M0(BFloat16 f) => _bits = SmallFloatEncoding.EncodeDoubleToE8M0(f.ToSingle(), true, cudaRoundMode.cudaRoundPosInf);

    /// <summary>Converts a <see cref="Half"/> value to E8M0 rounding magnitude up to a power of two with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>__nv_fp8_e8m0(__half)</c>).</para>
    /// </remarks>
    public Fp8E8M0(Half f) => _bits = SmallFloatEncoding.EncodeDoubleToE8M0((double)f, true, cudaRoundMode.cudaRoundPosInf);

    /// <summary>Converts a <see cref="float"/> value to E8M0 rounding magnitude up to a power of two with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>__nv_fp8_e8m0(float)</c>).</para>
    /// </remarks>
    public Fp8E8M0(float f) => _bits = SmallFloatEncoding.EncodeDoubleToE8M0(f, true, cudaRoundMode.cudaRoundPosInf);

    /// <summary>Converts a <see cref="double"/> value to E8M0 rounding magnitude up to a power of two with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value (no intermediate float rounding).</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>__nv_fp8_e8m0(double)</c>).</para>
    /// </remarks>
    public Fp8E8M0(double f) => _bits = SmallFloatEncoding.EncodeDoubleToE8M0(f, true, cudaRoundMode.cudaRoundPosInf);

    /// <summary>Converts a <see cref="short"/> value to E8M0 rounding magnitude up to a power of two with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>__nv_fp8_e8m0(short int)</c>).</para>
    /// </remarks>
    public Fp8E8M0(short val) => _bits = SmallFloatEncoding.EncodeInt64ToE8M0(val, true, cudaRoundMode.cudaRoundPosInf);

    /// <summary>Converts a <see cref="ushort"/> value to E8M0 rounding magnitude up to a power of two with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>__nv_fp8_e8m0(unsigned short int)</c>).</para>
    /// </remarks>
    public Fp8E8M0(ushort val) => _bits = SmallFloatEncoding.EncodeUInt64ToE8M0(val, true, cudaRoundMode.cudaRoundPosInf);

    /// <summary>Converts an <see cref="int"/> value to E8M0 rounding magnitude up to a power of two with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>__nv_fp8_e8m0(int)</c>).</para>
    /// </remarks>
    public Fp8E8M0(int val) => _bits = SmallFloatEncoding.EncodeInt64ToE8M0(val, true, cudaRoundMode.cudaRoundPosInf);

    /// <summary>Converts a <see cref="uint"/> value to E8M0 rounding magnitude up to a power of two with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>__nv_fp8_e8m0(unsigned int)</c>).</para>
    /// </remarks>
    public Fp8E8M0(uint val) => _bits = SmallFloatEncoding.EncodeUInt64ToE8M0(val, true, cudaRoundMode.cudaRoundPosInf);

    /// <summary>Converts a C <c>long</c> (<see cref="CLong"/>) value to E8M0 rounding magnitude up to a power of two with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>__nv_fp8_e8m0(long int)</c>).</para>
    /// </remarks>
    public Fp8E8M0(CLong val) => _bits = SmallFloatEncoding.EncodeInt64ToE8M0(val.Value, true, cudaRoundMode.cudaRoundPosInf);

    /// <summary>Converts a C <c>unsigned long</c> (<see cref="CULong"/>) value to E8M0 rounding magnitude up to a power of two with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>__nv_fp8_e8m0(unsigned long int)</c>).</para>
    /// </remarks>
    public Fp8E8M0(CULong val) => _bits = SmallFloatEncoding.EncodeUInt64ToE8M0(val.Value, true, cudaRoundMode.cudaRoundPosInf);

    /// <summary>Converts a <see cref="long"/> value to E8M0 rounding magnitude up to a power of two with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value (no intermediate float rounding).</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>__nv_fp8_e8m0(long long int)</c>).</para>
    /// </remarks>
    public Fp8E8M0(long val) => _bits = SmallFloatEncoding.EncodeInt64ToE8M0(val, true, cudaRoundMode.cudaRoundPosInf);

    /// <summary>Converts a <see cref="ulong"/> value to E8M0 rounding magnitude up to a power of two with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value (no intermediate float rounding).</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>__nv_fp8_e8m0(unsigned long long int)</c>).</para>
    /// </remarks>
    public Fp8E8M0(ulong val) => _bits = SmallFloatEncoding.EncodeUInt64ToE8M0(val, true, cudaRoundMode.cudaRoundPosInf);

    /// <summary>Converts an E8M0 value to <see cref="Half"/> using nearest-even rounding.</summary>
    /// <remarks>
    /// <para>Result: rounded nearest-even (values below <c>2^-24</c> yield 0; <c>2^16</c> and above yield <c>+inf</c>); NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator __half()</c>).</para>
    /// </remarks>
    [CudaName("operator __half")]
    public static explicit operator Half(Fp8E8M0 v) => (Half)SmallFloatEncoding.DecodeE8M0ToDouble(v._bits);

    /// <summary>Converts an E8M0 value to <see cref="BFloat16"/> exactly.</summary>
    /// <remarks>
    /// <para>Result: exact for all finite codes (<c>0x00</c> gives <c>0x0040</c>); NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator __nv_bfloat16()</c>).</para>
    /// </remarks>
    [CudaName("operator __nv_bfloat16")]
    public static explicit operator BFloat16(Fp8E8M0 v) => SmallFloatConversion.DoubleToBFloat16(SmallFloatEncoding.DecodeE8M0ToDouble(v._bits));

    /// <summary>Converts an E8M0 value to <see cref="bool"/> (always <c>true</c>, because E8M0 has no zero encoding).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator bool()</c>).</para>
    /// </remarks>
    [CudaName("operator bool")]
    public static explicit operator bool(Fp8E8M0 v) => true;

    /// <summary>Converts an E8M0 value to <see cref="sbyte"/> (combines C++ <c>char</c> and <c>signed char</c> operators).</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator char()</c>, <c>operator signed char()</c>).</para>
    /// </remarks>
    [CudaName("operator signed char")]
    public static explicit operator sbyte(Fp8E8M0 v) => SmallFloatConversion.ToSByte(SmallFloatEncoding.DecodeE8M0ToDouble(v._bits), ExactRounding.Mode.TowardZero);

    /// <summary>Converts an E8M0 value to <see cref="byte"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator unsigned char()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned char")]
    public static explicit operator byte(Fp8E8M0 v) => SmallFloatConversion.ToByte(SmallFloatEncoding.DecodeE8M0ToDouble(v._bits), ExactRounding.Mode.TowardZero);

    /// <summary>Converts an E8M0 value to <see cref="short"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator short int()</c>).</para>
    /// </remarks>
    [CudaName("operator short")]
    public static explicit operator short(Fp8E8M0 v) => SmallFloatConversion.ToInt16(SmallFloatEncoding.DecodeE8M0ToDouble(v._bits), ExactRounding.Mode.TowardZero);

    /// <summary>Converts an E8M0 value to <see cref="ushort"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator unsigned short int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned short")]
    public static explicit operator ushort(Fp8E8M0 v) => SmallFloatConversion.ToUInt16(SmallFloatEncoding.DecodeE8M0ToDouble(v._bits), ExactRounding.Mode.TowardZero);

    /// <summary>Converts an E8M0 value to <see cref="int"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator int()</c>).</para>
    /// </remarks>
    [CudaName("operator int")]
    public static explicit operator int(Fp8E8M0 v) => SmallFloatConversion.ToInt32(SmallFloatEncoding.DecodeE8M0ToDouble(v._bits), ExactRounding.Mode.TowardZero);

    /// <summary>Converts an E8M0 value to <see cref="uint"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator unsigned int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned int")]
    public static explicit operator uint(Fp8E8M0 v) => SmallFloatConversion.ToUInt32(SmallFloatEncoding.DecodeE8M0ToDouble(v._bits), ExactRounding.Mode.TowardZero);

    /// <summary>Converts an E8M0 value to C <c>long</c> (<see cref="CLong"/>).</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0 when 32-bit and <c>0x8000000000000000</c> when 64-bit.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator long int()</c>).</para>
    /// </remarks>
    [CudaName("operator long")]
    public static explicit operator CLong(Fp8E8M0 v) => SmallFloatConversion.ToCLongRz(SmallFloatEncoding.DecodeE8M0ToDouble(v._bits));

    /// <summary>Converts an E8M0 value to C <c>unsigned long</c> (<see cref="CULong"/>).</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0 when 32-bit and <c>0x8000000000000000</c> when 64-bit.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator unsigned long int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned long")]
    public static explicit operator CULong(Fp8E8M0 v) => SmallFloatConversion.ToCULongRz(SmallFloatEncoding.DecodeE8M0ToDouble(v._bits));

    /// <summary>Converts an E8M0 value to <see cref="long"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields <c>0x8000000000000000</c>.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator long long int()</c>).</para>
    /// </remarks>
    [CudaName("operator long long")]
    public static explicit operator long(Fp8E8M0 v) => CudaCalls.__double2ll_rz(SmallFloatEncoding.DecodeE8M0ToDouble(v._bits));

    /// <summary>Converts an E8M0 value to <see cref="ulong"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields <c>0x8000000000000000</c>.</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator unsigned long long int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned long long")]
    public static explicit operator ulong(Fp8E8M0 v) => CudaCalls.__double2ull_rz(SmallFloatEncoding.DecodeE8M0ToDouble(v._bits));

    /// <summary>Converts an E8M0 value to <see cref="float"/> exactly.</summary>
    /// <remarks>
    /// <para>Result: exact for all finite codes; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator float()</c>).</para>
    /// </remarks>
    [CudaName("operator float")]
    public static explicit operator float(Fp8E8M0 v) => (float)SmallFloatEncoding.DecodeE8M0ToDouble(v._bits);

    /// <summary>Converts an E8M0 value to <see cref="double"/> exactly.</summary>
    /// <remarks>
    /// <para>Result: exact for all finite codes; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5 §15.17 (<c>operator double()</c>).</para>
    /// </remarks>
    [CudaName("operator double")]
    public static explicit operator double(Fp8E8M0 v) => SmallFloatEncoding.DecodeE8M0ToDouble(v._bits);
}
