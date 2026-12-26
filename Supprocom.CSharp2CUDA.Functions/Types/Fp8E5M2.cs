using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_fp8_e5m2: signed 8-bit floating-point type (5 exponent bits, 2 fraction bits, bias 15), 1 byte aligned to 1.</summary>
/// <remarks>
/// <para>Result: exact layout (1 byte aligned to 1). Converting constructors round nearest-even and saturate to ±57344 (infinities saturate); NaN encodes as 0x7F. Integer conversions truncate toward zero and clamp out-of-range values; NaN yields 0 for 8/16/32-bit targets and 0x8000000000000000 for 64-bit targets.</para>
/// <para>Source: CUDA Math API 13.5 §15.15 (<c>struct __nv_fp8_e5m2</c>); PTX ISA 9.5 §§5.2.3, 9.7.10.24; OCP OFP8 Rev 1.1 §5.1.</para>
/// </remarks>
[CudaName("__nv_fp8_e5m2")]
[StructLayout(LayoutKind.Sequential, Size = 1)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public readonly record struct Fp8E5M2
{
    private const byte MagnitudeMask = 0x7F;

    internal readonly byte _bits;

    /// <summary>Initializes an E5M2 value to positive zero (<c>0x00</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>__nv_fp8_e5m2()</c>).</para>
    /// </remarks>
    public Fp8E5M2() => _bits = 0;

    /// <summary>Converts a <see cref="BFloat16"/> value to E5M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>__nv_fp8_e5m2(__nv_bfloat16)</c>).</para>
    /// </remarks>
    public Fp8E5M2(BFloat16 f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E5M2, f.ToSingle(), true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="Half"/> value to E5M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>__nv_fp8_e5m2(__half)</c>).</para>
    /// </remarks>
    public Fp8E5M2(Half f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E5M2, (double)f, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="float"/> value to E5M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>__nv_fp8_e5m2(float)</c>).</para>
    /// </remarks>
    public Fp8E5M2(float f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E5M2, f, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="double"/> value to E5M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value (no intermediate float rounding).</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>__nv_fp8_e5m2(double)</c>).</para>
    /// </remarks>
    public Fp8E5M2(double f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E5M2, f, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="short"/> value to E5M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>__nv_fp8_e5m2(short int)</c>).</para>
    /// </remarks>
    public Fp8E5M2(short val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.E5M2, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="ushort"/> value to E5M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>__nv_fp8_e5m2(unsigned short int)</c>).</para>
    /// </remarks>
    public Fp8E5M2(ushort val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.E5M2, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts an <see cref="int"/> value to E5M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>__nv_fp8_e5m2(int)</c>).</para>
    /// </remarks>
    public Fp8E5M2(int val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.E5M2, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="uint"/> value to E5M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>__nv_fp8_e5m2(unsigned int)</c>).</para>
    /// </remarks>
    public Fp8E5M2(uint val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.E5M2, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a C <c>long</c> (<see cref="CLong"/>) value to E5M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>__nv_fp8_e5m2(long int)</c>).</para>
    /// </remarks>
    public Fp8E5M2(CLong val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.E5M2, val.Value, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a C <c>unsigned long</c> (<see cref="CULong"/>) value to E5M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>__nv_fp8_e5m2(unsigned long int)</c>).</para>
    /// </remarks>
    public Fp8E5M2(CULong val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.E5M2, val.Value, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="long"/> value to E5M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>__nv_fp8_e5m2(long long int)</c>).</para>
    /// </remarks>
    public Fp8E5M2(long val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.E5M2, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="ulong"/> value to E5M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>__nv_fp8_e5m2(unsigned long long int)</c>).</para>
    /// </remarks>
    public Fp8E5M2(ulong val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.E5M2, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts an E5M2 value to <see cref="Half"/> exactly.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values and infinities; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator __half()</c>).</para>
    /// </remarks>
    [CudaName("operator __half")]
    public static explicit operator Half(Fp8E5M2 v) => (Half)SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits);

    /// <summary>Converts an E5M2 value to <see cref="BFloat16"/> exactly.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values and infinities; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator __nv_bfloat16()</c>).</para>
    /// </remarks>
    [CudaName("operator __nv_bfloat16")]
    public static explicit operator BFloat16(Fp8E5M2 v) => SmallFloatRounding.DoubleToBFloat16(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits));

    /// <summary>Converts an E5M2 value to <see cref="bool"/> (<c>false</c> only for <c>±0</c>; NaN yields <c>true</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator bool()</c>).</para>
    /// </remarks>
    [CudaName("operator bool")]
    public static explicit operator bool(Fp8E5M2 v) => (v._bits & MagnitudeMask) != 0;

    /// <summary>Converts an E5M2 value to <see cref="sbyte"/> (combines C++ <c>char</c> and <c>signed char</c> operators).</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator char()</c>, <c>operator signed char()</c>).</para>
    /// </remarks>
    [CudaName("operator signed char")]
    public static explicit operator sbyte(Fp8E5M2 v) => SmallFloatRounding.ToSByteRz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits));

    /// <summary>Converts an E5M2 value to <see cref="byte"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator unsigned char()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned char")]
    public static explicit operator byte(Fp8E5M2 v) => SmallFloatRounding.ToByteRz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits));

    /// <summary>Converts an E5M2 value to <see cref="short"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator short int()</c>).</para>
    /// </remarks>
    [CudaName("operator short")]
    public static explicit operator short(Fp8E5M2 v) => SmallFloatRounding.ToInt16Rz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits));

    /// <summary>Converts an E5M2 value to <see cref="ushort"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator unsigned short int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned short")]
    public static explicit operator ushort(Fp8E5M2 v) => SmallFloatRounding.ToUInt16Rz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits));

    /// <summary>Converts an E5M2 value to <see cref="int"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator int()</c>).</para>
    /// </remarks>
    [CudaName("operator int")]
    public static explicit operator int(Fp8E5M2 v) => SmallFloatRounding.ToInt32Rz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits));

    /// <summary>Converts an E5M2 value to <see cref="uint"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator unsigned int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned int")]
    public static explicit operator uint(Fp8E5M2 v) => SmallFloatRounding.ToUInt32Rz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits));

    /// <summary>Converts an E5M2 value to C <c>long</c> (<see cref="CLong"/>).</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0 when 32-bit and <c>0x8000000000000000</c> when 64-bit.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator long int()</c>).</para>
    /// </remarks>
    [CudaName("operator long")]
    public static explicit operator CLong(Fp8E5M2 v) => SmallFloatRounding.ToCLongRz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits));

    /// <summary>Converts an E5M2 value to C <c>unsigned long</c> (<see cref="CULong"/>).</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0 when 32-bit and <c>0x8000000000000000</c> when 64-bit.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator unsigned long int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned long")]
    public static explicit operator CULong(Fp8E5M2 v) => SmallFloatRounding.ToCULongRz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits));

    /// <summary>Converts an E5M2 value to <see cref="long"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields <c>0x8000000000000000</c>.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator long long int()</c>).</para>
    /// </remarks>
    [CudaName("operator long long")]
    public static explicit operator long(Fp8E5M2 v) => SmallFloatRounding.ToInt64Rz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits));

    /// <summary>Converts an E5M2 value to <see cref="ulong"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields <c>0x8000000000000000</c>.</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator unsigned long long int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned long long")]
    public static explicit operator ulong(Fp8E5M2 v) => SmallFloatRounding.ToUInt64Rz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits));

    /// <summary>Converts an E5M2 value to <see cref="float"/> exactly.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values and infinities; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator float()</c>).</para>
    /// </remarks>
    [CudaName("operator float")]
    public static explicit operator float(Fp8E5M2 v) => (float)SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits);

    /// <summary>Converts an E5M2 value to <see cref="double"/> exactly.</summary>
    /// <remarks>
    /// <para>Result: exact for finite values and infinities; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5 §15.15 (<c>operator double()</c>).</para>
    /// </remarks>
    [CudaName("operator double")]
    public static explicit operator double(Fp8E5M2 v) => SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E5M2, v._bits);
}
