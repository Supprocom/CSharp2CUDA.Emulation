using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_fp8_ue5m3: unsigned 8-bit floating-point type (5 exponent bits, 3 fraction bits, bias 15, no sign bit), 1 byte aligned to 1.</summary>
/// <remarks>
/// <para>Result: exact layout (1 byte aligned to 1). Converting constructors discard sign first, round nearest-even, saturate above 114688 to <c>0xFE</c>, and encode NaN as <c>0xFF</c>. Integer conversions truncate toward zero and clamp out-of-range values; NaN yields 0 for 8/16/32-bit targets and 0x8000000000000000 for 64-bit targets.</para>
/// <para>Source: CUDA Math API 13.5 §15.21 (<c>struct __nv_fp8_ue5m3</c>); CUDA Tile C++ API Ref 13.5 <c>general_principles.html</c> (lines 215–237); PTX ISA 9.5 §§5.2.3, 9.7.10.24.</para>
/// </remarks>
[CudaName("__nv_fp8_ue5m3")]
[StructLayout(LayoutKind.Sequential, Size = 1)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public readonly record struct Fp8UE5M3
{
    internal readonly byte _bits;

    /// <summary>Initializes a UE5M3 value to zero (<c>0x00</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>__nv_fp8_ue5m3()</c>).</para>
    /// </remarks>
    public Fp8UE5M3() => _bits = 0;

    /// <summary>Converts a <see cref="BFloat16"/> value to UE5M3 discarding sign, rounding nearest-even with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input magnitude.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>__nv_fp8_ue5m3(__nv_bfloat16)</c>).</para>
    /// </remarks>
    public Fp8UE5M3(BFloat16 f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, f.ToSingle(), true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="Half"/> value to UE5M3 discarding sign, rounding nearest-even with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input magnitude.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>__nv_fp8_ue5m3(__half)</c>).</para>
    /// </remarks>
    public Fp8UE5M3(Half f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, (double)f, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="float"/> value to UE5M3 discarding sign, rounding nearest-even with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input magnitude.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>__nv_fp8_ue5m3(float)</c>).</para>
    /// </remarks>
    public Fp8UE5M3(float f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, f, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="double"/> value to UE5M3 discarding sign, rounding nearest-even with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input magnitude (no intermediate float rounding).</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>__nv_fp8_ue5m3(double)</c>).</para>
    /// </remarks>
    public Fp8UE5M3(double f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, f, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="short"/> value to UE5M3 discarding sign, rounding nearest-even with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer magnitude.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>__nv_fp8_ue5m3(short int)</c>).</para>
    /// </remarks>
    public Fp8UE5M3(short val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.UE5M3, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="ushort"/> value to UE5M3 rounding nearest-even with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>__nv_fp8_ue5m3(unsigned short int)</c>).</para>
    /// </remarks>
    public Fp8UE5M3(ushort val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.UE5M3, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts an <see cref="int"/> value to UE5M3 discarding sign, rounding nearest-even with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer magnitude.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>__nv_fp8_ue5m3(int)</c>).</para>
    /// </remarks>
    public Fp8UE5M3(int val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.UE5M3, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="uint"/> value to UE5M3 rounding nearest-even with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>__nv_fp8_ue5m3(unsigned int)</c>).</para>
    /// </remarks>
    public Fp8UE5M3(uint val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.UE5M3, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a C <c>long</c> (<see cref="CLong"/>) value to UE5M3 discarding sign, rounding nearest-even with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer magnitude.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>__nv_fp8_ue5m3(long int)</c>).</para>
    /// </remarks>
    public Fp8UE5M3(CLong val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.UE5M3, val.Value, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a C <c>unsigned long</c> (<see cref="CULong"/>) value to UE5M3 rounding nearest-even with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>__nv_fp8_ue5m3(unsigned long int)</c>).</para>
    /// </remarks>
    public Fp8UE5M3(CULong val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.UE5M3, val.Value, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="long"/> value to UE5M3 discarding sign, rounding nearest-even with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer magnitude.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>__nv_fp8_ue5m3(long long int)</c>).</para>
    /// </remarks>
    public Fp8UE5M3(long val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.UE5M3, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="ulong"/> value to UE5M3 rounding nearest-even with saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>__nv_fp8_ue5m3(unsigned long long int)</c>).</para>
    /// </remarks>
    public Fp8UE5M3(ulong val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.UE5M3, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a UE5M3 value to <see cref="Half"/> using nearest-even rounding.</summary>
    /// <remarks>
    /// <para>Result: exact below 65520; values ≥ 65520 yield <c>+inf</c> (<c>0x7C00</c>); NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator __half()</c>).</para>
    /// </remarks>
    [CudaName("operator __half")]
    public static explicit operator Half(Fp8UE5M3 v) => (Half)SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits);

    /// <summary>Converts a UE5M3 value to <see cref="BFloat16"/> exactly.</summary>
    /// <remarks>
    /// <para>Result: exact for all finite values; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator __nv_bfloat16()</c>).</para>
    /// </remarks>
    [CudaName("operator __nv_bfloat16")]
    public static explicit operator BFloat16(Fp8UE5M3 v) => SmallFloatRounding.DoubleToBFloat16(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits));

    /// <summary>Converts a UE5M3 value to <see cref="bool"/> (<c>false</c> only for <c>0x00</c>; NaN yields <c>true</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator bool()</c>).</para>
    /// </remarks>
    [CudaName("operator bool")]
    public static explicit operator bool(Fp8UE5M3 v) => v._bits != 0;

    /// <summary>Converts a UE5M3 value to <see cref="sbyte"/> (combines C++ <c>char</c> and <c>signed char</c> operators).</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator char()</c>, <c>operator signed char()</c>).</para>
    /// </remarks>
    [CudaName("operator signed char")]
    public static explicit operator sbyte(Fp8UE5M3 v) => SmallFloatRounding.ToSByteRz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits));

    /// <summary>Converts a UE5M3 value to <see cref="byte"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator unsigned char()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned char")]
    public static explicit operator byte(Fp8UE5M3 v) => SmallFloatRounding.ToByteRz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits));

    /// <summary>Converts a UE5M3 value to <see cref="short"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator short int()</c>).</para>
    /// </remarks>
    [CudaName("operator short")]
    public static explicit operator short(Fp8UE5M3 v) => SmallFloatRounding.ToInt16Rz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits));

    /// <summary>Converts a UE5M3 value to <see cref="ushort"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator unsigned short int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned short")]
    public static explicit operator ushort(Fp8UE5M3 v) => SmallFloatRounding.ToUInt16Rz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits));

    /// <summary>Converts a UE5M3 value to <see cref="int"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator int()</c>).</para>
    /// </remarks>
    [CudaName("operator int")]
    public static explicit operator int(Fp8UE5M3 v) => SmallFloatRounding.ToInt32Rz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits));

    /// <summary>Converts a UE5M3 value to <see cref="uint"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator unsigned int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned int")]
    public static explicit operator uint(Fp8UE5M3 v) => SmallFloatRounding.ToUInt32Rz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits));

    /// <summary>Converts a UE5M3 value to C <c>long</c> (<see cref="CLong"/>).</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0 when 32-bit and <c>0x8000000000000000</c> when 64-bit.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator long int()</c>).</para>
    /// </remarks>
    [CudaName("operator long")]
    public static explicit operator CLong(Fp8UE5M3 v) => SmallFloatRounding.ToCLongRz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits));

    /// <summary>Converts a UE5M3 value to C <c>unsigned long</c> (<see cref="CULong"/>).</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields 0 when 32-bit and <c>0x8000000000000000</c> when 64-bit.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator unsigned long int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned long")]
    public static explicit operator CULong(Fp8UE5M3 v) => SmallFloatRounding.ToCULongRz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits));

    /// <summary>Converts a UE5M3 value to <see cref="long"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields <c>0x8000000000000000</c>.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator long long int()</c>).</para>
    /// </remarks>
    [CudaName("operator long long")]
    public static explicit operator long(Fp8UE5M3 v) => SmallFloatRounding.ToInt64Rz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits));

    /// <summary>Converts a UE5M3 value to <see cref="ulong"/>.</summary>
    /// <remarks>
    /// <para>Result: truncates toward zero and clamps out-of-range values; NaN yields <c>0x8000000000000000</c>.</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator unsigned long long int()</c>).</para>
    /// </remarks>
    [CudaName("operator unsigned long long")]
    public static explicit operator ulong(Fp8UE5M3 v) => SmallFloatRounding.ToUInt64Rz(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits));

    /// <summary>Converts a UE5M3 value to <see cref="float"/> exactly.</summary>
    /// <remarks>
    /// <para>Result: exact for all finite values; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator float()</c>).</para>
    /// </remarks>
    [CudaName("operator float")]
    public static explicit operator float(Fp8UE5M3 v) => (float)SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits);

    /// <summary>Converts a UE5M3 value to <see cref="double"/> exactly.</summary>
    /// <remarks>
    /// <para>Result: exact for all finite values; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5 §15.21 (<c>operator double()</c>).</para>
    /// </remarks>
    [CudaName("operator double")]
    public static explicit operator double(Fp8UE5M3 v) => SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, v._bits);
}
