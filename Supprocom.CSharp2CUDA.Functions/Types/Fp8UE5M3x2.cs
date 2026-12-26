using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_fp8x2_ue5m3: two packed UE5M3 values (x in bits 0–7, y in bits 8–15), 2 bytes aligned to 2.</summary>
/// <remarks>
/// <para>Result: exact layout (2 bytes aligned to 2). Each element uses the scalar <see cref="Fp8UE5M3"/> conversion rules.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>struct __nv_fp8x2_ue5m3</c>); CUDA Tile C++ API Ref 13.5 <c>general_principles.html</c> (lines 215–237); PTX ISA 9.5 §9.7.10.24.</para>
/// </remarks>
[CudaName("__nv_fp8x2_ue5m3")]
[StructLayout(LayoutKind.Sequential, Size = 2)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public readonly record struct Fp8UE5M3x2
{
    internal readonly ushort _bits;

    /// <summary>Initializes both UE5M3 elements to zero (<c>0x0000</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x2_ue5m3()</c>).</para>
    /// </remarks>
    public Fp8UE5M3x2() => _bits = 0;

    /// <summary>Converts a <see cref="BFloat16x2"/> value to two packed UE5M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (sign discarded, nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x2_ue5m3(__nv_bfloat162)</c>).</para>
    /// </remarks>
    public Fp8UE5M3x2(BFloat16x2 f) => _bits = SmallFloatEncoding.PackPair(new Fp8UE5M3(f.x)._bits, new Fp8UE5M3(f.y)._bits);

    /// <summary>Converts a <see cref="Half2"/> value to two packed UE5M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (sign discarded, nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x2_ue5m3(__half2)</c>).</para>
    /// </remarks>
    public Fp8UE5M3x2(Half2 f) => _bits = SmallFloatEncoding.PackPair(new Fp8UE5M3(f.x)._bits, new Fp8UE5M3(f.y)._bits);

    /// <summary>Converts a <see cref="double2"/> value to two packed UE5M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (sign discarded, nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x2_ue5m3(double2)</c>).</para>
    /// </remarks>
    public Fp8UE5M3x2(double2 f) => _bits = SmallFloatEncoding.PackPair(new Fp8UE5M3(f.x)._bits, new Fp8UE5M3(f.y)._bits);

    /// <summary>Converts a <see cref="float2"/> value to two packed UE5M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (sign discarded, nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x2_ue5m3(float2)</c>).</para>
    /// </remarks>
    public Fp8UE5M3x2(float2 f) => _bits = SmallFloatEncoding.PackPair(new Fp8UE5M3(f.x)._bits, new Fp8UE5M3(f.y)._bits);

    /// <summary>Converts two packed UE5M3 elements to <see cref="Half2"/>.</summary>
    /// <remarks>
    /// <para>Result: exact below 65520; values ≥ 65520 yield <c>+inf</c>; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>operator __half2()</c>).</para>
    /// </remarks>
    [CudaName("operator __half2")]
    public static explicit operator Half2(Fp8UE5M3x2 v) => new(
        (Half)SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(v._bits, 0)),
        (Half)SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(v._bits, 1)));

    /// <summary>Converts two packed UE5M3 elements to <see cref="BFloat16x2"/>.</summary>
    /// <remarks>
    /// <para>Result: exact per element for finite values; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>operator __nv_bfloat162()</c>).</para>
    /// </remarks>
    [CudaName("operator __nv_bfloat162")]
    public static explicit operator BFloat16x2(Fp8UE5M3x2 v) => new(
        SmallFloatRounding.DoubleToBFloat16(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(v._bits, 0))),
        SmallFloatRounding.DoubleToBFloat16(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(v._bits, 1))));

    /// <summary>Converts two packed UE5M3 elements to <see cref="float2"/>.</summary>
    /// <remarks>
    /// <para>Result: exact per element for finite values; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>operator float2()</c>).</para>
    /// </remarks>
    [CudaName("operator float2")]
    public static explicit operator float2(Fp8UE5M3x2 v) => new()
    {
        x = (float)SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(v._bits, 0)),
        y = (float)SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(v._bits, 1)),
    };
}
