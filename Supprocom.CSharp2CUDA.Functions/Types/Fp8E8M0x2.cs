using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_fp8x2_e8m0: two packed E8M0 values (x in bits 0–7, y in bits 8–15), 2 bytes aligned to 2.</summary>
/// <remarks>
/// <para>Result: exact layout (2 bytes aligned to 2). Each element uses the scalar <see cref="Fp8E8M0"/> conversion rules.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>struct __nv_fp8x2_e8m0</c>); PTX ISA 9.5 §9.7.10.24.</para>
/// </remarks>
[CudaName("__nv_fp8x2_e8m0")]
[StructLayout(LayoutKind.Sequential, Size = 2)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public readonly record struct Fp8E8M0x2
{
    internal readonly ushort _bits;

    /// <summary>Initializes both E8M0 elements to <c>0x00</c> (<c>2^-127</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x2_e8m0()</c>).</para>
    /// </remarks>
    public Fp8E8M0x2() => _bits = 0;

    /// <summary>Converts a <see cref="BFloat16x2"/> value to two packed E8M0 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>cudaRoundPosInf</c>, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x2_e8m0(__nv_bfloat162)</c>).</para>
    /// </remarks>
    public Fp8E8M0x2(BFloat16x2 f) => _bits = SmallFloatEncoding.PackPair(new Fp8E8M0(f.x)._bits, new Fp8E8M0(f.y)._bits);

    /// <summary>Converts a <see cref="Half2"/> value to two packed E8M0 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>cudaRoundPosInf</c>, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x2_e8m0(__half2)</c>).</para>
    /// </remarks>
    public Fp8E8M0x2(Half2 f) => _bits = SmallFloatEncoding.PackPair(new Fp8E8M0(f.x)._bits, new Fp8E8M0(f.y)._bits);

    /// <summary>Converts a <see cref="double2"/> value to two packed E8M0 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>cudaRoundPosInf</c>, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x2_e8m0(double2)</c>).</para>
    /// </remarks>
    public Fp8E8M0x2(double2 f) => _bits = SmallFloatEncoding.PackPair(new Fp8E8M0(f.x)._bits, new Fp8E8M0(f.y)._bits);

    /// <summary>Converts a <see cref="float2"/> value to two packed E8M0 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>cudaRoundPosInf</c>, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x2_e8m0(float2)</c>).</para>
    /// </remarks>
    public Fp8E8M0x2(float2 f) => _bits = SmallFloatEncoding.PackPair(new Fp8E8M0(f.x)._bits, new Fp8E8M0(f.y)._bits);

    /// <summary>Converts two packed E8M0 elements to <see cref="Half2"/>.</summary>
    /// <remarks>
    /// <para>Result: rounded nearest-even per element; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>operator __half2()</c>).</para>
    /// </remarks>
    [CudaName("operator __half2")]
    public static explicit operator Half2(Fp8E8M0x2 v) => new(
        (Half)SmallFloatEncoding.DecodeE8M0ToDouble(SmallFloatEncoding.UnpackByte(v._bits, 0)),
        (Half)SmallFloatEncoding.DecodeE8M0ToDouble(SmallFloatEncoding.UnpackByte(v._bits, 1)));

    /// <summary>Converts two packed E8M0 elements to <see cref="BFloat16x2"/>.</summary>
    /// <remarks>
    /// <para>Result: exact per element for finite codes; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>operator __nv_bfloat162()</c>).</para>
    /// </remarks>
    [CudaName("operator __nv_bfloat162")]
    public static explicit operator BFloat16x2(Fp8E8M0x2 v) => new(
        SmallFloatRounding.DoubleToBFloat16(SmallFloatEncoding.DecodeE8M0ToDouble(SmallFloatEncoding.UnpackByte(v._bits, 0))),
        SmallFloatRounding.DoubleToBFloat16(SmallFloatEncoding.DecodeE8M0ToDouble(SmallFloatEncoding.UnpackByte(v._bits, 1))));

    /// <summary>Converts two packed E8M0 elements to <see cref="float2"/>.</summary>
    /// <remarks>
    /// <para>Result: exact per element for finite codes; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>operator float2()</c>).</para>
    /// </remarks>
    [CudaName("operator float2")]
    public static explicit operator float2(Fp8E8M0x2 v) => new()
    {
        x = (float)SmallFloatEncoding.DecodeE8M0ToDouble(SmallFloatEncoding.UnpackByte(v._bits, 0)),
        y = (float)SmallFloatEncoding.DecodeE8M0ToDouble(SmallFloatEncoding.UnpackByte(v._bits, 1)),
    };
}
