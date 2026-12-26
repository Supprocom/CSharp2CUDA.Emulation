using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_fp8x4_e8m0: four packed E8M0 values (x lowest byte, then y, z, w), 4 bytes aligned to 4.</summary>
/// <remarks>
/// <para>Result: exact layout (4 bytes aligned to 4). Each element uses the scalar <see cref="Fp8E8M0"/> conversion rules.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>struct __nv_fp8x4_e8m0</c>); PTX ISA 9.5 §9.7.10.24.</para>
/// </remarks>
[CudaName("__nv_fp8x4_e8m0")]
[StructLayout(LayoutKind.Sequential, Size = 4)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public readonly record struct Fp8E8M0x4
{
    internal readonly uint _bits;

    /// <summary>Initializes all four E8M0 elements to <c>0x00</c> (<c>2^-127</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_e8m0()</c>).</para>
    /// </remarks>
    public Fp8E8M0x4() => _bits = 0;

    /// <summary>Converts two <see cref="BFloat16x2"/> pairs into four packed E8M0 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>flo</c> in x/y, <c>fhi</c> in z/w).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_e8m0(__nv_bfloat162, __nv_bfloat162)</c>).</para>
    /// </remarks>
    public Fp8E8M0x4(BFloat16x2 flo, BFloat16x2 fhi) => _bits = SmallFloatEncoding.PackQuad(
        new Fp8E8M0(flo.x)._bits, new Fp8E8M0(flo.y)._bits, new Fp8E8M0(fhi.x)._bits, new Fp8E8M0(fhi.y)._bits);

    /// <summary>Converts two <see cref="Half2"/> pairs into four packed E8M0 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>flo</c> in x/y, <c>fhi</c> in z/w).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_e8m0(__half2, __half2)</c>).</para>
    /// </remarks>
    public Fp8E8M0x4(Half2 flo, Half2 fhi) => _bits = SmallFloatEncoding.PackQuad(
        new Fp8E8M0(flo.x)._bits, new Fp8E8M0(flo.y)._bits, new Fp8E8M0(fhi.x)._bits, new Fp8E8M0(fhi.y)._bits);

    /// <summary>Converts a <see cref="double4"/> into four packed E8M0 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>cudaRoundPosInf</c>, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_e8m0(double4)</c>).</para>
    /// </remarks>
    public Fp8E8M0x4(double4 f) => _bits = SmallFloatEncoding.PackQuad(
        new Fp8E8M0(f.x)._bits, new Fp8E8M0(f.y)._bits, new Fp8E8M0(f.z)._bits, new Fp8E8M0(f.w)._bits);

    /// <summary>Converts a <see cref="double4_16a"/> into four packed E8M0 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>cudaRoundPosInf</c>, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_e8m0(double4_16a)</c>).</para>
    /// </remarks>
    public Fp8E8M0x4(double4_16a f) => _bits = SmallFloatEncoding.PackQuad(
        new Fp8E8M0(f.x)._bits, new Fp8E8M0(f.y)._bits, new Fp8E8M0(f.z)._bits, new Fp8E8M0(f.w)._bits);

    /// <summary>Converts a <see cref="double4_32a"/> into four packed E8M0 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>cudaRoundPosInf</c>, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_e8m0(double4_32a)</c>).</para>
    /// </remarks>
    public Fp8E8M0x4(double4_32a f) => _bits = SmallFloatEncoding.PackQuad(
        new Fp8E8M0(f.x)._bits, new Fp8E8M0(f.y)._bits, new Fp8E8M0(f.z)._bits, new Fp8E8M0(f.w)._bits);

    /// <summary>Converts a <see cref="float4"/> into four packed E8M0 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>cudaRoundPosInf</c>, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_e8m0(float4)</c>).</para>
    /// </remarks>
    public Fp8E8M0x4(float4 f) => _bits = SmallFloatEncoding.PackQuad(
        new Fp8E8M0(f.x)._bits, new Fp8E8M0(f.y)._bits, new Fp8E8M0(f.z)._bits, new Fp8E8M0(f.w)._bits);

    /// <summary>Converts four packed E8M0 elements to <see cref="float4"/>.</summary>
    /// <remarks>
    /// <para>Result: exact per element for finite codes; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>operator float4()</c>).</para>
    /// </remarks>
    [CudaName("operator float4")]
    public static explicit operator float4(Fp8E8M0x4 v) => new()
    {
        x = (float)SmallFloatEncoding.DecodeE8M0ToDouble(SmallFloatEncoding.UnpackByte(v._bits, 0)),
        y = (float)SmallFloatEncoding.DecodeE8M0ToDouble(SmallFloatEncoding.UnpackByte(v._bits, 1)),
        z = (float)SmallFloatEncoding.DecodeE8M0ToDouble(SmallFloatEncoding.UnpackByte(v._bits, 2)),
        w = (float)SmallFloatEncoding.DecodeE8M0ToDouble(SmallFloatEncoding.UnpackByte(v._bits, 3)),
    };
}
