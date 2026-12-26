using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_fp8x4_ue5m3: four packed UE5M3 values (x lowest byte, then y, z, w), 4 bytes aligned to 4.</summary>
/// <remarks>
/// <para>Result: exact layout (4 bytes aligned to 4). Each element uses the scalar <see cref="Fp8UE5M3"/> conversion rules.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>struct __nv_fp8x4_ue5m3</c>); CUDA Tile C++ API Ref 13.5 <c>general_principles.html</c> (lines 215–237); PTX ISA 9.5 §9.7.10.24.</para>
/// </remarks>
[CudaName("__nv_fp8x4_ue5m3")]
[StructLayout(LayoutKind.Sequential, Size = 4)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public readonly record struct Fp8UE5M3x4
{
    internal readonly uint _bits;

    /// <summary>Initializes all four UE5M3 elements to zero (<c>0x00000000</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_ue5m3()</c>).</para>
    /// </remarks>
    public Fp8UE5M3x4() => _bits = 0;

    /// <summary>Converts two <see cref="BFloat16x2"/> pairs into four packed UE5M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>flo</c> in x/y, <c>fhi</c> in z/w).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_ue5m3(__nv_bfloat162, __nv_bfloat162)</c>).</para>
    /// </remarks>
    public Fp8UE5M3x4(BFloat16x2 flo, BFloat16x2 fhi) => _bits = SmallFloatEncoding.PackQuad(
        new Fp8UE5M3(flo.x)._bits, new Fp8UE5M3(flo.y)._bits, new Fp8UE5M3(fhi.x)._bits, new Fp8UE5M3(fhi.y)._bits);

    /// <summary>Converts two <see cref="Half2"/> pairs into four packed UE5M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>flo</c> in x/y, <c>fhi</c> in z/w).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_ue5m3(__half2, __half2)</c>).</para>
    /// </remarks>
    public Fp8UE5M3x4(Half2 flo, Half2 fhi) => _bits = SmallFloatEncoding.PackQuad(
        new Fp8UE5M3(flo.x)._bits, new Fp8UE5M3(flo.y)._bits, new Fp8UE5M3(fhi.x)._bits, new Fp8UE5M3(fhi.y)._bits);

    /// <summary>Converts a <see cref="double4"/> into four packed UE5M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (sign discarded, nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_ue5m3(double4)</c>).</para>
    /// </remarks>
    public Fp8UE5M3x4(double4 f) => _bits = SmallFloatEncoding.PackQuad(
        new Fp8UE5M3(f.x)._bits, new Fp8UE5M3(f.y)._bits, new Fp8UE5M3(f.z)._bits, new Fp8UE5M3(f.w)._bits);

    /// <summary>Converts a <see cref="double4_16a"/> into four packed UE5M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (sign discarded, nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_ue5m3(double4_16a)</c>).</para>
    /// </remarks>
    public Fp8UE5M3x4(double4_16a f) => _bits = SmallFloatEncoding.PackQuad(
        new Fp8UE5M3(f.x)._bits, new Fp8UE5M3(f.y)._bits, new Fp8UE5M3(f.z)._bits, new Fp8UE5M3(f.w)._bits);

    /// <summary>Converts a <see cref="double4_32a"/> into four packed UE5M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (sign discarded, nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_ue5m3(double4_32a)</c>).</para>
    /// </remarks>
    public Fp8UE5M3x4(double4_32a f) => _bits = SmallFloatEncoding.PackQuad(
        new Fp8UE5M3(f.x)._bits, new Fp8UE5M3(f.y)._bits, new Fp8UE5M3(f.z)._bits, new Fp8UE5M3(f.w)._bits);

    /// <summary>Converts a <see cref="float4"/> into four packed UE5M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (sign discarded, nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>__nv_fp8x4_ue5m3(float4)</c>).</para>
    /// </remarks>
    public Fp8UE5M3x4(float4 f) => _bits = SmallFloatEncoding.PackQuad(
        new Fp8UE5M3(f.x)._bits, new Fp8UE5M3(f.y)._bits, new Fp8UE5M3(f.z)._bits, new Fp8UE5M3(f.w)._bits);

    /// <summary>Converts four packed UE5M3 elements to <see cref="float4"/>.</summary>
    /// <remarks>
    /// <para>Result: exact per element for finite values; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c> (<c>operator float4()</c>).</para>
    /// </remarks>
    [CudaName("operator float4")]
    public static explicit operator float4(Fp8UE5M3x4 v) => new()
    {
        x = (float)SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(v._bits, 0)),
        y = (float)SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(v._bits, 1)),
        z = (float)SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(v._bits, 2)),
        w = (float)SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(v._bits, 3)),
    };
}
