using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_fp6x4_e2m3: four packed E2M3 values (x lowest byte, then y, z, w; bits 6–7 of each zero), 4 bytes aligned to 4.</summary>
/// <remarks>
/// <para>Result: exact layout (4 bytes aligned to 4). Each element uses the scalar <see cref="Fp6E2M3"/> conversion rules. No conversion operators are defined.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c> (<c>struct __nv_fp6x4_e2m3</c>); PTX ISA 9.5 §9.7.10.24.</para>
/// </remarks>
[CudaName("__nv_fp6x4_e2m3")]
[StructLayout(LayoutKind.Sequential, Size = 4)]
public readonly record struct Fp6E2M3x4
{
    internal readonly uint _bits;

    /// <summary>Initializes all four E2M3 elements to positive zero (<c>0x00000000</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E2M3x4() => _bits = 0;

    /// <summary>Converts two <see cref="BFloat16x2"/> pairs into four packed E2M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>flo</c> in x/y, <c>fhi</c> in z/w).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E2M3x4(BFloat16x2 flo, BFloat16x2 fhi) => _bits = SmallFloatEncoding.PackQuad(
        new Fp6E2M3(flo.x)._bits, new Fp6E2M3(flo.y)._bits, new Fp6E2M3(fhi.x)._bits, new Fp6E2M3(fhi.y)._bits);

    /// <summary>Converts two <see cref="Half2"/> pairs into four packed E2M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>flo</c> in x/y, <c>fhi</c> in z/w).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E2M3x4(Half2 flo, Half2 fhi) => _bits = SmallFloatEncoding.PackQuad(
        new Fp6E2M3(flo.x)._bits, new Fp6E2M3(flo.y)._bits, new Fp6E2M3(fhi.x)._bits, new Fp6E2M3(fhi.y)._bits);

    /// <summary>Converts a <see cref="double4"/> into four packed E2M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E2M3x4(double4 f) => _bits = SmallFloatEncoding.PackQuad(
        new Fp6E2M3(f.x)._bits, new Fp6E2M3(f.y)._bits, new Fp6E2M3(f.z)._bits, new Fp6E2M3(f.w)._bits);

    /// <summary>Converts a <see cref="double4_16a"/> into four packed E2M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E2M3x4(double4_16a f) => _bits = SmallFloatEncoding.PackQuad(
        new Fp6E2M3(f.x)._bits, new Fp6E2M3(f.y)._bits, new Fp6E2M3(f.z)._bits, new Fp6E2M3(f.w)._bits);

    /// <summary>Converts a <see cref="double4_32a"/> into four packed E2M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E2M3x4(double4_32a f) => _bits = SmallFloatEncoding.PackQuad(
        new Fp6E2M3(f.x)._bits, new Fp6E2M3(f.y)._bits, new Fp6E2M3(f.z)._bits, new Fp6E2M3(f.w)._bits);

    /// <summary>Converts a <see cref="float4"/> into four packed E2M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E2M3x4(float4 f) => _bits = SmallFloatEncoding.PackQuad(
        new Fp6E2M3(f.x)._bits, new Fp6E2M3(f.y)._bits, new Fp6E2M3(f.z)._bits, new Fp6E2M3(f.w)._bits);
}
