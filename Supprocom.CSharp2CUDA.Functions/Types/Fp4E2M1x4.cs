using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_fp4x4_e2m1: four packed E2M1 values (x in bits 0–3, y 4–7, z 8–11, w 12–15), 2 bytes aligned to 2.</summary>
/// <remarks>
/// <para>Result: exact layout (2 bytes aligned to 2). Each element uses the scalar <see cref="Fp4E2M1"/> conversion rules. No conversion operators are defined.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c> (<c>struct __nv_fp4x4_e2m1</c>); PTX ISA 9.5 §9.7.10.24.</para>
/// </remarks>
[CudaName("__nv_fp4x4_e2m1")]
[StructLayout(LayoutKind.Sequential, Size = 2)]
public readonly record struct Fp4E2M1x4
{
    internal readonly ushort _bits;

    /// <summary>Initializes all four E2M1 elements to positive zero (<c>0x0000</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1x4() => _bits = 0;

    /// <summary>Converts two <see cref="BFloat16x2"/> pairs into four packed E2M1 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>flo</c> in x/y, <c>fhi</c> in z/w).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1x4(BFloat16x2 flo, BFloat16x2 fhi) => _bits = SmallFloatEncoding.PackFp4Quad(
        new Fp4E2M1(flo.x)._bits, new Fp4E2M1(flo.y)._bits, new Fp4E2M1(fhi.x)._bits, new Fp4E2M1(fhi.y)._bits);

    /// <summary>Converts two <see cref="Half2"/> pairs into four packed E2M1 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (<c>flo</c> in x/y, <c>fhi</c> in z/w).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1x4(Half2 flo, Half2 fhi) => _bits = SmallFloatEncoding.PackFp4Quad(
        new Fp4E2M1(flo.x)._bits, new Fp4E2M1(flo.y)._bits, new Fp4E2M1(fhi.x)._bits, new Fp4E2M1(fhi.y)._bits);

    /// <summary>Converts a <see cref="double4"/> into four packed E2M1 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1x4(double4 f) => _bits = SmallFloatEncoding.PackFp4Quad(
        new Fp4E2M1(f.x)._bits, new Fp4E2M1(f.y)._bits, new Fp4E2M1(f.z)._bits, new Fp4E2M1(f.w)._bits);

    /// <summary>Converts a <see cref="double4_16a"/> into four packed E2M1 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1x4(double4_16a f) => _bits = SmallFloatEncoding.PackFp4Quad(
        new Fp4E2M1(f.x)._bits, new Fp4E2M1(f.y)._bits, new Fp4E2M1(f.z)._bits, new Fp4E2M1(f.w)._bits);

    /// <summary>Converts a <see cref="double4_32a"/> into four packed E2M1 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1x4(double4_32a f) => _bits = SmallFloatEncoding.PackFp4Quad(
        new Fp4E2M1(f.x)._bits, new Fp4E2M1(f.y)._bits, new Fp4E2M1(f.z)._bits, new Fp4E2M1(f.w)._bits);

    /// <summary>Converts a <see cref="float4"/> into four packed E2M1 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1x4(float4 f) => _bits = SmallFloatEncoding.PackFp4Quad(
        new Fp4E2M1(f.x)._bits, new Fp4E2M1(f.y)._bits, new Fp4E2M1(f.z)._bits, new Fp4E2M1(f.w)._bits);
}
