using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_fp4x2_e2m1: two packed E2M1 values (x in bits 0–3, y in bits 4–7), 1 byte aligned to 1.</summary>
/// <remarks>
/// <para>Result: exact layout (1 byte aligned to 1). Each element uses the scalar <see cref="Fp4E2M1"/> conversion rules. No conversion operators are defined.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c> (<c>struct __nv_fp4x2_e2m1</c>); PTX ISA 9.5 §9.7.10.24.</para>
/// </remarks>
[CudaName("__nv_fp4x2_e2m1")]
[StructLayout(LayoutKind.Sequential, Size = 1)]
public readonly record struct Fp4E2M1x2
{
    internal readonly byte _bits;

    /// <summary>Initializes both E2M1 elements to positive zero (<c>0x00</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1x2() => _bits = 0;

    /// <summary>Converts a <see cref="BFloat16x2"/> value to two packed E2M1 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1x2(BFloat16x2 f) => _bits = SmallFloatEncoding.PackFp4Pair(new Fp4E2M1(f.x)._bits, new Fp4E2M1(f.y)._bits);

    /// <summary>Converts a <see cref="Half2"/> value to two packed E2M1 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1x2(Half2 f) => _bits = SmallFloatEncoding.PackFp4Pair(new Fp4E2M1(f.x)._bits, new Fp4E2M1(f.y)._bits);

    /// <summary>Converts a <see cref="double2"/> value to two packed E2M1 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1x2(double2 f) => _bits = SmallFloatEncoding.PackFp4Pair(new Fp4E2M1(f.x)._bits, new Fp4E2M1(f.y)._bits);

    /// <summary>Converts a <see cref="float2"/> value to two packed E2M1 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1x2(float2 f) => _bits = SmallFloatEncoding.PackFp4Pair(new Fp4E2M1(f.x)._bits, new Fp4E2M1(f.y)._bits);
}
