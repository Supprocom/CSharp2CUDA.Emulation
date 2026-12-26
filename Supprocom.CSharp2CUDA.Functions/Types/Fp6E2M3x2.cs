using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_fp6x2_e2m3: two packed E2M3 values (x lowest byte, y second byte; bits 6–7 of each zero), 2 bytes aligned to 2.</summary>
/// <remarks>
/// <para>Result: exact layout (2 bytes aligned to 2). Each element uses the scalar <see cref="Fp6E2M3"/> conversion rules. No conversion operators are defined.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c> (<c>struct __nv_fp6x2_e2m3</c>); PTX ISA 9.5 §9.7.10.24.</para>
/// </remarks>
[CudaName("__nv_fp6x2_e2m3")]
[StructLayout(LayoutKind.Sequential, Size = 2)]
public readonly record struct Fp6E2M3x2
{
    internal readonly ushort _bits;

    /// <summary>Initializes both E2M3 elements to positive zero (<c>0x0000</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E2M3x2() => _bits = 0;

    /// <summary>Converts a <see cref="BFloat16x2"/> value to two packed E2M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E2M3x2(BFloat16x2 f) => _bits = SmallFloatEncoding.PackPair(new Fp6E2M3(f.x)._bits, new Fp6E2M3(f.y)._bits);

    /// <summary>Converts a <see cref="Half2"/> value to two packed E2M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E2M3x2(Half2 f) => _bits = SmallFloatEncoding.PackPair(new Fp6E2M3(f.x)._bits, new Fp6E2M3(f.y)._bits);

    /// <summary>Converts a <see cref="double2"/> value to two packed E2M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E2M3x2(double2 f) => _bits = SmallFloatEncoding.PackPair(new Fp6E2M3(f.x)._bits, new Fp6E2M3(f.y)._bits);

    /// <summary>Converts a <see cref="float2"/> value to two packed E2M3 elements.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding per element (nearest-even, saturated).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E2M3x2(float2 f) => _bits = SmallFloatEncoding.PackPair(new Fp6E2M3(f.x)._bits, new Fp6E2M3(f.y)._bits);
}
