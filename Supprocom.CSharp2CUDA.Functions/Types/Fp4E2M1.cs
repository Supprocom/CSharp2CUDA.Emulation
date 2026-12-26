using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_fp4_e2m1: signed 4-bit floating-point type (2 exponent bits, 1 fraction bit, bias 1; bits 4–7 zero), 1 byte aligned to 1.</summary>
/// <remarks>
/// <para>Result: exact layout (1 byte aligned to 1). Converting constructors round nearest-even and saturate to ±6; NaN encodes as positive max (<c>0x07</c>). No conversion operators are defined.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c> (<c>struct __nv_fp4_e2m1</c>); PTX ISA 9.5 §§5.2.3, 9.7.10.24; OCP MX v1.0 §5.3.3.</para>
/// </remarks>
[CudaName("__nv_fp4_e2m1")]
[StructLayout(LayoutKind.Sequential, Size = 1)]
public readonly record struct Fp4E2M1
{
    internal readonly byte _bits;

    /// <summary>Initializes an E2M1 value to positive zero (<c>0x00</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1() => _bits = 0;

    /// <summary>Converts a <see cref="BFloat16"/> value to E2M1 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1(BFloat16 f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, f.ToSingle(), true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="Half"/> value to E2M1 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1(Half f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, (double)f, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="float"/> value to E2M1 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1(float f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, f, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="double"/> value to E2M1 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value (no intermediate float rounding).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1(double f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, f, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="short"/> value to E2M1 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1(short val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.E2M1, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="ushort"/> value to E2M1 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1(ushort val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.E2M1, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts an <see cref="int"/> value to E2M1 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1(int val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.E2M1, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="uint"/> value to E2M1 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1(uint val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.E2M1, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a C <c>long</c> (<see cref="CLong"/>) value to E2M1 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1(CLong val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.E2M1, val.Value, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a C <c>unsigned long</c> (<see cref="CULong"/>) value to E2M1 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1(CULong val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.E2M1, val.Value, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="long"/> value to E2M1 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1(long val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.E2M1, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="ulong"/> value to E2M1 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
    /// </remarks>
    public Fp4E2M1(ulong val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.E2M1, val, true, cudaRoundMode.cudaRoundNearest);
}
