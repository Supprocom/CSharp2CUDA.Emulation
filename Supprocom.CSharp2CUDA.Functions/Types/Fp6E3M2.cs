using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's __nv_fp6_e3m2: signed 6-bit floating-point type (3 exponent bits, 2 fraction bits, bias 3; bits 6–7 zero), 1 byte aligned to 1.</summary>
/// <remarks>
/// <para>Result: exact layout (1 byte aligned to 1). Converting constructors round nearest-even and saturate to ±28; NaN encodes as positive max (<c>0x1F</c>). No conversion operators are defined.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c> (<c>struct __nv_fp6_e3m2</c>); PTX ISA 9.5 §§5.2.3, 9.7.10.24; OCP MX v1.0 §5.3.2.</para>
/// </remarks>
[CudaName("__nv_fp6_e3m2")]
[StructLayout(LayoutKind.Sequential, Size = 1)]
public readonly record struct Fp6E3M2
{
    internal readonly byte _bits;

    /// <summary>Initializes an E3M2 value to positive zero (<c>0x00</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E3M2() => _bits = 0;

    /// <summary>Converts a <see cref="BFloat16"/> value to E3M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E3M2(BFloat16 f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E3M2, f.ToSingle(), true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="Half"/> value to E3M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E3M2(Half f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E3M2, (double)f, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="float"/> value to E3M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E3M2(float f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E3M2, f, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="double"/> value to E3M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the input value (no intermediate float rounding).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E3M2(double f) => _bits = SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E3M2, f, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="short"/> value to E3M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E3M2(short val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.E3M2, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="ushort"/> value to E3M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E3M2(ushort val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.E3M2, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts an <see cref="int"/> value to E3M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E3M2(int val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.E3M2, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="uint"/> value to E3M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E3M2(uint val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.E3M2, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a C <c>long</c> (<see cref="CLong"/>) value to E3M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E3M2(CLong val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.E3M2, val.Value, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a C <c>unsigned long</c> (<see cref="CULong"/>) value to E3M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E3M2(CULong val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.E3M2, val.Value, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="long"/> value to E3M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E3M2(long val) => _bits = SmallFloatEncoding.EncodeInt64(SmallFloatEncoding.E3M2, val, true, cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="ulong"/> value to E3M2 using nearest-even and saturation.</summary>
    /// <remarks>
    /// <para>Result: exact single rounding from the integer value.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
    /// </remarks>
    public Fp6E3M2(ulong val) => _bits = SmallFloatEncoding.EncodeUInt64(SmallFloatEncoding.E3M2, val, true, cudaRoundMode.cudaRoundNearest);
}
