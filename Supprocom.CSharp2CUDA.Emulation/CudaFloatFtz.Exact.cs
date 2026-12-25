namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaFloatFtz
{
    // The top of the interval [+0, 1] that __saturatef clamps to.
    private static readonly float SaturationTop = float.CreateChecked(decimal.One);

    /// <summary>Absolute value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: PTX ISA, abs: "abs.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("fabsf")]
    public static float fabsf(float x) => MathF.Abs(Flush(x));

    /// <summary>x * y + z, rounded once, to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: PTX ISA, fma: "fma.ftz.f32, fma.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("fmaf")]
    public static float fmaf(float x, float y, float z) => Flush(MathF.FusedMultiplyAdd(Flush(x), Flush(y), Flush(z)));

    /// <summary>The larger argument; a NaN counts as missing, and +0 is larger than -0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html; PTX ISA, max.
    /// With -ftz=true: PTX ISA, max: "max.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("fmaxf")]
    public static float fmaxf(float x, float y) => float.MaxNumber(Flush(x), Flush(y));

    /// <summary>The smaller argument; a NaN counts as missing, and -0 is smaller than +0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html; PTX ISA, min.
    /// With -ftz=true: PTX ISA, min: "min.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("fminf")]
    public static float fminf(float x, float y) => float.MinNumber(Flush(x), Flush(y));

    /// <summary>The same as fmaxf.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: PTX ISA, max: "max.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("max")]
    public static float max(float a, float b) => fmaxf(a, b);

    /// <summary>The same as fminf.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: PTX ISA, min: "min.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("min")]
    public static float min(float a, float b) => fminf(a, b);

    /// <summary>Square root, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html; IEEE 754 squareRoot.
    /// With -ftz=true: PTX ISA, sqrt: "sqrt.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("sqrtf")]
    public static float sqrtf(float x) => MathF.Sqrt(Flush(x));

    /// <summary>The smallest integer not less than x.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: PTX ISA, cvt: "cvt.ftz.f32.f32 float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("ceilf")]
    public static float ceilf(float x) => MathF.Ceiling(Flush(x));

    /// <summary>The largest integer not greater than x.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: PTX ISA, cvt: "cvt.ftz.f32.f32 float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("floorf")]
    public static float floorf(float x) => MathF.Floor(Flush(x));

    /// <summary>Clamps x to [+0, 1]; a NaN gives +0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html.
    /// With -ftz=true: CUDA Programming Guide, intrinsic functions are affected "Only with -ftz=true"; PTX ISA, cvt: "Modifier .ftz may be specified to flush single-precision subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__saturatef")]
    public static float __saturatef(float x) => Flush(x) > 0 ? MathF.Min(Flush(x), SaturationTop) : 0;

    /// <summary>x / y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// With -ftz=true: PTX ISA, div: "div.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("fdividef")]
    public static float fdividef(float x, float y) => Flush(Flush(x) / Flush(y));
}
