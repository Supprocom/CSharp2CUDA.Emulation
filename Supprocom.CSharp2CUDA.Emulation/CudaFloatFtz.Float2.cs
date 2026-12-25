namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaFloatFtz
{
    /// <summary>x + y for each component, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Numeric behavior per component is the same as __fadd_rn()."
    /// With -ftz=true: PTX ISA, add: "add.ftz.f32, add.ftz.f32x2 flushes subnormal
    /// inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fadd2_rn")]
    public static float2 __fadd2_rn(float2 x, float2 y) =>
        CudaCalls.make_float2(__fadd_rn(x.x, y.x), __fadd_rn(x.y, y.y));

    /// <summary>x * y for each component, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Numeric behavior per component is the same as __fmul_rn()."
    /// With -ftz=true: PTX ISA, mul: "mul.ftz.f32, mul.ftz.f32x2 flushes subnormal
    /// inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fmul2_rn")]
    public static float2 __fmul2_rn(float2 x, float2 y) =>
        CudaCalls.make_float2(__fmul_rn(x.x, y.x), __fmul_rn(x.y, y.y));

    /// <summary>x * y + z for each component, rounded once, to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Numeric behavior per component is the same as __fmaf_rn()."
    /// With -ftz=true: PTX ISA, fma: "fma.ftz.f32, fma.ftz.f32x2 flushes subnormal
    /// inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__ffma2_rn")]
    public static float2 __ffma2_rn(float2 x, float2 y, float2 z) =>
        CudaCalls.make_float2(__fmaf_rn(x.x, y.x, z.x), __fmaf_rn(x.y, y.y, z.y));

    /// <summary>x + y for each component, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Numeric behavior per component is the same as __fadd_rz()."
    /// With -ftz=true: PTX ISA, add: "add.ftz.f32, add.ftz.f32x2 flushes subnormal
    /// inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fadd2_rz")]
    public static float2 __fadd2_rz(float2 x, float2 y) =>
        CudaCalls.make_float2(__fadd_rz(x.x, y.x), __fadd_rz(x.y, y.y));

    /// <summary>x * y for each component, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Numeric behavior per component is the same as __fmul_rz()."
    /// With -ftz=true: PTX ISA, mul: "mul.ftz.f32, mul.ftz.f32x2 flushes subnormal
    /// inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fmul2_rz")]
    public static float2 __fmul2_rz(float2 x, float2 y) =>
        CudaCalls.make_float2(__fmul_rz(x.x, y.x), __fmul_rz(x.y, y.y));

    /// <summary>x * y + z for each component, rounded once, toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Numeric behavior per component is the same as __fmaf_rz()."
    /// With -ftz=true: PTX ISA, fma: "fma.ftz.f32, fma.ftz.f32x2 flushes subnormal
    /// inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__ffma2_rz")]
    public static float2 __ffma2_rz(float2 x, float2 y, float2 z) =>
        CudaCalls.make_float2(__fmaf_rz(x.x, y.x, z.x), __fmaf_rz(x.y, y.y, z.y));

    /// <summary>x + y for each component, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Numeric behavior per component is the same as __fadd_ru()."
    /// With -ftz=true: PTX ISA, add: "add.ftz.f32, add.ftz.f32x2 flushes subnormal
    /// inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fadd2_ru")]
    public static float2 __fadd2_ru(float2 x, float2 y) =>
        CudaCalls.make_float2(__fadd_ru(x.x, y.x), __fadd_ru(x.y, y.y));

    /// <summary>x * y for each component, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Numeric behavior per component is the same as __fmul_ru()."
    /// With -ftz=true: PTX ISA, mul: "mul.ftz.f32, mul.ftz.f32x2 flushes subnormal
    /// inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fmul2_ru")]
    public static float2 __fmul2_ru(float2 x, float2 y) =>
        CudaCalls.make_float2(__fmul_ru(x.x, y.x), __fmul_ru(x.y, y.y));

    /// <summary>x * y + z for each component, rounded once, up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Numeric behavior per component is the same as __fmaf_ru()."
    /// With -ftz=true: PTX ISA, fma: "fma.ftz.f32, fma.ftz.f32x2 flushes subnormal
    /// inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__ffma2_ru")]
    public static float2 __ffma2_ru(float2 x, float2 y, float2 z) =>
        CudaCalls.make_float2(__fmaf_ru(x.x, y.x, z.x), __fmaf_ru(x.y, y.y, z.y));

    /// <summary>x + y for each component, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Numeric behavior per component is the same as __fadd_rd()."
    /// With -ftz=true: PTX ISA, add: "add.ftz.f32, add.ftz.f32x2 flushes subnormal
    /// inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fadd2_rd")]
    public static float2 __fadd2_rd(float2 x, float2 y) =>
        CudaCalls.make_float2(__fadd_rd(x.x, y.x), __fadd_rd(x.y, y.y));

    /// <summary>x * y for each component, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Numeric behavior per component is the same as __fmul_rd()."
    /// With -ftz=true: PTX ISA, mul: "mul.ftz.f32, mul.ftz.f32x2 flushes subnormal
    /// inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fmul2_rd")]
    public static float2 __fmul2_rd(float2 x, float2 y) =>
        CudaCalls.make_float2(__fmul_rd(x.x, y.x), __fmul_rd(x.y, y.y));

    /// <summary>x * y + z for each component, rounded once, down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Numeric behavior per component is the same as __fmaf_rd()."
    /// With -ftz=true: PTX ISA, fma: "fma.ftz.f32, fma.ftz.f32x2 flushes subnormal
    /// inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__ffma2_rd")]
    public static float2 __ffma2_rd(float2 x, float2 y, float2 z) =>
        CudaCalls.make_float2(__fmaf_rd(x.x, y.x, z.x), __fmaf_rd(x.y, y.y, z.y));
}
