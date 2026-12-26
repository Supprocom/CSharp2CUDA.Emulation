namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaFloatFtz
{
    /// <summary>x + y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, add: "add.ftz.f32, add.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fadd_rn")]
    public static float __fadd_rn(float x, float y) => Flush(CudaFloat.__fadd_rn(Flush(x), Flush(y)));

    /// <summary>x - y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, sub: "sub.ftz.f32, sub.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fsub_rn")]
    public static float __fsub_rn(float x, float y) => Flush(CudaFloat.__fsub_rn(Flush(x), Flush(y)));

    /// <summary>x * y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, mul: "mul.ftz.f32, mul.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fmul_rn")]
    public static float __fmul_rn(float x, float y) => Flush(CudaFloat.__fmul_rn(Flush(x), Flush(y)));

    /// <summary>x / y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, div: "div.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fdiv_rn")]
    public static float __fdiv_rn(float x, float y) => Flush(CudaFloat.__fdiv_rn(Flush(x), Flush(y)));

    /// <summary>1 / x, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, rcp: "rcp.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__frcp_rn")]
    public static float __frcp_rn(float x) => Flush(CudaFloat.__frcp_rn(Flush(x)));

    /// <summary>The square root of x, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, sqrt: "sqrt.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fsqrt_rn")]
    public static float __fsqrt_rn(float x) => Flush(CudaFloat.__fsqrt_rn(Flush(x)));

    /// <summary>x * y + z, rounded once, to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, fma: "fma.ftz.f32, fma.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fmaf_rn")]
    public static float __fmaf_rn(float x, float y, float z) =>
        Flush(CudaFloat.__fmaf_rn(Flush(x), Flush(y), Flush(z)));

    /// <summary>x + y, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, add: "add.ftz.f32, add.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fadd_rz")]
    public static float __fadd_rz(float x, float y) => Flush(CudaFloat.__fadd_rz(Flush(x), Flush(y)));

    /// <summary>x - y, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, sub: "sub.ftz.f32, sub.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fsub_rz")]
    public static float __fsub_rz(float x, float y) => Flush(CudaFloat.__fsub_rz(Flush(x), Flush(y)));

    /// <summary>x * y, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, mul: "mul.ftz.f32, mul.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fmul_rz")]
    public static float __fmul_rz(float x, float y) => Flush(CudaFloat.__fmul_rz(Flush(x), Flush(y)));

    /// <summary>x / y, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, div: "div.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fdiv_rz")]
    public static float __fdiv_rz(float x, float y) => Flush(CudaFloat.__fdiv_rz(Flush(x), Flush(y)));

    /// <summary>1 / x, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, rcp: "rcp.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__frcp_rz")]
    public static float __frcp_rz(float x) => Flush(CudaFloat.__frcp_rz(Flush(x)));

    /// <summary>The square root of x, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, sqrt: "sqrt.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fsqrt_rz")]
    public static float __fsqrt_rz(float x) => Flush(CudaFloat.__fsqrt_rz(Flush(x)));

    /// <summary>x * y + z, rounded once, toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, fma: "fma.ftz.f32, fma.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fmaf_rz")]
    public static float __fmaf_rz(float x, float y, float z) =>
        Flush(CudaFloat.__fmaf_rz(Flush(x), Flush(y), Flush(z)));

    /// <summary>x + y, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, add: "add.ftz.f32, add.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fadd_ru")]
    public static float __fadd_ru(float x, float y) => Flush(CudaFloat.__fadd_ru(Flush(x), Flush(y)));

    /// <summary>x - y, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, sub: "sub.ftz.f32, sub.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fsub_ru")]
    public static float __fsub_ru(float x, float y) => Flush(CudaFloat.__fsub_ru(Flush(x), Flush(y)));

    /// <summary>x * y, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, mul: "mul.ftz.f32, mul.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fmul_ru")]
    public static float __fmul_ru(float x, float y) => Flush(CudaFloat.__fmul_ru(Flush(x), Flush(y)));

    /// <summary>x / y, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, div: "div.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fdiv_ru")]
    public static float __fdiv_ru(float x, float y) => Flush(CudaFloat.__fdiv_ru(Flush(x), Flush(y)));

    /// <summary>1 / x, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, rcp: "rcp.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__frcp_ru")]
    public static float __frcp_ru(float x) => Flush(CudaFloat.__frcp_ru(Flush(x)));

    /// <summary>The square root of x, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, sqrt: "sqrt.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fsqrt_ru")]
    public static float __fsqrt_ru(float x) => Flush(CudaFloat.__fsqrt_ru(Flush(x)));

    /// <summary>x * y + z, rounded once, up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, fma: "fma.ftz.f32, fma.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fmaf_ru")]
    public static float __fmaf_ru(float x, float y, float z) =>
        Flush(CudaFloat.__fmaf_ru(Flush(x), Flush(y), Flush(z)));

    /// <summary>x + y, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, add: "add.ftz.f32, add.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fadd_rd")]
    public static float __fadd_rd(float x, float y) => Flush(CudaFloat.__fadd_rd(Flush(x), Flush(y)));

    /// <summary>x - y, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, sub: "sub.ftz.f32, sub.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fsub_rd")]
    public static float __fsub_rd(float x, float y) => Flush(CudaFloat.__fsub_rd(Flush(x), Flush(y)));

    /// <summary>x * y, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, mul: "mul.ftz.f32, mul.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fmul_rd")]
    public static float __fmul_rd(float x, float y) => Flush(CudaFloat.__fmul_rd(Flush(x), Flush(y)));

    /// <summary>x / y, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, div: "div.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fdiv_rd")]
    public static float __fdiv_rd(float x, float y) => Flush(CudaFloat.__fdiv_rd(Flush(x), Flush(y)));

    /// <summary>1 / x, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, rcp: "rcp.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__frcp_rd")]
    public static float __frcp_rd(float x) => Flush(CudaFloat.__frcp_rd(Flush(x)));

    /// <summary>The square root of x, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, sqrt: "sqrt.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fsqrt_rd")]
    public static float __fsqrt_rd(float x) => Flush(CudaFloat.__fsqrt_rd(Flush(x)));

    /// <summary>x * y + z, rounded once, down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, fma: "fma.ftz.f32, fma.ftz.f32x2 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__fmaf_rd")]
    public static float __fmaf_rd(float x, float y, float z) =>
        Flush(CudaFloat.__fmaf_rd(Flush(x), Flush(y), Flush(z)));

    /// <summary>1 / sqrt(x), rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// With -ftz=true: PTX ISA, rsqrt: "rsqrt.ftz.f32 flushes subnormal inputs and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__frsqrt_rn")]
    public static float __frsqrt_rn(float x) => Flush(CudaFloat.__frsqrt_rn(Flush(x)));
}
