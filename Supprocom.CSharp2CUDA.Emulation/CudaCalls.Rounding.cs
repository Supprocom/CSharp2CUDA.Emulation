namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaCalls
{
    /// <summary>x + y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dadd_rn")]
    public static double __dadd_rn(double x, double y) => x + y;

    /// <summary>x - y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dsub_rn")]
    public static double __dsub_rn(double x, double y) => x - y;

    /// <summary>x * y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dmul_rn")]
    public static double __dmul_rn(double x, double y) => x * y;

    /// <summary>x / y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__ddiv_rn")]
    public static double __ddiv_rn(double x, double y) => x / y;

    /// <summary>1 / x, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__drcp_rn")]
    public static double __drcp_rn(double x) => 1 / x;

    /// <summary>The square root of x, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dsqrt_rn")]
    public static double __dsqrt_rn(double x) => Math.Sqrt(x);

    /// <summary>x * y + z, rounded once, to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fma_rn")]
    public static double __fma_rn(double x, double y, double z) => Math.FusedMultiplyAdd(x, y, z);

    /// <summary>x * y + z, rounded once, to nearest with ties to even; -ftz does not change it.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Compute fused multiply-add operation in round-to-nearest-even mode, ignoring -ftz=true compiler flag."
    /// </remarks>
    [CudaName("__fmaf_ieee_rn")]
    public static float __fmaf_ieee_rn(float x, float y, float z) => MathF.FusedMultiplyAdd(x, y, z);

    /// <summary>x + y, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dadd_rz")]
    public static double __dadd_rz(double x, double y) => Directed.Add(x, y, ExactRounding.Mode.TowardZero);

    /// <summary>x - y, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dsub_rz")]
    public static double __dsub_rz(double x, double y) => Directed.Add(x, -y, ExactRounding.Mode.TowardZero);

    /// <summary>x * y, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dmul_rz")]
    public static double __dmul_rz(double x, double y) => Directed.Multiply(x, y, ExactRounding.Mode.TowardZero);

    /// <summary>x / y, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__ddiv_rz")]
    public static double __ddiv_rz(double x, double y) => Directed.Divide(x, y, ExactRounding.Mode.TowardZero);

    /// <summary>1 / x, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__drcp_rz")]
    public static double __drcp_rz(double x) => Directed.Divide(1, x, ExactRounding.Mode.TowardZero);

    /// <summary>The square root of x, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dsqrt_rz")]
    public static double __dsqrt_rz(double x) => Directed.SquareRoot(x, ExactRounding.Mode.TowardZero);

    /// <summary>x * y + z, rounded once, toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fma_rz")]
    public static double __fma_rz(double x, double y, double z) =>
        Directed.FusedMultiplyAdd(x, y, z, ExactRounding.Mode.TowardZero);

    /// <summary>x * y + z, rounded once, toward zero; -ftz does not change it.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Compute fused multiply-add operation in round-towards-zero mode, ignoring -ftz=true compiler flag."
    /// </remarks>
    [CudaName("__fmaf_ieee_rz")]
    public static float __fmaf_ieee_rz(float x, float y, float z) =>
        Directed.FusedMultiplyAdd(x, y, z, ExactRounding.Mode.TowardZero);

    /// <summary>x + y, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dadd_ru")]
    public static double __dadd_ru(double x, double y) => Directed.Add(x, y, ExactRounding.Mode.Up);

    /// <summary>x - y, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dsub_ru")]
    public static double __dsub_ru(double x, double y) => Directed.Add(x, -y, ExactRounding.Mode.Up);

    /// <summary>x * y, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dmul_ru")]
    public static double __dmul_ru(double x, double y) => Directed.Multiply(x, y, ExactRounding.Mode.Up);

    /// <summary>x / y, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__ddiv_ru")]
    public static double __ddiv_ru(double x, double y) => Directed.Divide(x, y, ExactRounding.Mode.Up);

    /// <summary>1 / x, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__drcp_ru")]
    public static double __drcp_ru(double x) => Directed.Divide(1, x, ExactRounding.Mode.Up);

    /// <summary>The square root of x, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dsqrt_ru")]
    public static double __dsqrt_ru(double x) => Directed.SquareRoot(x, ExactRounding.Mode.Up);

    /// <summary>x * y + z, rounded once, up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fma_ru")]
    public static double __fma_ru(double x, double y, double z) =>
        Directed.FusedMultiplyAdd(x, y, z, ExactRounding.Mode.Up);

    /// <summary>x * y + z, rounded once, up; -ftz does not change it.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Compute fused multiply-add operation in round-up mode, ignoring -ftz=true compiler flag."
    /// </remarks>
    [CudaName("__fmaf_ieee_ru")]
    public static float __fmaf_ieee_ru(float x, float y, float z) =>
        Directed.FusedMultiplyAdd(x, y, z, ExactRounding.Mode.Up);

    /// <summary>x + y, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dadd_rd")]
    public static double __dadd_rd(double x, double y) => Directed.Add(x, y, ExactRounding.Mode.Down);

    /// <summary>x - y, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dsub_rd")]
    public static double __dsub_rd(double x, double y) => Directed.Add(x, -y, ExactRounding.Mode.Down);

    /// <summary>x * y, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dmul_rd")]
    public static double __dmul_rd(double x, double y) => Directed.Multiply(x, y, ExactRounding.Mode.Down);

    /// <summary>x / y, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__ddiv_rd")]
    public static double __ddiv_rd(double x, double y) => Directed.Divide(x, y, ExactRounding.Mode.Down);

    /// <summary>1 / x, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__drcp_rd")]
    public static double __drcp_rd(double x) => Directed.Divide(1, x, ExactRounding.Mode.Down);

    /// <summary>The square root of x, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__dsqrt_rd")]
    public static double __dsqrt_rd(double x) => Directed.SquareRoot(x, ExactRounding.Mode.Down);

    /// <summary>x * y + z, rounded once, down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__DOUBLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fma_rd")]
    public static double __fma_rd(double x, double y, double z) =>
        Directed.FusedMultiplyAdd(x, y, z, ExactRounding.Mode.Down);

    /// <summary>x * y + z, rounded once, down; -ftz does not change it.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// The page: "Compute fused multiply-add operation in round-down mode, ignoring -ftz=true compiler flag."
    /// </remarks>
    [CudaName("__fmaf_ieee_rd")]
    public static float __fmaf_ieee_rd(float x, float y, float z) =>
        Directed.FusedMultiplyAdd(x, y, z, ExactRounding.Mode.Down);
}
