namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaFloat
{
    /// <summary>x + y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fadd_rn")]
    public static float __fadd_rn(float x, float y) => x + y;

    /// <summary>x - y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fsub_rn")]
    public static float __fsub_rn(float x, float y) => x - y;

    /// <summary>x * y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fmul_rn")]
    public static float __fmul_rn(float x, float y) => x * y;

    /// <summary>x / y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fdiv_rn")]
    public static float __fdiv_rn(float x, float y) => x / y;

    /// <summary>1 / x, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__frcp_rn")]
    public static float __frcp_rn(float x) => 1 / x;

    /// <summary>The square root of x, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fsqrt_rn")]
    public static float __fsqrt_rn(float x) => MathF.Sqrt(x);

    /// <summary>x * y + z, rounded once, to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fmaf_rn")]
    public static float __fmaf_rn(float x, float y, float z) => CudaCalls.__fmaf_ieee_rn(x, y, z);

    /// <summary>x + y, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fadd_rz")]
    public static float __fadd_rz(float x, float y) => Directed.Add(x, y, ExactRounding.Mode.TowardZero);

    /// <summary>x - y, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fsub_rz")]
    public static float __fsub_rz(float x, float y) => Directed.Add(x, -y, ExactRounding.Mode.TowardZero);

    /// <summary>x * y, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fmul_rz")]
    public static float __fmul_rz(float x, float y) => Directed.Multiply(x, y, ExactRounding.Mode.TowardZero);

    /// <summary>x / y, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fdiv_rz")]
    public static float __fdiv_rz(float x, float y) => Directed.Divide(x, y, ExactRounding.Mode.TowardZero);

    /// <summary>1 / x, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__frcp_rz")]
    public static float __frcp_rz(float x) => Directed.Divide(1, x, ExactRounding.Mode.TowardZero);

    /// <summary>The square root of x, rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fsqrt_rz")]
    public static float __fsqrt_rz(float x) => Directed.SquareRoot(x, ExactRounding.Mode.TowardZero);

    /// <summary>x * y + z, rounded once, toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fmaf_rz")]
    public static float __fmaf_rz(float x, float y, float z) => CudaCalls.__fmaf_ieee_rz(x, y, z);

    /// <summary>x + y, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fadd_ru")]
    public static float __fadd_ru(float x, float y) => Directed.Add(x, y, ExactRounding.Mode.Up);

    /// <summary>x - y, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fsub_ru")]
    public static float __fsub_ru(float x, float y) => Directed.Add(x, -y, ExactRounding.Mode.Up);

    /// <summary>x * y, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fmul_ru")]
    public static float __fmul_ru(float x, float y) => Directed.Multiply(x, y, ExactRounding.Mode.Up);

    /// <summary>x / y, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fdiv_ru")]
    public static float __fdiv_ru(float x, float y) => Directed.Divide(x, y, ExactRounding.Mode.Up);

    /// <summary>1 / x, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__frcp_ru")]
    public static float __frcp_ru(float x) => Directed.Divide(1, x, ExactRounding.Mode.Up);

    /// <summary>The square root of x, rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fsqrt_ru")]
    public static float __fsqrt_ru(float x) => Directed.SquareRoot(x, ExactRounding.Mode.Up);

    /// <summary>x * y + z, rounded once, up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fmaf_ru")]
    public static float __fmaf_ru(float x, float y, float z) => CudaCalls.__fmaf_ieee_ru(x, y, z);

    /// <summary>x + y, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fadd_rd")]
    public static float __fadd_rd(float x, float y) => Directed.Add(x, y, ExactRounding.Mode.Down);

    /// <summary>x - y, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fsub_rd")]
    public static float __fsub_rd(float x, float y) => Directed.Add(x, -y, ExactRounding.Mode.Down);

    /// <summary>x * y, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fmul_rd")]
    public static float __fmul_rd(float x, float y) => Directed.Multiply(x, y, ExactRounding.Mode.Down);

    /// <summary>x / y, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fdiv_rd")]
    public static float __fdiv_rd(float x, float y) => Directed.Divide(x, y, ExactRounding.Mode.Down);

    /// <summary>1 / x, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__frcp_rd")]
    public static float __frcp_rd(float x) => Directed.Divide(1, x, ExactRounding.Mode.Down);

    /// <summary>The square root of x, rounded down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fsqrt_rd")]
    public static float __fsqrt_rd(float x) => Directed.SquareRoot(x, ExactRounding.Mode.Down);

    /// <summary>x * y + z, rounded once, down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__fmaf_rd")]
    public static float __fmaf_rd(float x, float y, float z) => CudaCalls.__fmaf_ieee_rd(x, y, z);

    /// <summary>1 / sqrt(x), rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html; IEEE 754.
    /// </remarks>
    [CudaName("__frsqrt_rn")]
    public static float __frsqrt_rn(float x) => Directed.ReciprocalSquareRoot(x, ExactRounding.Mode.NearestEven);
}
