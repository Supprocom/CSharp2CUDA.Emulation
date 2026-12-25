namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaFloat
{
    // The top of the interval [+0, 1] that __saturatef clamps to.
    private static readonly float SaturationTop = float.CreateChecked(decimal.One);

    /// <summary>Absolute value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("fabsf")]
    public static float fabsf(float x) => MathF.Abs(x);

    /// <summary>x * y + z, rounded once, to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("fmaf")]
    public static float fmaf(float x, float y, float z) => MathF.FusedMultiplyAdd(x, y, z);

    /// <summary>The larger argument; a NaN counts as missing, and +0 is larger than -0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html; PTX ISA, max.
    /// </remarks>
    [CudaName("fmaxf")]
    public static float fmaxf(float x, float y) => float.MaxNumber(x, y);

    /// <summary>The smaller argument; a NaN counts as missing, and -0 is smaller than +0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html; PTX ISA, min.
    /// </remarks>
    [CudaName("fminf")]
    public static float fminf(float x, float y) => float.MinNumber(x, y);

    /// <summary>The same as fmaxf.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("max")]
    public static float max(float a, float b) => fmaxf(a, b);

    /// <summary>The same as fminf.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("min")]
    public static float min(float a, float b) => fminf(a, b);

    /// <summary>Square root, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html; IEEE 754 squareRoot.
    /// </remarks>
    [CudaName("sqrtf")]
    public static float sqrtf(float x) => MathF.Sqrt(x);

    /// <summary>The smallest integer not less than x.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("ceilf")]
    public static float ceilf(float x) => MathF.Ceiling(x);

    /// <summary>The largest integer not greater than x.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("floorf")]
    public static float floorf(float x) => MathF.Floor(x);

    /// <summary>Clamps x to [+0, 1]; a NaN gives +0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__SINGLE.html.
    /// </remarks>
    [CudaName("__saturatef")]
    public static float __saturatef(float x) => x > 0 ? MathF.Min(x, SaturationTop) : 0;

    /// <summary>x / y, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("fdividef")]
    public static float fdividef(float x, float y) => x / y;
}
