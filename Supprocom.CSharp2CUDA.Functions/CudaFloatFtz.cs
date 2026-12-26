namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// The single-precision calls that nvcc's option -ftz changes, as they are with -ftz=true: a denormal input
/// or result becomes a zero with its sign. A result is taken for denormal after rounding. Use it instead of
/// <see cref="CudaFloat"/>, beside <see cref="CudaCalls"/>, with global using static.
/// </summary>
/// <remarks>
/// What this class can't do: C#'s own float operators and its implicit conversion from float to double don't
/// flush, while -ftz=true flushes them in CUDA. A kernel that needs that uses __fadd_rn and the like. The
/// conversion also happens in a call that mixes float and double, such as max(float, double).
/// These calls stay in <see cref="CudaCalls"/> and don't flush, because CUDA documents no rule for them: fmodf,
/// remainderf, remquof, fdimf, copysignf, nextafterf, frexpf, ldexpf, scalbnf, logbf, ilogbf, modff, nanf,
/// isfinite, isinf, isnan and signbit.
/// </remarks>
[CudaName("-ftz=true")]
public static partial class CudaFloatFtz
{
    internal static float Flush(float x) => float.IsSubnormal(x) ? MathF.CopySign(0, x) : x;
}
