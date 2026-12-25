namespace Supprocom.CSharp2CUDA.Emulation;

/// <summary>
/// The single-precision calls that nvcc's option -ftz changes, as they are with -ftz=true: a denormal input
/// or result becomes a zero with its sign. A result is taken for denormal after rounding. Use it instead of
/// <see cref="CudaFloat"/>, beside <see cref="Cuda"/>, with global using static.
/// </summary>
[CudaName("-ftz=true")]
public static partial class CudaFloatFtz
{
    internal static float Flush(float x) => float.IsSubnormal(x) ? MathF.CopySign(0, x) : x;
}
