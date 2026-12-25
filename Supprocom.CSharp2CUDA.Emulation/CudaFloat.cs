namespace Supprocom.CSharp2CUDA.Emulation;

/// <summary>
/// The single-precision calls that nvcc's option -ftz changes, as they are with its default, -ftz=false:
/// denormals are kept. Use it beside <see cref="CudaCalls"/>, with global using static.
/// </summary>
[CudaName("-ftz=false")]
public static partial class CudaFloat
{
}
