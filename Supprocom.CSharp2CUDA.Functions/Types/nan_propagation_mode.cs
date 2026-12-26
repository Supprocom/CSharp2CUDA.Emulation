namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA Tile NaN propagation mode enumeration.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::nan_propagation_mode</c>.</para>
/// </remarks>
[CudaName("cuda::tiles::nan_propagation_mode")]
public enum nan_propagation_mode
{
    /// <summary>Return the numeric operand when only one operand is NaN.</summary>
    [CudaName("cuda::tiles::nan_propagation_mode::suppress_nan")]
    suppress_nan = 0,

    /// <summary>Return NaN when either operand is NaN.</summary>
    [CudaName("cuda::tiles::nan_propagation_mode::propagate_nan")]
    propagate_nan = 1,
}
