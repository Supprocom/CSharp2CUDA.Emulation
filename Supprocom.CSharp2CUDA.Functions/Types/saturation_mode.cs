namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA Tile saturation mode enumeration.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::saturation_mode</c>.</para>
/// </remarks>
[CudaName("cuda::tiles::saturation_mode")]
public enum saturation_mode
{
    /// <summary>Do not saturate overflowing values to finite extrema.</summary>
    [CudaName("cuda::tiles::saturation_mode::saturate_none")]
    saturate_none = 0,

    /// <summary>Saturate overflowing finite values and infinities to finite extrema.</summary>
    [CudaName("cuda::tiles::saturation_mode::saturate_finite")]
    saturate_finite = 1,
}
