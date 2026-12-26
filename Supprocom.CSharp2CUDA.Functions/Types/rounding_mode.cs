namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA Tile rounding mode enumeration.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::rounding_mode</c>.</para>
/// </remarks>
[CudaName("cuda::tiles::rounding_mode")]
public enum rounding_mode
{
    /// <summary>Round to nearest value, ties to even.</summary>
    [CudaName("cuda::tiles::rounding_mode::round_ties_to_even")]
    round_ties_to_even = 0,

    /// <summary>Round toward zero (truncate).</summary>
    [CudaName("cuda::tiles::rounding_mode::round_toward_zero")]
    round_toward_zero = 1,

    /// <summary>Round toward negative infinity.</summary>
    [CudaName("cuda::tiles::rounding_mode::round_toward_negative")]
    round_toward_negative = 2,

    /// <summary>Round toward positive infinity.</summary>
    [CudaName("cuda::tiles::rounding_mode::round_toward_positive")]
    round_toward_positive = 3,

    /// <summary>Approximate rounding mode (mapped to ties-to-even in this implementation).</summary>
    [CudaName("cuda::tiles::rounding_mode::round_approximate")]
    round_approximate = 4,

    /// <summary>Full-range rounding mode (mapped to ties-to-even in this implementation).</summary>
    [CudaName("cuda::tiles::rounding_mode::round_full")]
    round_full = 5,

    /// <summary>Round to nearest value, ties away from zero.</summary>
    [CudaName("cuda::tiles::rounding_mode::round_ties_to_away")]
    round_ties_to_away = 6,
}
