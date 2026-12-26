namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA Tile subnormal rounding mode enumeration.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::subnormals_rounding_mode</c>.</para>
/// </remarks>
[CudaName("cuda::tiles::subnormals_rounding_mode")]
public enum subnormals_rounding_mode
{
    /// <summary>Preserve subnormal floating-point values.</summary>
    [CudaName("cuda::tiles::subnormals_rounding_mode::preserve_subnormals")]
    preserve_subnormals = 0,

    /// <summary>Flush subnormal floating-point values to zero (preserving sign).</summary>
    [CudaName("cuda::tiles::subnormals_rounding_mode::round_subnormals_to_zero")]
    round_subnormals_to_zero = 1,
}
