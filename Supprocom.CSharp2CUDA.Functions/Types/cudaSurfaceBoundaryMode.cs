namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Boundary handling modes for CUDA surface reads and writes.</summary>
/// <remarks>
/// <para>Result: exact enum values.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaSurfaceBoundaryMode</c>.</para>
/// </remarks>
[CudaName("cudaSurfaceBoundaryMode")]
public enum cudaSurfaceBoundaryMode
{
    /// <summary>Out-of-bounds reads return zero and writes are ignored.</summary>
    [CudaName("cudaBoundaryModeZero")]
    cudaBoundaryModeZero = 0,

    /// <summary>Out-of-bounds coordinates are clamped to the valid surface range.</summary>
    [CudaName("cudaBoundaryModeClamp")]
    cudaBoundaryModeClamp = 1,

    /// <summary>Out-of-bounds accesses raise an exception.</summary>
    [CudaName("cudaBoundaryModeTrap")]
    cudaBoundaryModeTrap = 2,
}
