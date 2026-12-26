namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's rounding mode enumeration used by small-float conversion functions.</summary>
/// <remarks>
/// <para>The numeric values of the members are not promised by CUDA documentation; use the member names.</para>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API, floating-point conversion intrinsics.</para>
/// </remarks>
[CudaName("cudaRoundMode")]
public enum cudaRoundMode
{
    /// <summary>Round to nearest, ties to even.</summary>
    [CudaName("cudaRoundNearest")]
    cudaRoundNearest = 0,

    /// <summary>Round toward zero.</summary>
    [CudaName("cudaRoundZero")]
    cudaRoundZero = 1,

    /// <summary>Round toward positive infinity.</summary>
    [CudaName("cudaRoundPosInf")]
    cudaRoundPosInf = 2,

    /// <summary>Round toward negative infinity.</summary>
    [CudaName("cudaRoundMinInf")]
    cudaRoundMinInf = 3,
}
