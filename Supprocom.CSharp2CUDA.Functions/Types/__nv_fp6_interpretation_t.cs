namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's FP6 interpretation enumeration selecting E2M3 or E3M2 encoding.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>.</para>
/// </remarks>
[CudaName("__nv_fp6_interpretation_t")]
public enum __nv_fp6_interpretation_t
{
    /// <summary>Signed 6-bit format with 2 exponent bits and 3 fraction bits (bias 1).</summary>
    [CudaName("__NV_E2M3")]
    __NV_E2M3 = 0,

    /// <summary>Signed 6-bit format with 3 exponent bits and 2 fraction bits (bias 3).</summary>
    [CudaName("__NV_E3M2")]
    __NV_E3M2 = 1,
}
