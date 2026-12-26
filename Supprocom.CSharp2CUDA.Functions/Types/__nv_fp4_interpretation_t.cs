namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's FP4 interpretation enumeration selecting E2M1 encoding.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>.</para>
/// </remarks>
[CudaName("__nv_fp4_interpretation_t")]
public enum __nv_fp4_interpretation_t
{
    /// <summary>Signed 4-bit format with 2 exponent bits and 1 fraction bit (bias 1).</summary>
    [CudaName("__NV_E2M1")]
    __NV_E2M1 = 0,
}
