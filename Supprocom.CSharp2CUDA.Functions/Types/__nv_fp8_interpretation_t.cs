namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's FP8 interpretation enumeration selecting E4M3 or E5M2 encoding.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>.</para>
/// </remarks>
[CudaName("__nv_fp8_interpretation_t")]
public enum __nv_fp8_interpretation_t
{
    /// <summary>Signed 8-bit format with 4 exponent bits and 3 fraction bits (bias 7).</summary>
    [CudaName("__NV_E4M3")]
    __NV_E4M3 = 0,

    /// <summary>Signed 8-bit format with 5 exponent bits and 2 fraction bits (bias 15).</summary>
    [CudaName("__NV_E5M2")]
    __NV_E5M2 = 1,
}
