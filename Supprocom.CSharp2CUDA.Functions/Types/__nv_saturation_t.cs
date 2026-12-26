namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's saturation mode enumeration used by FP8 conversion intrinsics.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>.</para>
/// </remarks>
[CudaName("__nv_saturation_t")]
public enum __nv_saturation_t
{
    /// <summary>Do not saturate out-of-range values to finite maximum.</summary>
    [CudaName("__NV_NOSAT")]
    __NV_NOSAT = 0,

    /// <summary>Saturate out-of-range finite values and infinities to finite maximum.</summary>
    [CudaName("__NV_SATFINITE")]
    __NV_SATFINITE = 1,
}
