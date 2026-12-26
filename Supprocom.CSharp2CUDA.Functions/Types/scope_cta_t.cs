namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>PTX tag type for CTA (thread block) scope (<c>cuda::ptx::scope_cta_t</c>).</summary>
/// <remarks>
/// <para>Result: exact marker type.</para>
/// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::scope_cta_t</c>; PTX ISA 9.5.</para>
/// </remarks>
[CudaName("cuda::ptx::scope_cta_t")]
public readonly record struct scope_cta_t;
