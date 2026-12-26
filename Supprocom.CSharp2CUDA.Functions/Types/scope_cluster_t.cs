namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>PTX tag type for thread block cluster scope (<c>cuda::ptx::scope_cluster_t</c>).</summary>
/// <remarks>
/// <para>Result: exact marker type.</para>
/// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::scope_cluster_t</c>; PTX ISA 9.5.</para>
/// </remarks>
[CudaName("cuda::ptx::scope_cluster_t")]
public readonly record struct scope_cluster_t;
