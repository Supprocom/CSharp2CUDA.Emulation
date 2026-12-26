namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>PTX tag type for global memory state space (<c>cuda::ptx::space_global_t</c>).</summary>
/// <remarks>
/// <para>Result: exact marker type.</para>
/// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::space_global_t</c>; PTX ISA 9.5.</para>
/// </remarks>
[CudaName("cuda::ptx::space_global_t")]
public readonly record struct space_global_t;
