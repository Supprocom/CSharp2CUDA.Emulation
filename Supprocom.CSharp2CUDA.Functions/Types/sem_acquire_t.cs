namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>PTX tag type for acquire memory ordering (<c>cuda::ptx::sem_acquire_t</c>).</summary>
/// <remarks>
/// <para>Result: exact marker type.</para>
/// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::sem_acquire_t</c>; PTX ISA 9.5.</para>
/// </remarks>
[CudaName("cuda::ptx::sem_acquire_t")]
public readonly record struct sem_acquire_t;
