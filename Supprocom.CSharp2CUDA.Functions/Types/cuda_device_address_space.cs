namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::device::address_space</c> enumeration identifying GPU memory state spaces.</summary>
/// <remarks>
/// <para>No <c>generic</c> enumerator exists in libcu++; <see cref="cluster_shared"/> represents the cluster shared window within the shared state space on compute capability 9.0 and falls through to shared on earlier architectures.</para>
/// <para>Result: exact enumerator names and numeric values.</para>
/// <para>Source: libcu++ public documentation (<c>cuda::device::address_space</c>, <c>is_address_from</c>); PTX ISA 9.5, State Spaces.</para>
/// </remarks>
[CudaName("cuda::device::address_space")]
public enum cuda_device_address_space
{
    /// <summary>Global memory state space.</summary>
    [CudaName("cuda::device::address_space::global")]
    global = 0,

    /// <summary>Shared memory state space.</summary>
    [CudaName("cuda::device::address_space::shared")]
    shared = 1,

    /// <summary>Constant memory state space.</summary>
    [CudaName("cuda::device::address_space::constant")]
    constant = 2,

    /// <summary>Local memory state space.</summary>
    [CudaName("cuda::device::address_space::local")]
    local = 3,

    /// <summary>Kernel parameter state space annotated with <c>__grid_constant__</c>.</summary>
    [CudaName("cuda::device::address_space::grid_constant")]
    grid_constant = 4,

    /// <summary>Cluster shared window inside the shared memory state space.</summary>
    [CudaName("cuda::device::address_space::cluster_shared")]
    cluster_shared = 5,
}
