using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::arch_traits</c> populated with compute capability 9.0 (<c>sm_90</c>) hardware limits and feature flags.</summary>
/// <remarks>
/// <para>Use <c>new arch_traits()</c> or <see cref="CudaCalls.current_arch_traits"/> to obtain the compute capability 9.0 values; <c>default(arch_traits)</c> leaves all fields zero or <see langword="false"/>.</para>
/// <para>Result: exact for compute capability 9.0 (<c>sm_90</c>).</para>
/// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>), Hopper Tuning Guide, Cooperative Groups, and libcu++ <c>cuda::arch_traits</c>.</para>
/// </remarks>
[CudaName("cuda::arch_traits")]
[StructLayout(LayoutKind.Sequential)]
public readonly record struct arch_traits
{
    // UGG override: UGG7001
    // Why: these are the fixed compute capability 9.0 (sm_90) architectural limits published in the CUDA C++ Programming Guide and Hopper Tuning Guide; other values no longer describe sm_90.
    private const int
        Sm90MaxThreadsPerBlock = 1024,
        Sm90MaxThreadsPerMultiprocessor = 2048,
        Sm90MaxWarpsPerMultiprocessor = 64,
        Sm90MaxBlocksPerMultiprocessor = 32,
        Sm90MaxRegistersPerBlock = 65536,
        Sm90MaxRegistersPerMultiprocessor = 65536,
        Sm90MaxRegistersPerThread = 255,
        Sm90MaxSharedMemoryPerBlock = 49152,
        Sm90MaxSharedMemoryPerBlockOptIn = 232448,
        Sm90MaxSharedMemoryPerMultiprocessor = 233472,
        Sm90ReservedSharedMemoryPerBlock = 1024,
        Sm90TotalConstantMemory = 65536,
        Sm90WarpSize = 32,
        Sm90ComputeCapabilityMajor = 9,
        Sm90ComputeCapabilityMinor = 0,
        Sm90MaxClusterSize = 8,
        Sm90MaxNonPortableClusterSize = 16;

    /// <summary>Maximum number of threads allowed in a thread block (1024).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("max_threads_per_block")]
    public readonly int max_threads_per_block;

    /// <summary>Maximum number of resident threads per multiprocessor (2048).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("max_threads_per_multiprocessor")]
    public readonly int max_threads_per_multiprocessor;

    /// <summary>Maximum number of resident warps per multiprocessor (64).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("max_warps_per_multiprocessor")]
    public readonly int max_warps_per_multiprocessor;

    /// <summary>Maximum number of resident thread blocks per multiprocessor (32).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("max_blocks_per_multiprocessor")]
    public readonly int max_blocks_per_multiprocessor;

    /// <summary>Maximum number of 32-bit registers available to a thread block (65536).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("max_registers_per_block")]
    public readonly int max_registers_per_block;

    /// <summary>Maximum number of 32-bit registers available per multiprocessor (65536).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("max_registers_per_multiprocessor")]
    public readonly int max_registers_per_multiprocessor;

    /// <summary>Maximum number of 32-bit registers available to a single thread (255).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("max_registers_per_thread")]
    public readonly int max_registers_per_thread;

    /// <summary>Default maximum shared memory per thread block in bytes (49152).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("max_shared_memory_per_block")]
    public readonly int max_shared_memory_per_block;

    /// <summary>Maximum opt-in shared memory per thread block in bytes (232448).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("max_shared_memory_per_block_optin")]
    public readonly int max_shared_memory_per_block_optin;

    /// <summary>Maximum shared memory per multiprocessor in bytes (233472).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("max_shared_memory_per_multiprocessor")]
    public readonly int max_shared_memory_per_multiprocessor;

    /// <summary>Shared memory reserved by the driver per thread block in bytes (1024).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("reserved_shared_memory_per_block")]
    public readonly int reserved_shared_memory_per_block;

    /// <summary>Total constant memory in bytes (65536).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("total_constant_memory")]
    public readonly int total_constant_memory;

    /// <summary>Number of threads in a warp (32).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("warp_size")]
    public readonly int warp_size;

    /// <summary>Major compute capability number (9).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("compute_capability_major")]
    public readonly int compute_capability_major;

    /// <summary>Minor compute capability number (0).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("compute_capability_minor")]
    public readonly int compute_capability_minor;

    /// <summary>Whether thread block clusters are supported (<see langword="true"/> on <c>sm_90</c>).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>); libcu++ <c>cuda::arch_traits</c>.</para>
    /// </remarks>
    [CudaName("cluster_supported")]
    public readonly bool cluster_supported;

    /// <summary>Maximum portable thread block cluster size (8).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: Hopper Tuning Guide; CUDA C++ Programming Guide, Thread Block Clusters.</para>
    /// </remarks>
    [CudaName("max_cluster_size")]
    public readonly int max_cluster_size;

    /// <summary>Maximum opt-in non-portable thread block cluster size (16).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: Hopper Tuning Guide; CUDA C++ Programming Guide, Thread Block Clusters.</para>
    /// </remarks>
    [CudaName("max_non_portable_cluster_size")]
    public readonly int max_non_portable_cluster_size;

    /// <summary>Whether hardware warp reduction instructions (<c>redux.sync</c>) are supported (<see langword="true"/> on <c>sm_90</c>).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Cooperative Groups; libcu++ <c>cuda::arch_traits</c>.</para>
    /// </remarks>
    [CudaName("redux_intrinsic")]
    public readonly bool redux_intrinsic;

    /// <summary>Whether hardware asynchronous copy instructions (<c>cp.async</c>) are supported (<see langword="true"/> on <c>sm_90</c>).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Asynchronous Data Copies; libcu++ <c>cuda::arch_traits</c>.</para>
    /// </remarks>
    [CudaName("cp_async_supported")]
    public readonly bool cp_async_supported;

    /// <summary>Whether the Tensor Memory Accelerator (TMA) is supported (<see langword="true"/> on <c>sm_90</c>).</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Tensor Memory Accelerator; libcu++ <c>cuda::arch_traits</c>.</para>
    /// </remarks>
    [CudaName("tma_supported")]
    public readonly bool tma_supported;

    /// <summary>Initializes an instance with compute capability 9.0 (<c>sm_90</c>) trait values.</summary>
    /// <remarks>
    /// <para>Result: exact for <c>sm_90</c>.</para>
    /// <para>Source: CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>); Hopper Tuning Guide.</para>
    /// </remarks>
    public arch_traits()
    {
        max_threads_per_block = Sm90MaxThreadsPerBlock;
        max_threads_per_multiprocessor = Sm90MaxThreadsPerMultiprocessor;
        max_warps_per_multiprocessor = Sm90MaxWarpsPerMultiprocessor;
        max_blocks_per_multiprocessor = Sm90MaxBlocksPerMultiprocessor;
        max_registers_per_block = Sm90MaxRegistersPerBlock;
        max_registers_per_multiprocessor = Sm90MaxRegistersPerMultiprocessor;
        max_registers_per_thread = Sm90MaxRegistersPerThread;
        max_shared_memory_per_block = Sm90MaxSharedMemoryPerBlock;
        max_shared_memory_per_block_optin = Sm90MaxSharedMemoryPerBlockOptIn;
        max_shared_memory_per_multiprocessor = Sm90MaxSharedMemoryPerMultiprocessor;
        reserved_shared_memory_per_block = Sm90ReservedSharedMemoryPerBlock;
        total_constant_memory = Sm90TotalConstantMemory;
        warp_size = Sm90WarpSize;
        compute_capability_major = Sm90ComputeCapabilityMajor;
        compute_capability_minor = Sm90ComputeCapabilityMinor;
        cluster_supported = true;
        max_cluster_size = Sm90MaxClusterSize;
        max_non_portable_cluster_size = Sm90MaxNonPortableClusterSize;
        redux_intrinsic = true;
        cp_async_supported = true;
        tma_supported = true;
    }
}
