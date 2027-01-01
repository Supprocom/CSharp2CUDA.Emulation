namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Device attribute identifiers queried by <see cref="CudaCalls.cudaDeviceGetAttribute"/>.</summary>
/// <remarks>
/// <para>Result: exact numeric values for the subset defined by CUDA's <c>cudaDeviceAttr</c> (CUDA defines no zero enumerator).</para>
/// <para>Source: CUDA Runtime API 13.5, "Data types used by CUDA Runtime", <c>cudaDeviceAttr</c>.</para>
/// </remarks>
[CudaName("cudaDeviceAttr")]
public enum cudaDeviceAttr
{
    /// <summary>Maximum number of threads per block.</summary>
    [CudaName("cudaDevAttrMaxThreadsPerBlock")]
    cudaDevAttrMaxThreadsPerBlock = 1,

    /// <summary>Maximum block dimension X.</summary>
    [CudaName("cudaDevAttrMaxBlockDimX")]
    cudaDevAttrMaxBlockDimX = 2,

    /// <summary>Maximum block dimension Y.</summary>
    [CudaName("cudaDevAttrMaxBlockDimY")]
    cudaDevAttrMaxBlockDimY = 3,

    /// <summary>Maximum block dimension Z.</summary>
    [CudaName("cudaDevAttrMaxBlockDimZ")]
    cudaDevAttrMaxBlockDimZ = 4,

    /// <summary>Maximum grid dimension X.</summary>
    [CudaName("cudaDevAttrMaxGridDimX")]
    cudaDevAttrMaxGridDimX = 5,

    /// <summary>Maximum grid dimension Y.</summary>
    [CudaName("cudaDevAttrMaxGridDimY")]
    cudaDevAttrMaxGridDimY = 6,

    /// <summary>Maximum grid dimension Z.</summary>
    [CudaName("cudaDevAttrMaxGridDimZ")]
    cudaDevAttrMaxGridDimZ = 7,

    /// <summary>Maximum shared memory available per block in bytes.</summary>
    [CudaName("cudaDevAttrMaxSharedMemoryPerBlock")]
    cudaDevAttrMaxSharedMemoryPerBlock = 8,

    /// <summary>Warp size in threads.</summary>
    [CudaName("cudaDevAttrWarpSize")]
    cudaDevAttrWarpSize = 10,

    /// <summary>Number of multiprocessors on the device.</summary>
    [CudaName("cudaDevAttrMultiProcessorCount")]
    cudaDevAttrMultiProcessorCount = 16,

    /// <summary>Major compute capability version number.</summary>
    [CudaName("cudaDevAttrComputeCapabilityMajor")]
    cudaDevAttrComputeCapabilityMajor = 75,

    /// <summary>Minor compute capability version number.</summary>
    [CudaName("cudaDevAttrComputeCapabilityMinor")]
    cudaDevAttrComputeCapabilityMinor = 76,

    /// <summary>Non-zero if the device supports cooperative kernel launches.</summary>
    [CudaName("cudaDevAttrCooperativeLaunch")]
    cudaDevAttrCooperativeLaunch = 95,

    /// <summary>Maximum opt-in shared memory per block in bytes.</summary>
    [CudaName("cudaDevAttrMaxSharedMemoryPerBlockOptin")]
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
}
