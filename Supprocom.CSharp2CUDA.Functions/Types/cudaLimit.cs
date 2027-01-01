namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Device runtime resource limit identifiers queried or configured by <see cref="CudaCalls.cudaDeviceGetLimit"/> and <see cref="CudaCalls.cudaDeviceSetLimit"/>.</summary>
/// <remarks>
/// <para>Result: exact numeric values for the subset defined by CUDA's <c>cudaLimit</c> (CUDA defines no zero enumerator for this subset).</para>
/// <para>Source: CUDA Runtime API 13.5, "Data types used by CUDA Runtime", <c>cudaLimit</c>.</para>
/// </remarks>
[CudaName("cudaLimit")]
public enum cudaLimit
{
    /// <summary>Size in bytes of the FIFO buffer used by device-side <c>printf</c>.</summary>
    [CudaName("cudaLimitPrintfFifoSize")]
    cudaLimitPrintfFifoSize = 1,

    /// <summary>Size in bytes of the device heap used by <c>malloc</c> and <c>new</c>.</summary>
    [CudaName("cudaLimitMallocHeapSize")]
    cudaLimitMallocHeapSize = 2,

    /// <summary>Maximum number of pending device runtime child launches.</summary>
    [CudaName("cudaLimitDevRuntimePendingLaunchCount")]
    cudaLimitDevRuntimePendingLaunchCount = 4,
}
