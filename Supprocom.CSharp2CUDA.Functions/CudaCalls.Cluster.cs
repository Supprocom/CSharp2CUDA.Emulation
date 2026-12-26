namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    // UGG override: UGG7001
    // Why: 14 is the CUDA Runtime API enum value of cudaFuncAttributeNonPortableClusterSizeAllowed (CUDA 13.5 §6.27).
    /// <summary>
    /// CUDA function attribute allowing a kernel to be launched with non-portable cluster sizes up to 16 blocks.
    /// </summary>
    /// <remarks>
    /// <para>Result: exact enum value (14).</para>
    /// <para>Source: CUDA Runtime API 13.5, <c>cudaFuncAttribute</c> §6.27; Hopper and Blackwell Tuning Guides §1.4.1.3.</para>
    /// </remarks>
    [CudaName("cudaFuncAttributeNonPortableClusterSizeAllowed")]
    public const int cudaFuncAttributeNonPortableClusterSizeAllowed = 14;

    /// <summary>Sets a CUDA kernel attribute on <paramref name="func"/>.</summary>
    /// <param name="func">The kernel delegate whose method carries the attribute.</param>
    /// <param name="attr">The attribute identifier (currently <see cref="cudaFuncAttributeNonPortableClusterSizeAllowed"/>).</param>
    /// <param name="value">The attribute value (0 to disallow, 1 to allow non-portable cluster sizes up to 16).</param>
    /// <returns>0 on success (<c>cudaSuccess</c>), or 1 (<c>cudaErrorInvalidValue</c>) for an unsupported attribute or value.</returns>
    /// <remarks>
    /// <para>Result: exact for <see cref="cudaFuncAttributeNonPortableClusterSizeAllowed"/>.</para>
    /// <para>Source: CUDA Runtime API 13.5, <c>cudaFuncSetAttribute</c>; Hopper and Blackwell Tuning Guides §1.4.1.3.</para>
    /// </remarks>
    [CudaName("cudaFuncSetAttribute")]
    public static int cudaFuncSetAttribute(Action func, int attr, int value)
    {
        ArgumentNullException.ThrowIfNull(func);
        if (attr != cudaFuncAttributeNonPortableClusterSizeAllowed || value is not (0 or 1))
        {
            return 1;
        }

        ClusterRuntime.SetNonPortableClusterSizeAllowed(func.Method, value);
        return 0;
    }

    /// <summary>
    /// Runs <paramref name="kernel"/> with all blocks of each cluster executing concurrently, clusters running one
    /// after another (x fastest).
    /// </summary>
    /// <param name="grid">The number of blocks in the grid.</param>
    /// <param name="block">The number of threads in each block.</param>
    /// <param name="cluster">The number of blocks in each cluster.</param>
    /// <param name="kernel">What each thread does.</param>
    /// <remarks>
    /// <para>
    /// A cluster component of 0, a grid not divisible by <paramref name="cluster"/>, or a mismatch with
    /// <see cref="ClusterDimsAttribute"/> on <c>kernel.Method</c> throws <see cref="ArgumentException"/>. A cluster
    /// size above 8 blocks (or above 16 when <see cref="cudaFuncAttributeNonPortableClusterSizeAllowed"/> is set to 1)
    /// throws <see cref="ArgumentOutOfRangeException"/>.
    /// </para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Thread Block Clusters"; Hopper and Blackwell Tuning Guides §1.4.1.3.</para>
    /// </remarks>
    [CudaName("cudaLaunchAttributeClusterDimension")]
    public static void launch(dim3 grid, dim3 block, dim3 cluster, Action kernel) =>
        ClusterRuntime.Run(grid, block, 0, kernel, cluster, isCooperative: false);

    /// <summary>
    /// Runs <paramref name="kernel"/> with all blocks of each cluster executing concurrently and dynamic shared
    /// memory allocated per block.
    /// </summary>
    /// <param name="grid">The number of blocks in the grid.</param>
    /// <param name="block">The number of threads in each block.</param>
    /// <param name="cluster">The number of blocks in each cluster.</param>
    /// <param name="sharedBytes">The dynamic shared memory size in bytes for each block.</param>
    /// <param name="kernel">What each thread does.</param>
    /// <remarks>
    /// <para>
    /// A cluster component of 0, a grid not divisible by <paramref name="cluster"/>, or a mismatch with
    /// <see cref="ClusterDimsAttribute"/> on <c>kernel.Method</c> throws <see cref="ArgumentException"/>. A cluster
    /// size above 8 blocks (or above 16 when <see cref="cudaFuncAttributeNonPortableClusterSizeAllowed"/> is set to 1)
    /// throws <see cref="ArgumentOutOfRangeException"/>.
    /// </para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Thread Block Clusters"; Hopper and Blackwell Tuning Guides §1.4.1.3.</para>
    /// </remarks>
    [CudaName("cudaLaunchAttributeClusterDimension")]
    public static void launch(dim3 grid, dim3 block, dim3 cluster, int sharedBytes, Action kernel) =>
        ClusterRuntime.Run(grid, block, sharedBytes, kernel, cluster, isCooperative: false);

    /// <summary>Returns the cooperative group representing all threads in the calling thread's cluster.</summary>
    /// <remarks>
    /// <para>A launch without a cluster size behaves as a cluster of (1, 1, 1).</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Cluster Group".</para>
    /// </remarks>
    [CudaName("cooperative_groups::this_cluster")]
    public static cluster_group this_cluster() => new(CudaThread.Current.Block);
}
