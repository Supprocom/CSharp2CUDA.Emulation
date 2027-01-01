namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Special device stream used to queue a tail launch of a CUDA graph execution handle.</summary>
    /// <remarks>
    /// <para>Result: opaque handle representing CUDA's <c>cudaStreamGraphTailLaunch</c>.</para>
    /// <para>Source: CUDA Programming Guide 13.5, "Device Graph Launch".</para>
    /// </remarks>
    [CudaName("cudaStreamGraphTailLaunch")]
    public static cudaStream_t cudaStreamGraphTailLaunch => DeviceRuntime.StreamGraphTailLaunch;

    /// <summary>Special device stream used for fire-and-forget device graph launches.</summary>
    /// <remarks>
    /// <para>Result: opaque handle representing CUDA's <c>cudaStreamGraphFireAndForget</c>.</para>
    /// <para>Source: CUDA Programming Guide 13.5, "Device Graph Launch".</para>
    /// </remarks>
    [CudaName("cudaStreamGraphFireAndForget")]
    public static cudaStream_t cudaStreamGraphFireAndForget => DeviceRuntime.StreamGraphFireAndForget;

    /// <summary>Special device stream used for sibling fire-and-forget device graph launches.</summary>
    /// <remarks>
    /// <para>Result: opaque handle representing CUDA's <c>cudaStreamGraphFireAndForgetAsSibling</c>.</para>
    /// <para>Source: CUDA Programming Guide 13.5, "Device Graph Launch".</para>
    /// </remarks>
    [CudaName("cudaStreamGraphFireAndForgetAsSibling")]
    public static cudaStream_t cudaStreamGraphFireAndForgetAsSibling => DeviceRuntime.StreamGraphFireAndForgetAsSibling;

    /// <summary>Signals that the primary kernel's dependent writes are ready for a programmatic secondary launch.</summary>
    /// <remarks>
    /// <para>
    /// Launches execute sequentially in this library (one order CUDA allows, as concurrency is not guaranteed), so
    /// this trigger has no further effect.
    /// </para>
    /// <para>Result: valid sequential no-op.</para>
    /// <para>Source: CUDA Programming Guide 13.5, "Programmatic Dependent Launch and Synchronization".</para>
    /// </remarks>
    [CudaName("cudaTriggerProgrammaticLaunchCompletion")]
    public static void cudaTriggerProgrammaticLaunchCompletion()
    {
        CudaThread.ThrowIfStopped();
        Interlocked.MemoryBarrier();
    }

    /// <summary>Waits until prerequisite launches have completed and their writes are visible.</summary>
    /// <remarks>
    /// <para>
    /// Launches execute sequentially in this library, so prerequisite writes are already complete when the secondary
    /// kernel begins.
    /// </para>
    /// <para>Result: returns immediately with prior launch writes visible.</para>
    /// <para>Source: CUDA Programming Guide 13.5, "Programmatic Dependent Launch and Synchronization".</para>
    /// </remarks>
    [CudaName("cudaGridDependencySynchronize")]
    public static void cudaGridDependencySynchronize()
    {
        CudaThread.ThrowIfStopped();
        Interlocked.MemoryBarrier();
    }

    /// <summary>Sets the condition value stored in a graph conditional handle.</summary>
    /// <param name="handle">Conditional handle created on the host.</param>
    /// <param name="value">New unsigned integer condition value.</param>
    /// <remarks>
    /// <para>
    /// In CUDA Programming Guide 13.5 §4.2.4.1, a handle created without <c>cudaGraphCondAssignDefault</c> starts
    /// with an undefined value; see <see cref="cudaGraphConditionalHandle"/> for how default resets are applied here.
    /// </para>
    /// <para>Result: exact store visible to host code via <see cref="cudaGraphConditionalHandle.Value"/>.</para>
    /// <para>Source: CUDA Programming Guide 13.5, §4.2.4.1 "Conditional Graph Nodes"; CUDA Runtime API 13.5, <c>cudaGraphSetConditional</c>.</para>
    /// </remarks>
    [CudaName("cudaGraphSetConditional")]
    public static void cudaGraphSetConditional(cudaGraphConditionalHandle handle, uint value)
    {
        ArgumentNullException.ThrowIfNull(handle);
        handle.SetFromDevice(value);
    }

    /// <summary>Queues a device-side launch of <paramref name="graphExec"/> to run after the current grid completes.</summary>
    /// <param name="graphExec">Executable graph handle created on the host.</param>
    /// <param name="stream">One of <see cref="cudaStreamGraphTailLaunch"/>, <see cref="cudaStreamGraphFireAndForget"/>, or <see cref="cudaStreamGraphFireAndForgetAsSibling"/>.</param>
    /// <returns>0 on success, 1 if <paramref name="graphExec"/> is <see langword="null"/> or already queued/running, 400 for an invalid stream or a call outside a kernel, or 701 if the pending launch queue is full.</returns>
    /// <remarks>
    /// <para>
    /// The graph executes once after the launching grid finishes, resetting any associated
    /// <see cref="cudaGraphConditionalHandle"/> instances to their default values before invoking its action.
    /// </para>
    /// <para>Result: single-flight tail launch matching CUDA's device graph launch rules.</para>
    /// <para>Source: CUDA Programming Guide 13.5, "Device Graph Launch"; CUDA Runtime API 13.5, <c>cudaGraphLaunch</c>.</para>
    /// </remarks>
    [CudaName("cudaGraphLaunch")]
    public static int cudaGraphLaunch(cudaGraphExec_t? graphExec, cudaStream_t stream) =>
        DeviceRuntime.LaunchGraph(graphExec, stream);
}
