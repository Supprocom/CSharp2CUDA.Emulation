namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::thread_scope</c> (also visible under <c>cuda::std::</c>) specifying the synchronization domain of an atomic operation or fence.</summary>
/// <remarks>
/// <para>Named distinctly from <c>cuda::tiles::thread_scope</c> to avoid colliding in the shared namespace. Use member names rather than numeric values when interoperating with <c>__NV_THREAD_SCOPE_*</c> constants.</para>
/// <para>Result: exact enumerator names and libcu++ declaration order.</para>
/// <para>Source: libcu++ public documentation, Memory Model ("Thread Scopes"); CUDA C++ Programming Guide, Atomic Functions.</para>
/// </remarks>
[CudaName("cuda::thread_scope")]
public enum cuda_thread_scope
{
    /// <summary>Synchronizes across all threads in the system, including host and other devices.</summary>
    [CudaName("cuda::thread_scope_system")]
    thread_scope_system = 0,

    /// <summary>Synchronizes across all threads on the same CUDA device.</summary>
    [CudaName("cuda::thread_scope_device")]
    thread_scope_device = 1,

    /// <summary>Synchronizes across all threads in the same thread block cluster.</summary>
    [CudaName("cuda::thread_scope_cluster")]
    thread_scope_cluster = 2,

    /// <summary>Synchronizes across all threads in the same thread block.</summary>
    [CudaName("cuda::thread_scope_block")]
    thread_scope_block = 3,

    /// <summary>Applies only to the calling thread itself.</summary>
    [CudaName("cuda::thread_scope_thread")]
    thread_scope_thread = 4,
}
