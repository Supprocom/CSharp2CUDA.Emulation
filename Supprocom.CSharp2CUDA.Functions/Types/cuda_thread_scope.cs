namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::thread_scope</c> enumeration defining synchronization visibility scopes.</summary>
/// <remarks>
/// <para>
/// Named <c>cuda_thread_scope</c> in C# to avoid colliding with <c>cuda::tiles::thread_scope</c>.
/// On the processor, all scopes execute with host-wide memory ordering.
/// </para>
/// <para>Result: exact scope enumeration matching libcu++ <c>cuda::thread_scope</c>.</para>
/// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::thread_scope</c> (NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>, Apache-2.0 WITH LLVM-exception).</para>
/// </remarks>
[CudaName("cuda::thread_scope")]
public enum cuda_thread_scope
{
    /// <summary>Visible to all CPU and GPU threads in the system.</summary>
    [CudaName("thread_scope_system")]
    thread_scope_system = 0,

    /// <summary>Visible to all threads on the same GPU device.</summary>
    [CudaName("thread_scope_device")]
    thread_scope_device = 1,

    /// <summary>Visible to all threads in the same thread block.</summary>
    [CudaName("thread_scope_block")]
    thread_scope_block = 2,

    /// <summary>Restricted to the calling thread.</summary>
    [CudaName("thread_scope_thread")]
    thread_scope_thread = 3,

    /// <summary>Visible to all threads in the same thread block cluster.</summary>
    [CudaName("thread_scope_cluster")]
    thread_scope_cluster = 4,
}
