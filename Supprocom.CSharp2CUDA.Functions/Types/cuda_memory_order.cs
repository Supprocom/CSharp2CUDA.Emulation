namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::std::memory_order</c> (also aliased as <c>cuda::memory_order</c>) specifying atomic memory ordering.</summary>
/// <remarks>
/// <para>Named distinctly from <c>cuda::tiles::memory_order</c> to avoid colliding in the shared namespace.</para>
/// <para>Result: exact enumerator names and C++20/libcu++ ordering values.</para>
/// <para>Source: libcu++ public documentation (<c>cuda::std::memory_order</c>); C++20 standard, [atomics.order].</para>
/// </remarks>
[CudaName("cuda::std::memory_order")]
public enum cuda_memory_order
{
    /// <summary>No ordering constraints beyond atomicity of the operation itself.</summary>
    [CudaName("cuda::std::memory_order_relaxed")]
    memory_order_relaxed = 0,

    /// <summary>Consume ordering (implemented with at least acquire ordering on the processor).</summary>
    [CudaName("cuda::std::memory_order_consume")]
    memory_order_consume = 1,

    /// <summary>Acquire ordering preventing later reads and writes from moving before the operation.</summary>
    [CudaName("cuda::std::memory_order_acquire")]
    memory_order_acquire = 2,

    /// <summary>Release ordering preventing earlier reads and writes from moving after the operation.</summary>
    [CudaName("cuda::std::memory_order_release")]
    memory_order_release = 3,

    /// <summary>Combined acquire and release ordering.</summary>
    [CudaName("cuda::std::memory_order_acq_rel")]
    memory_order_acq_rel = 4,

    /// <summary>Sequentially consistent ordering across all threads.</summary>
    [CudaName("cuda::std::memory_order_seq_cst")]
    memory_order_seq_cst = 5,
}
