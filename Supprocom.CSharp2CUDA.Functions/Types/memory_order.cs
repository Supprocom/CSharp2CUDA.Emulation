namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA Tile memory ordering enumeration for atomic memory operations.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::memory_order</c>.</para>
/// </remarks>
[CudaName("cuda::tiles::memory_order")]
public enum memory_order
{
    /// <summary>No ordering constraints beyond atomicity.</summary>
    [CudaName("cuda::tiles::memory_order::relaxed")]
    relaxed = 0,

    /// <summary>Acquire ordering for load and read-modify-write operations.</summary>
    [CudaName("cuda::tiles::memory_order::acquire")]
    acquire = 1,

    /// <summary>Release ordering for store and read-modify-write operations.</summary>
    [CudaName("cuda::tiles::memory_order::release")]
    release = 2,

    /// <summary>Acquire-release ordering for read-modify-write operations.</summary>
    [CudaName("cuda::tiles::memory_order::acq_rel")]
    acq_rel = 3,
}
