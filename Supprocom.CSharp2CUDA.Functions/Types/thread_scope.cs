namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA Tile thread scope enumeration for atomic memory operations.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::thread_scope</c>.</para>
/// </remarks>
[CudaName("cuda::tiles::thread_scope")]
public enum thread_scope
{
    /// <summary>System-wide synchronization scope.</summary>
    [CudaName("cuda::tiles::thread_scope::system")]
    system = 0,

    /// <summary>Device-wide synchronization scope.</summary>
    [CudaName("cuda::tiles::thread_scope::device")]
    device = 1,

    /// <summary>Thread-block synchronization scope.</summary>
    [CudaName("cuda::tiles::thread_scope::block")]
    block = 2,
}
