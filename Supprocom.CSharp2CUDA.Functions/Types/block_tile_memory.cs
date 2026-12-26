namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Placeholder for CUDA's <c>cooperative_groups::block_tile_memory</c> scratch storage passed to <c>this_thread_block</c>.</summary>
/// <remarks>
/// <para>Result: exact; on the processor, tile synchronization state is stored by the runtime rather than in this value.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Thread Block Tiles".</para>
/// </remarks>
[CudaName("cooperative_groups::block_tile_memory")]
public readonly record struct block_tile_memory;
