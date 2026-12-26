namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA Driver API <c>CUtensorMapSwizzle</c> shared-memory swizzle modes for TMA tensor descriptors.</summary>
/// <remarks>
/// <para>Use the member names rather than numeric values.</para>
/// <para>Result: exact swizzle mode set covering all PTX ISA 9.5 §5.5.7 16B-chunk swizzle formulas (R3 #36).</para>
/// <para>Source: CUDA Driver API, <c>CUtensorMapSwizzle_enum</c>; PTX ISA 9.5 §5.5.7 (R3 #36).</para>
/// </remarks>
[CudaName("CUtensorMapSwizzle")]
public enum CUtensorMapSwizzle
{
    /// <summary>No shared-memory swizzling.</summary>
    [CudaName("CU_TENSOR_MAP_SWIZZLE_NONE")]
    CU_TENSOR_MAP_SWIZZLE_NONE = 0,

    /// <summary>32-byte swizzle: <c>c ^ (r &amp; 1)</c> on 16-byte chunks.</summary>
    [CudaName("CU_TENSOR_MAP_SWIZZLE_32B")]
    CU_TENSOR_MAP_SWIZZLE_32B = 1,

    /// <summary>64-byte swizzle: <c>c ^ (r &amp; 3)</c> on 16-byte chunks.</summary>
    [CudaName("CU_TENSOR_MAP_SWIZZLE_64B")]
    CU_TENSOR_MAP_SWIZZLE_64B = 2,

    /// <summary>128-byte swizzle, 16-byte atomicity: <c>c ^ (r &amp; 7)</c> (respects <c>swizzle_atomicity</c>).</summary>
    [CudaName("CU_TENSOR_MAP_SWIZZLE_128B")]
    CU_TENSOR_MAP_SWIZZLE_128B = 3,

    /// <summary>128-byte swizzle, 32-byte atomicity: <c>c ^ ((r &amp; 3) &lt;&lt; 1)</c>.</summary>
    [CudaName("CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B")]
    CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B = 4,

    /// <summary>128-byte swizzle, 32-byte atomicity with 8-byte flip inside 16-byte chunks on odd rows.</summary>
    [CudaName("CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B")]
    CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B = 5,

    /// <summary>128-byte swizzle, 64-byte atomicity: <c>c ^ ((r &amp; 1) &lt;&lt; 2)</c>.</summary>
    [CudaName("CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B")]
    CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B = 6,

    /// <summary>96-byte swizzle: <c>c ^ (r &amp; 1)</c> on 16-byte chunks (im2col wide W / PTX 8.8+).</summary>
    [CudaName("CU_TENSOR_MAP_SWIZZLE_96B")]
    CU_TENSOR_MAP_SWIZZLE_96B = 7,
}
